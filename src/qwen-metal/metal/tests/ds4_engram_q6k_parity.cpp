// metal/tests/ds4_engram_q6k_parity.cpp - standalone parity test for the ds4 Engram row decoders
// (ds4_engram_dequant / ds4_engram_dequant_rows in engine/msl/ds4_init.metal).
//
// Decodes real Q6_K rows from BOTH shipped Engram tables of the Maya-XS pack (blk.1 in shard 4,
// blk.14 in shard 5 - both ggml type 14, Q6_K, 256 values a row) through the Metal kernels and diffs
// against the host oracle q6k_values in src/ds4/ds4_q6k.cuh.  Rows checked per table: 0, 1, a mid
// row, the first row whose file offset passes 4 GiB, and the last row.  The kernel contract is the
// CUDA one: rows sit hd bytes apart in the buffer with the 210 code bytes at the row's start.
//
// Q6_K is compared BIT-EXACTLY: the kernel's arithmetic is the oracle's (d * scale) * (q - 32) in F32
// with an exact F16->F32 scale, and no FMA can form from two multiplies, so any differing bit is a bug.
// A synthetic Q5_K row (fmt 3) is also checked, with a 1-ulp allowance: d1 * q - m1 may contract to an
// FMA on either side.  Compiling every ds4 MSL library (ds4_init, ds4_iq, ds4_quant, and the ds4_mm
// set) is the shader canary: Context::compile exits nonzero on any MSL error.
//
// Build (from the repo root; single TU + mtl_rt, no cmake):
//   clang++ -std=c++17 -O1 -fobjc-arc \
//     -I src/qwen-metal/metal/src -I src/qwen-metal/metal/include/metal_compat \
//     -I src/qwen-metal/include -I src \
//     -DSTRATA_GGML_COMMON_DEFAULT='"src/qwen-metal/ggml-common/ggml-common.h"' \
//     -DSTRATA_METAL_KERNELS_DEFAULT='"src/qwen-metal/metal/kernels"' \
//     src/qwen-metal/metal/tests/ds4_engram_q6k_parity.cpp src/qwen-metal/metal/src/mtl_rt.mm \
//     -framework Metal -framework Foundation -o /tmp/ds4_engram_q6k_parity
// Run:
//   STRATA_METAL_KERNELS=$PWD/src/qwen-metal/metal/kernels /tmp/ds4_engram_q6k_parity [SHARD4 [SHARD5]]
#include "mtl_rt.h"

#define __device__
#define __forceinline__ inline
#include "ds4/ds4_q6k.cuh"   // q6k_values / q5k_values host oracles (src/ds4/ds4_q6k.cuh)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// ---- minimal GGUF header walk: locate one tensor by name, report type/dims/absolute offset ----
struct TensorInfo { std::string name; std::vector<uint64_t> dims; uint32_t type = 0; uint64_t off = 0; };

struct Reader {
    FILE* f;
    void bytes(void* p, size_t n) { if (std::fread(p, 1, n, f) != n) { std::fprintf(stderr, "short read\n"); std::exit(2); } }
    uint32_t u32() { uint32_t v; bytes(&v, 4); return v; }
    uint64_t u64() { uint64_t v; bytes(&v, 8); return v; }
    std::string str() { uint64_t n = u64(); std::string s(n, '\0'); bytes(s.data(), n); return s; }
    void skip_value(uint32_t vt) {
        static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, -1, -2, 8, 8, 8};
        if (vt == 8 || vt == 9) {
            if (vt == 9) { uint32_t et = u32(); uint64_t n = u64();
                           if (et == 8) { for (uint64_t i = 0; i < n; ++i) skip_value(8); }
                           else { if (sz[et] < 0) { std::fprintf(stderr, "bad array elemtype\n"); std::exit(2); } std::fseek(f, (long) (sz[et] * n), SEEK_CUR); }
            } else { uint64_t n = u64(); std::fseek(f, (long) n, SEEK_CUR); }
            return;
        }
        if (sz[vt] < 0) { std::fprintf(stderr, "bad kv type %u\n", vt); std::exit(2); }
        std::fseek(f, sz[vt], SEEK_CUR);
    }
};

bool find_tensor(const char* path, const char* want, TensorInfo& t, uint64_t& data_off) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return false; }
    Reader r{f};
    char magic[4]; r.bytes(magic, 4);
    if (std::memcmp(magic, "GGUF", 4)) { std::fprintf(stderr, "%s: not GGUF\n", path); return false; }
    r.u32(); uint64_t nt = r.u64(), nkv = r.u64();
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k = r.str(); uint32_t vt = r.u32();
        if (k == "general.alignment" && vt == 4) alignment = r.u32();
        else r.skip_value(vt);
    }
    long hdr_end = std::ftell(f);
    data_off = (hdr_end + (long) alignment - 1) / (long) alignment * alignment;
    for (uint64_t i = 0; i < nt; ++i) {
        std::string name = r.str(); uint32_t nd = r.u32();
        std::vector<uint64_t> dims(nd); for (auto& d : dims) d = r.u64();
        uint32_t ty = r.u32(); uint64_t off = r.u64();
        if (name == want) { t = {name, dims, ty, off}; std::fclose(f); return true; }
    }
    std::fclose(f);
    return false;
}

void read_at(const char* path, uint64_t off, uint8_t* dst, size_t n) {
    FILE* f = std::fopen(path, "rb");
    if (!f || std::fseek(f, (long) off, SEEK_SET) || std::fread(dst, 1, n, f) != n) {
        std::fprintf(stderr, "cannot read %zu bytes at %llu from %s\n", n, (unsigned long long) off, path);
        std::exit(2);
    }
    std::fclose(f);
}

uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
int ulp_diff(float a, float b) {   // monotonic bit distance, for the Q5_K allowance below
    auto ord = [](uint32_t u) { return (int32_t) (u & 0x80000000u) ? -(int32_t) (u & 0x7fffffffu) : (int32_t) u; };
    int d = ord(fbits(a)) - ord(fbits(b));
    return d < 0 ? -d : d;
}

int g_fail = 0;

void check(const char* what, const float* got, const float* want, int n, int max_ulp) {
    int bad = 0, worst_ulp = 0; float worst_abs = 0;
    for (int i = 0; i < n; ++i) {
        int u = ulp_diff(got[i], want[i]);
        if (u > worst_ulp) worst_ulp = u;
        float d = std::fabs(got[i] - want[i]);
        if (d > worst_abs) worst_abs = d;
        if (u > max_ulp) { if (++bad <= 3) std::fprintf(stderr, "  [%s] e=%d got %.9g want %.9g (%d ulp)\n", what, i, got[i], want[i], u); }
    }
    std::printf("  %-44s %s (%d values, worst %d ulp, max abs diff %.3g)\n", what, bad ? "FAIL" : "ok", n, worst_ulp, worst_abs);
    if (bad) ++g_fail;
}

}  // namespace

int main(int argc, char** argv) {
    const char* shard4 = argc > 1 ? argv[1]
        : "/Volumes/Sabrent/Maya-data/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00004-of-00005.gguf";
    const char* shard5 = argc > 2 ? argv[2]
        : "/Volumes/Sabrent/Maya-data/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00005-of-00005.gguf";

    mtl::Context cx;
    std::printf("device: %s\n", cx.device_name().c_str());
    // shader canary: every ds4 MSL library the engine compiles (compile exits nonzero on error)
    int lib = cx.compile({"../src/engine/msl/ds4_init.metal"}, "", false);
    cx.compile({"../src/engine/msl/ds4_iq.metal"}, "", false);
    cx.compile({"../src/engine/msl/ds4_quant.metal"}, "", false);
    cx.compile({"quant.metal", "units.metal", "mma.metal", "moe_mm.metal", "../src/engine/msl/ds4_mm.metal"});
    std::printf("canary: ds4_init, ds4_iq, ds4_quant, ds4_mm libraries compiled\n");

    struct Table { const char* shard; const char* tensor; };
    const Table tables[2] = {{shard4, "blk.1.engram_embd.weight"}, {shard5, "blk.14.engram_embd.weight"}};
    const int hd = 256;                 // values a row (ggml ne[0]); one Q6_K superblock (210 bytes) a row
    const int row_code = 210;
    for (const auto& tb : tables) {
        TensorInfo t; uint64_t data_off = 0;
        if (!find_tensor(tb.shard, tb.tensor, t, data_off)) { std::fprintf(stderr, "tensor %s not found in %s\n", tb.tensor, tb.shard); return 2; }
        uint64_t nrows = t.dims[1];
        std::printf("%s: dims=[%llu, %llu] ggml_type=%u (expect 14 Q6_K), abs file offset %llu\n",
                    tb.tensor, (unsigned long long) t.dims[0], (unsigned long long) nrows, t.type,
                    (unsigned long long) (data_off + t.off));
        if (t.type != 14 || t.dims[0] != (uint64_t) hd) { std::fprintf(stderr, "FAIL: shipped table is not Q6_K x 256\n"); ++g_fail; continue; }
        uint64_t first4g = ((1ull << 32) - data_off - t.off + row_code - 1) / row_code;
        const uint64_t rows_sel[5] = {0, 1, nrows / 2, first4g, nrows - 1};
        const int n = 5;
        std::vector<uint8_t> packed((size_t) n * hd, 0);   // kernel stride: hd bytes a row, code at the start
        std::vector<uint8_t> code((size_t) n * row_code);
        std::vector<float> want((size_t) n * hd);
        for (int i = 0; i < n; ++i) {
            uint64_t abs = data_off + t.off + rows_sel[i] * (uint64_t) row_code;
            read_at(tb.shard, abs, &code[(size_t) i * row_code], row_code);
            std::memcpy(&packed[(size_t) i * hd], &code[(size_t) i * row_code], row_code);
            maya::ds4::q6k_values(&code[(size_t) i * row_code], &want[(size_t) i * hd]);
            std::printf("  row %llu abs_off %llu (>4GiB: %s)%s\n", (unsigned long long) rows_sel[i],
                        (unsigned long long) abs, abs > (1ull << 32) ? "yes" : "no",
                        rows_sel[i] == nrows - 1 ? "  <- last row" : "");
        }
        mtl::Buffer bin = cx.alloc(packed.size());
        std::memcpy(bin.as<uint8_t>(), packed.data(), packed.size());
        mtl::Buffer bout = cx.alloc((size_t) n * hd * 4);
        // ds4_engram_dequant_rows(fmt=1)
        {
            mtl::Pipeline pl = cx.pipeline(lib, "ds4_engram_dequant_rows");
            mtl::Dispatch d; d.p = &pl;
            d.args = {mtl::Arg::B(bin), mtl::Arg::V((unsigned) hd), mtl::Arg::B(bout), mtl::Arg::V(1)};
            d.grid[0] = (uint32_t) n; d.grid[1] = d.grid[2] = 1; d.tg[0] = 256; d.tg[1] = d.tg[2] = 1;
            cx.run({d});
            for (int i = 0; i < n; ++i) {
                char what[96];
                std::snprintf(what, sizeof what, "%s row %llu rows-kernel", tb.tensor, (unsigned long long) rows_sel[i]);
                check(what, bout.as<float>() + (size_t) i * hd, &want[(size_t) i * hd], hd, 0);
            }
        }
        // ds4_engram_dequant(fmt=1): T=1, cols=n, per = n * hd
        {
            std::memset(bout.as<float>(), 0, (size_t) n * hd * 4);
            mtl::Pipeline pl = cx.pipeline(lib, "ds4_engram_dequant");
            mtl::Dispatch d; d.p = &pl;
            d.args = {mtl::Arg::B(bin), mtl::Arg::V((unsigned long) ((size_t) n * hd)), mtl::Arg::V((unsigned) n),
                      mtl::Arg::V((unsigned) hd), mtl::Arg::B(bout), mtl::Arg::V(1)};
            d.grid[0] = (uint32_t) n; d.grid[1] = d.grid[2] = 1; d.tg[0] = 256; d.tg[1] = d.tg[2] = 1;
            cx.run({d});
            for (int i = 0; i < n; ++i) {
                char what[96];
                std::snprintf(what, sizeof what, "%s row %llu tok-kernel", tb.tensor, (unsigned long long) rows_sel[i]);
                check(what, bout.as<float>() + (size_t) i * hd, &want[(size_t) i * hd], hd, 0);
            }
        }
    }

    // synthetic Q5_K row (fmt 3): arbitrary code bytes are a valid encoding; d/dmin bytes set to sane F16s
    {
        uint8_t blk[176];
        uint32_t st = 0x1234567u;
        for (auto& b : blk) { st = st * 1664525u + 1013904223u; b = (uint8_t) (st >> 24); }
        blk[0] = 0x00; blk[1] = 0x38; blk[2] = 0x00; blk[3] = 0x30;   // d = 0.5, dmin = 0.125 in F16
        std::vector<uint8_t> packed(hd, 0);
        std::memcpy(packed.data(), blk, sizeof blk);
        float want[256];
        maya::ds4::q5k_values(blk, want);
        mtl::Buffer bin = cx.alloc(packed.size());
        std::memcpy(bin.as<uint8_t>(), packed.data(), packed.size());
        mtl::Buffer bout = cx.alloc((size_t) hd * 4);
        mtl::Pipeline pl = cx.pipeline(lib, "ds4_engram_dequant_rows");
        mtl::Dispatch d; d.p = &pl;
        d.args = {mtl::Arg::B(bin), mtl::Arg::V((unsigned) hd), mtl::Arg::B(bout), mtl::Arg::V(3)};
        d.grid[0] = 1; d.grid[1] = d.grid[2] = 1; d.tg[0] = 256; d.tg[1] = d.tg[2] = 1;
        cx.run({d});
        check("synthetic Q5_K row fmt=3 (1 ulp allowance)", bout.as<float>(), want, hd, 1);
    }

    std::printf("%s\n", g_fail ? "PARITY FAIL" : "PARITY PASS");
    return g_fail ? 1 : 0;
}
