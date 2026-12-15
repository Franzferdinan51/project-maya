// metal/tests/ds4_markov_q8_parity.cpp - standalone parity test for ds4_markov_add_q8
// (engine/msl/ds4_init.metal), the Metal dispatch for ds4_kernels.cu's markov_kernel_q8.
//
// Runs ONLY the new kernel on synthetic data and on real rows from the shipped DSpark sidecar
// (dspark-xs2.bin beside dspark-xs2.json: mtp.2.markov_head.embed/head.weight, BF16 [129280][256]
// at the json offsets below), the head rows quantised with the loader's own algorithm
// (ds4_model.cu mk_head_q8: per 32-block d = amax/127 as F16, codes clamp(round(x/d), -127, 127)).
// The oracle is a CPU transcription of the CUDA loop order: lane l sums c = 8*l; c < R; c += 256 with an
// inner 8-term sum t and a += d * t (scale after the sum), then the offsets 16,8,4,2,1 xor-shuffle tree;
// lane 0 adds to logits[v].  Compiled with -ffp-contract=off; the Metal side may contract a mul+add to an
// FMA (as nvcc does by default), which shows up only as relative rounding noise on large cancelling sums, so
// the pass bar is a relative 1e-4 - the exact worst ulp/abs is printed regardless.  (Measured: 0 ulp on all
// real sidecar windows and on the R=32/64/288 synthetic cases; the synthetic R=1024 case's worst is the FMA
// divergence on ~1e4-magnitude random-code sums.)
//
// Build (from the repo root; single TU + mtl_rt, no cmake):
//   clang++ -std=c++17 -O1 -fobjc-arc -ffp-contract=off -DSTRATA_DS4_RUNTIME \
//     -I src/qwen-metal/metal/src -I src/qwen-metal/metal/include/metal_compat \
//     -I src/qwen-metal/include -I src -I include \
//     -DSTRATA_GGML_COMMON_DEFAULT='"src/qwen-metal/ggml-common/ggml-common.h"' \
//     -DSTRATA_METAL_KERNELS_DEFAULT='"src/qwen-metal/metal/kernels"' \
//     src/qwen-metal/metal/tests/ds4_markov_q8_parity.cpp src/qwen-metal/metal/tests/ds4_markov_q8_residency.mm \
//     src/qwen-metal/metal/src/mtl_rt.mm \
//     -framework Metal -framework Foundation -o /tmp/ds4_markov_q8_parity
// Run:
//   STRATA_METAL_KERNELS=$PWD/src/qwen-metal/metal/kernels /tmp/ds4_markov_q8_parity [DSPARK_BIN]
#include "mtl_rt.h"

#include "maya/kernels/f16_bits.hpp"   // f16_from_f32 / f32_from_f16 (the loader's scale rounding)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// mtl_rt's STRATA_DS4_RUNTIME build asks the engine for its residency set / stream sync / wrap hooks; the
// residency set comes from ds4_markov_q8_residency.mm (raw gpuAddress reads need resident allocations), the
// rest are inert stubs here.
extern "C" void ds4_gpu_sync_all_streams() {}
extern "C" void* ds4_gpu_buffer_for_cpu(const void*, size_t, size_t*) { return nullptr; }
extern "C" size_t ds4_gpu_alloc_remaining(const void*) { return 0; }

namespace {

struct Q8Job {   // mirrors ds4_init.metal's Ds4MarkovQ8Job / ds4_finish.cpp's MarkovJob layout
    float* logits;
    const uint16_t* E;
    const uint8_t* Hq;
    const int* tok;
    int V, R;
};
static_assert(sizeof(Q8Job) == 40, "Ds4MarkovQ8Job's layout");

uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
int ulp_diff(float a, float b) {
    auto ord = [](uint32_t u) { return (int32_t) (u & 0x80000000u) ? -(int32_t) (u & 0x7fffffffu) : (int32_t) u; };
    int d = ord(fbits(a)) - ord(fbits(b));
    return d < 0 ? -d : d;
}
float bf16f(uint16_t b) { const uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }

int g_fail = 0;
int g_worst_ulp = 0;
float g_worst_abs = 0;

void check(const char* what, const float* got, const float* want, int n) {
    int bad = 0, worst_ulp = 0; float worst_abs = 0;
    for (int i = 0; i < n; ++i) {
        int u = ulp_diff(got[i], want[i]);
        if (u > worst_ulp) worst_ulp = u;
        float d = std::fabs(got[i] - want[i]);
        if (d > worst_abs) worst_abs = d;
        const float rel = d / std::max(1.0f, std::fabs(want[i]));
        if (rel > 1e-4f) { if (++bad <= 3) std::fprintf(stderr, "  [%s] v=%d got %.9g want %.9g (%d ulp)\n", what, i, got[i], want[i], u); }
    }
    if (worst_ulp > g_worst_ulp) g_worst_ulp = worst_ulp;
    if (worst_abs > g_worst_abs) g_worst_abs = worst_abs;
    std::printf("  %-52s %s (%d values, worst %d ulp, max abs diff %.3g)\n", what, bad ? "FAIL" : "ok", n, worst_ulp, worst_abs);
    if (bad) ++g_fail;
}

// the CPU oracle: markov_kernel_q8's exact accumulation order, on host buffers
void oracle_q8(float* logits, const uint16_t* erow, const uint8_t* Hq, int V, int R) {
    std::vector<float> er((size_t) R);
    for (int i = 0; i < R; ++i) er[(size_t) i] = bf16f(erow[i]);
    const size_t row_bytes = (size_t) (R / 32) * 34;
    for (int v = 0; v < V; ++v) {
        const uint8_t* hr = Hq + (size_t) v * row_bytes;
        float lane_a[32];
        for (int lane = 0; lane < 32; ++lane) {
            float a = 0.0f;
            for (int c = lane * 8; c < R; c += 256) {
                const uint8_t* blk = hr + (size_t) (c >> 5) * 34;
                uint16_t dh; std::memcpy(&dh, blk, 2);
                const float d = maya::kernels::f32_from_f16(dh);
                const int8_t* q = (const int8_t*) (blk + 2 + (c & 31));
                float t = 0.0f;
                for (int i = 0; i < 8; ++i) t += (float) q[i] * er[(size_t) c + i];
                a += d * t;
            }
            lane_a[lane] = a;
        }
        for (int off = 16; off >= 1; off >>= 1) {
            float snap[32]; std::memcpy(snap, lane_a, sizeof snap);
            for (int lane = 0; lane < 32; ++lane) lane_a[lane] += snap[lane ^ off];
        }
        logits[v] += lane_a[0];
    }
}

// ds4_model.cu mk_head_q8's quantiser: BF16 rows -> Q8_0 block bytes
std::vector<uint8_t> mk_head_q8(const uint16_t* bf16, int rows, int R) {
    std::vector<float> v((size_t) rows * R);
    for (size_t i = 0; i < v.size(); ++i) v[i] = bf16f(bf16[i]);
    const size_t nb = (size_t) rows * (R / 32);
    std::vector<uint8_t> q(nb * 34);
    for (size_t b = 0; b < nb; ++b) {
        const float* s = v.data() + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(s[i]));
        const float dd = amax > 0.0f ? amax / 127.0f : 0.0f;
        const uint16_t dh = maya::kernels::f16_from_f32(dd);
        std::memcpy(q.data() + b * 34, &dh, 2);
        int8_t* o = (int8_t*) (q.data() + b * 34 + 2);
        for (int i = 0; i < 32; ++i) {
            const float x = dd > 0.0f ? s[i] / dd : 0.0f;
            o[i] = (int8_t) std::max(-127.0f, std::min(127.0f, std::round(x)));
        }
    }
    return q;
}

void read_at(FILE* f, uint64_t off, void* dst, size_t n) {
    if (std::fseek(f, (long) off, SEEK_SET) || std::fread(dst, 1, n, f) != n) {
        std::fprintf(stderr, "short read at %llu\n", (unsigned long long) off);
        std::exit(2);
    }
}

mtl::Context* g_cx = nullptr;
int g_lib = 0;

// one kernel run: E holds rows [E0, E0+En) of R BF16; Hq holds V rows (already Q8 bytes);
// tok_abs is the absolute token row inside E's window; logits start from init[] then += the bias.
void run_case(const char* what, const uint16_t* E, int En, int E0, int tok_abs, const uint8_t* Hq, int V, int R,
              const float* init) {
    // the job's pointer fields are raw device pointers: the engine stores gpuAddresses there, so the test maps
    // host storage with zc_map (no-copy, made resident by the runtime) and stores those addresses
    const int tok_rel = tok_abs - E0;
    std::vector<float> logbuf(init, init + V);
    std::vector<int> tokv(1, tok_rel);
    const uint64_t aE = g_cx->zc_map(E, (size_t) En * R * 2);
    const uint64_t aH = g_cx->zc_map(Hq, (size_t) V * (R / 32) * 34);
    const uint64_t aTok = g_cx->zc_map(tokv.data(), 4);
    const uint64_t aLog = g_cx->zc_map(logbuf.data(), (size_t) V * 4);
    if (!aE || !aH || !aTok || !aLog) { std::fprintf(stderr, "zc_map failed for %s\n", what); std::exit(2); }
    mtl::Buffer bj = g_cx->alloc(sizeof(Q8Job));
    Q8Job j{};
    j.logits = (float*) (uintptr_t) aLog;
    j.E = (const uint16_t*) (uintptr_t) aE;
    j.Hq = (const uint8_t*) (uintptr_t) aH;
    j.tok = (const int*) (uintptr_t) aTok;
    j.V = V; j.R = R;
    std::memcpy(bj.ptr, &j, sizeof(j));
    mtl::Pipeline pl = g_cx->pipeline(g_lib, "ds4_markov_add_q8");
    mtl::Dispatch d;
    d.p = &pl;
    d.args = {mtl::Arg::B(bj)};
    d.grid[0] = (uint32_t) ((V + 7) / 8); d.grid[1] = d.grid[2] = 1;
    d.tg[0] = 256; d.tg[1] = d.tg[2] = 1;
    g_cx->run({d});
    g_cx->flush_runs();   // (the runtime build defers dispatches into an open command buffer)
    std::vector<float> want(init, init + V);
    oracle_q8(want.data(), E + (size_t) tok_rel * R, Hq, V, R);
    check(what, logbuf.data(), want.data(), V);
}

std::vector<float> init_pattern(int n) {
    std::vector<float> v((size_t) n);
    for (int i = 0; i < n; ++i) v[(size_t) i] = 0.03125f * (float) (i % 17) - 0.25f;
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    const char* bin = argc > 1 ? argv[1]
        : "/Volumes/Sabrent/Maya-data/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/dspark/dspark-xs2.bin";
    // dspark-xs2.json: BF16 [129280, 256] tensors (name, offset)
    const uint64_t kEmbedOff = 2951481088ull, kHeadOff = 3017672448ull;
    const int Vtot = 129280, R = 256;

    mtl::Context cx;
    g_cx = &cx;
    std::printf("device: %s\n", cx.device_name().c_str());
    g_lib = cx.compile({"../src/engine/msl/ds4_init.metal"}, "", false);   // shader canary for ds4_init
    std::printf("canary: ds4_init library compiled\n");

    FILE* f = std::fopen(bin, "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", bin); return 2; }

    // real windows: first rows (odd V tail), last rows (incl. the final vocab row), one threadgroup
    struct Win { int H0, V, E0, En, tok; };
    const Win wins[3] = {{0, 1031, 5000, 64, 5013}, {Vtot - 517, 517, 129000, 280, Vtot - 1}, {65432, 8, 0, 4, 2}};
    for (const auto& w : wins) {
        std::vector<uint16_t> head_bf16((size_t) w.V * R), emb_bf16((size_t) w.En * R);
        read_at(f, kHeadOff + (uint64_t) w.H0 * R * 2, head_bf16.data(), head_bf16.size() * 2);
        read_at(f, kEmbedOff + (uint64_t) w.E0 * R * 2, emb_bf16.data(), emb_bf16.size() * 2);
        std::vector<uint8_t> Hq = mk_head_q8(head_bf16.data(), w.V, R);
        char what[128];
        std::snprintf(what, sizeof what, "real sidecar H0=%d V=%d tok=%d R=%d", w.H0, w.V, w.tok, R);
        auto init = init_pattern(w.V);
        run_case(what, emb_bf16.data(), w.En, w.E0, w.tok, Hq.data(), w.V, R, init.data());
    }
    std::fclose(f);

    // synthetic: arbitrary codes/scales are valid Q8_0; R away from 256 exercises the lane loop's tail
    uint32_t st = 0x9e3779b9u;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st >> 8; };
    struct Synth { int V, R; };
    for (const auto& sc : {Synth{37, 64}, Synth{19, 288}, Synth{8, 32}, Synth{65, 1024}}) {
        const int En = 3;
        std::vector<uint16_t> E((size_t) En * sc.R);
        for (auto& e : E) {   // finite BF16 near unit scale: exponent field 100..140, any sign/mantissa
            e = (uint16_t) (((rnd() & 1) << 15) | ((100 + rnd() % 41) << 7) | (rnd() & 0x7f));
        }
        std::vector<uint8_t> Hq((size_t) sc.V * (sc.R / 32) * 34);
        for (size_t b = 0; b + 1 < Hq.size(); b += 34) {
            const float scale = ((float) (rnd() % 2001) - 1000.0f) / 20000.0f;   // -0.05..0.05
            const uint16_t dh = maya::kernels::f16_from_f32(scale);
            std::memcpy(&Hq[b], &dh, 2);
            for (int i = 0; i < 32; ++i) Hq[b + 2 + i] = (uint8_t) (rnd() & 0xff);
        }
        char what[128];
        std::snprintf(what, sizeof what, "synthetic random codes V=%d R=%d tok=1", sc.V, sc.R);
        auto init = init_pattern(sc.V);
        run_case(what, E.data(), En, 0, 1, Hq.data(), sc.V, sc.R, init.data());
    }

    std::printf("worst over all cases: %d ulp, max abs diff %.3g\n", g_worst_ulp, g_worst_abs);
    std::printf("%s\n", g_fail ? "PARITY FAIL" : "PARITY PASS");
    return g_fail ? 1 : 0;
}
