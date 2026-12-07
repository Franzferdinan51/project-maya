// src/metal/mm3_metal_impl.hpp - Mm3Metal's private state, shared by the loader (mm3_metal_load.cpp) and
// the graph (mm3_metal.cpp).  The GGUF file set, the weight arena and the backends are the GLM engine's
// (glm_metal_impl.hpp): the two engines differ in geometry, state and graphs, not in how a GGUF is read.
#pragma once

#include "glm_metal_impl.hpp"   // TensorLoc, Weights, free_memory (maya::metal)
#include "expert_pool.hpp"
#include "mm3_dspark.hpp"
#include "mm3_metal.hpp"
#include "../mm3/mm3_kvstore.hpp"   // FlashKV's page store and LRU pool (maya::metal::mm3kv is ::mm3kv)

#include <cstdio>
#include <functional>
#include <memory>

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace maya::metal {

struct Mm3LayerState {          // what a layer keeps between tokens, all BF16 as the CUDA engine's caches
    ggml_tensor* kc = nullptr;  // [head_dim, n_kv, n_ctx]
    ggml_tensor* vc = nullptr;  // [head_dim, n_kv, n_ctx]
    ggml_tensor* ikc = nullptr; // [ix_dim, n_ctx] the indexer's one shared key per token
};

struct Mm3Metal::Impl {
    Mm3Options o;
    Mm3Geometry g;
    Mm3Stats st;

    // files: the main shards plus the indexers' side file when the set has one
    std::vector<gguf_context*> ggufs;
    std::vector<ggml_context*> metas;
    std::vector<int> fds;
    std::unordered_map<std::string, TensorLoc> loc;

    // backends
    ggml_backend_dev_t gpu_dev = nullptr;
    ggml_backend_t gpu = nullptr;
    ggml_backend_t cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;

    Weights wts;   // every tensor resident, the routed experts included

    // the expert pool (MAYA_MM3_POOL_GB > 0): the routed experts page in from the
    // GGUF instead of loading resident, and the graph cuts at every router
    ExpertPool pool;
    bool use_pool = false;
    ggml_tensor* c_ph = nullptr;    // [n_embd, n_ubatch] F32 the router cut's residual base
    ggml_tensor* c_px = nullptr;    // [n_embd, n_ubatch] F32 the router cut's normed input
    ggml_tensor* c_psh = nullptr;   // [n_embd, n_ubatch] F32 the router cut's shared-expert output
    ggml_tensor* c_ptop = nullptr;  // [n_expert_used, n_ubatch] I32 the router cut's top-k ids
    ggml_tensor* c_pwts = nullptr;  // [n_expert_used, n_ubatch] F32 the router cut's weights

    // state + carries between the two graphs of a layer
    ggml_context* sctx = nullptr;
    ggml_backend_buffer_t sbuf = nullptr;
    std::vector<Mm3LayerState> ls;
    ggml_tensor* c_h = nullptr;    // [n_embd, n_ubatch] F32 the slice's residual stream
    ggml_tensor* c_q = nullptr;    // [head_dim, n_head, n_ubatch] F32
    ggml_tensor* c_iq = nullptr;   // [ix_dim, ix_heads, n_ubatch] BF16 (the values the scores are made of)
    ggml_tensor* c_blk = nullptr;  // [n_ctx] F32: the indexer block of every position (s / ix_blk),
                                   // filled once in init_state for the in-graph mask build
    std::vector<uint8_t> arena;    // the graphs' ggml context (metadata only), kept between forwards
    int64_t n_ctx = 0;
    int64_t pos = 0;
    int64_t snap_pos = -1;

    Mm3Draft draft;        // the DSpark draft (empty until load_draft)
    bool has_draft = false;

    ~Impl();
    bool open_files(const std::string& path, std::string& err);
    bool read_geometry(std::string& err);
    bool init_backends(std::string& err);
    bool load_weights(std::string& err);
    bool init_pool(std::string& err);
    bool init_state(std::string& err);
    ggml_tensor* w(const std::string& name) const;      // nullptr if absent
    ggml_tensor* wl(int il, const char* suffix) const;  // blk.<il>.<suffix>
    bool compute(ggml_cgraph* gf, const std::vector<std::pair<ggml_tensor*, std::vector<uint8_t>>>& up,
                 std::string& err);
    // logits_rows > 1 (with rows_out): the last layer's graph also writes that many rows of
    // logits (the slice's rows, row-major) - a verify window reads them all
    // FlashKV (MAYA_MM3_KV_SSD, docs/FLASHKV-DESIGN.md): the layers' kc/vc are resident windows
    // of kv_win positions; every older block lives in the SSD page store and is faulted into the
    // shared pool tensors kvp_k/kvp_v through the exact-LRU pool. Off unless the env names it.
    bool kv_ssd = false;
    bool kv_save = false;                            // MAYA_MM3_KV_SSD_SAVE: spill + meta at slice ends
    std::string kv_ssd_dir;
    std::unique_ptr<mm3kv::PageStore> kv_store;
    std::unique_ptr<mm3kv::PagePool> kv_pool;
    ggml_tensor* kvp_k = nullptr;   // [head_dim, n_kv, kv_pool_pages * ix_blk] the pool's GPU side, all layers
    ggml_tensor* kvp_v = nullptr;
    int64_t kv_win = 0;             // positions in each layer's window (a multiple of ix_blk)
    int64_t kv_pages_ctx = 0;       // blocks in the whole context (the page table's size)
    int64_t kv_pool_pages = 0;
    std::vector<std::vector<int32_t>> kv_win_blk;    // [layer][window block] the logical block held, -1 none
    std::vector<std::vector<uint8_t>> kv_on_disk;    // [layer][block] the store holds this block's current bytes
    std::vector<uint64_t> kv_slot_ver;               // pool slot -> the version last synced into kvp_k/kvp_v
    int64_t kv_restore_pos = 0;                      // a saved session's position, when one was restored
    int64_t kv_saved_pos = 0;                        // pos covered by the last saved meta
    std::FILE* kv_trace = nullptr;                   // MAYA_MM3_KV_TRACE: the selection trace (CSV rows)
    bool kv_spill_wb(int il, int64_t wb, std::string& err);   // one window block of one layer to the store
    bool kv_spill_all(std::string& err);
    bool kv_write_meta(int64_t at_pos, std::string& err);
    void kv_reset_state();
    void kv_apply_restore();
    bool run_slice_paged(const int32_t* tok, int T, std::vector<float>& logits, std::string& err,
                         int logits_rows, std::vector<float>* rows_out,
                         const std::function<void(ggml_tensor*, ggml_tensor*, int, bool)>& finish,
                         const std::function<int(int)>& tap_j, std::vector<float>& taps_stage,
                         bool has_draft);

    bool run_slice(const int32_t* tok, int T, std::vector<float>& logits, std::string& err,
                   int logits_rows = 1, std::vector<float>* rows_out = nullptr);
};

}  // namespace maya::metal
