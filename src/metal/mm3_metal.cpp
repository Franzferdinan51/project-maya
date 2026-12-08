// src/metal/mm3_metal.cpp - Mm3Metal: the forward graph, following tools/mm3/ref.py op for op.
//
// One slice of T tokens runs one graph per layer:
//   graph 1   the attention projections of ref.py's attention(): q/k/v and the indexer's iq/ik, each
//             Gemma-normed and NeoX-roped, the keys and values written into the layer's BF16 caches, iq
//             kept (BF16) in a carry, and the indexer scores iq . ik over every cached position;
//   (in-graph) the kept blocks, exactly ref.py's msa_select, built by Builder::select from those
//             scores without leaving the graph: a block scores the max of its tokens' scores, the
//             query's own local blocks are forced in, the top blocks are kept - no host round-trip
//             per layer (the CUDA engine selects on-GPU too);
//   graph 2   ref.py's msa_attend per KV group (scores, the kept-block mask, softmax, the value
//             product), the output projection, then the MLP: dense swigluoai, or the MoE - sigmoid
//             router with the correction bias and renormalised weights in-graph, the shared expert, and
//             the routed experts (all resident, so mul_mat_id consumes the router's top-k directly:
//             no pool, no graph cut at the router, unlike the GLM engine).
// The last layer's graph also runs the head over the slice's last row.  Geometries the in-graph
// selection does not cover (see gpu_select_ok) keep the older two-graph path with the host's
// select_masks, as does MAYA_MM3_HOST_SELECT=1.
#include "mm3_metal_impl.hpp"

#include "ggml-alloc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <filesystem>
#include <fstream>
#include <numeric>

namespace maya::metal {

namespace {

constexpr int kGraphNodes = 32768;
constexpr int kFloatGroup = 16;   // tokens per mul_mat_id of float experts (as the GLM engine's mm_id)

struct Upload {
    ggml_tensor* t;
    std::vector<uint8_t> data;
};

// One graph under construction (the GLM engine's Builder, trimmed to what this model needs).
struct Builder {
    Mm3Metal::Impl& m;
    const Mm3Geometry& g;
    ggml_context* ctx;
    ggml_cgraph* gf;
    int T;          // tokens in the slice
    int64_t p0;     // position of the slice's first token
    std::vector<Upload> uploads;
    int logits_rows = 1;              // graph2 (last layer): logits for this many rows (a verify window)
    int routed_il = -1;               // pool mode: this graph ended at layer routed_il's router
    ggml_tensor** stream_out = nullptr;   // graph2: also hand back the layer's output stream (a draft tap)
    ggml_tensor* pos_i = nullptr;         // graph1's position input, kept for select()'s gathers
    int64_t cache_win = 0;            // FlashKV: the caches are windows of this many positions (graph1's writes wrap)
    ggml_tensor* pt_in = nullptr;     // FlashKV: the page-table input for attend_fused_paged

    ggml_tensor* input(ggml_type type, int64_t ne0, int64_t ne1, const void* data, size_t bytes,
                       int64_t ne2 = 1) {
        ggml_tensor* t = ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
        ggml_set_input(t);
        uploads.push_back({t, std::vector<uint8_t>((const uint8_t*) data, (const uint8_t*) data + bytes)});
        return t;
    }
    void expand(ggml_tensor* t) { ggml_build_forward_expand(gf, t); }

    // the slice's columns of a carry [ne0, n_ubatch]
    ggml_tensor* cols(ggml_tensor* t) { return ggml_view_2d(ctx, t, t->ne[0], T, t->nb[1], 0); }
    ggml_tensor* cols3(ggml_tensor* t) { return ggml_view_3d(ctx, t, t->ne[0], t->ne[1], T, t->nb[1], t->nb[2], 0); }

    // y = w x, as the GLM engine's mm: a float weight runs as one f32 matvec per column (ggml-metal's
    // mul_mm rounds its tiles to half), a quantized weight keeps mul_mm
    static bool is_float(const ggml_tensor* w) {
        return w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16;
    }
    ggml_tensor* mm(ggml_tensor* w, ggml_tensor* x) {
        if (!is_float(w) || x->ne[1] == 1) return ggml_mul_mat(ctx, w, x);
        GGML_ASSERT(x->ne[3] == 1 && w->ne[3] == 1);
        if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);
        const int64_t n = x->ne[1], h = x->ne[2];
        ggml_tensor* x4 = ggml_reshape_4d(ctx, x, x->ne[0], 1, n, h);
        ggml_tensor* w4 = w;
        if (w->ne[2] > 1) {
            GGML_ASSERT(w->ne[2] == h);
            w4 = ggml_view_4d(ctx, w, w->ne[0], w->ne[1], 1, h, w->nb[1], w->nb[2], w->nb[2], 0);
        }
        ggml_tensor* y = ggml_mul_mat(ctx, w4, x4);
        return h == 1 ? ggml_reshape_2d(ctx, y, y->ne[0], n) : ggml_reshape_3d(ctx, y, y->ne[0], n, h);
    }
    // mul_mat_id likewise: float experts go kFloatGroup tokens at a time below mul_mm's tile rounding
    ggml_tensor* mm_id(ggml_tensor* as, ggml_tensor* x, ggml_tensor* ids) {
        const int64_t n = ids->ne[1];
        if (!is_float(as) || n < 32) return ggml_mul_mat_id(ctx, as, x, ids);
        ggml_tensor* out = nullptr;
        for (int64_t c = 0; c < n; c += kFloatGroup) {
            const int64_t k = std::min<int64_t>(kFloatGroup, n - c);
            ggml_tensor* xs = ggml_view_3d(ctx, x, x->ne[0], x->ne[1], k, x->nb[1], x->nb[2], (size_t) c * x->nb[2]);
            ggml_tensor* is = ggml_view_2d(ctx, ids, ids->ne[0], k, ids->nb[1], (size_t) c * ids->nb[1]);
            ggml_tensor* y = ggml_mul_mat_id(ctx, as, xs, is);
            out = out ? ggml_concat(ctx, out, y, 2) : y;
        }
        return out;
    }

    // Gemma RMSNorm: the GGUF's stored weight already holds 1 + w (llama.cpp's converter), so the norm
    // is rms_norm * w as it stands
    ggml_tensor* rms(ggml_tensor* x, ggml_tensor* weight) {
        x = ggml_rms_norm(ctx, x, g.rms_eps);
        return weight ? ggml_mul(ctx, x, weight) : x;
    }

    ggml_tensor* rope(ggml_tensor* x, ggml_tensor* pos) {   // NeoX, the first n_rot dims, theta from the GGUF
        return ggml_rope_ext(ctx, x, pos, nullptr, g.n_rot, GGML_ROPE_TYPE_NEOX,
                             (int) std::min<int64_t>(g.ctx_train, INT32_MAX), g.rope_theta, 1.0f, 0.0f, 1.0f,
                             32.0f, 1.0f);
    }

    ggml_tensor* pos_input() {
        std::vector<int32_t> p((size_t) T);
        for (int t = 0; t < T; ++t) p[(size_t) t] = (int32_t) (p0 + t);
        return input(GGML_TYPE_I32, T, 1, p.data(), p.size() * 4);
    }

    // graph 1 of layer il: the projections, the cache writes, the indexer scores
    ggml_tensor* graph1(int il, ggml_tensor* ids, ggml_tensor* h_in = nullptr, bool want_scores = true) {
        const Mm3LayerState& s = m.ls[(size_t) il];
        ggml_tensor* pos = pos_input();
        pos_i = pos;
        ggml_tensor* x;
        if (il == 0) {
            ggml_tensor* e = ggml_get_rows(ctx, m.w("token_embd.weight"), ids);
            if (e->type != GGML_TYPE_F32) e = ggml_cast(ctx, e, GGML_TYPE_F32);
            expand(ggml_cpy(ctx, e, cols(m.c_h)));
            x = cols(m.c_h);
        } else if (h_in) {
            x = h_in;   // the previous layer's output, same graph: an edge, not a drained c_h
        } else {
            x = cols(m.c_h);
        }
        ggml_tensor* xn = rms(x, m.wl(il, "attn_norm.weight"));

        ggml_tensor* q = ggml_reshape_3d(ctx, mm(m.wl(il, "attn_q.weight"), xn), g.head_dim, g.n_head, T);
        q = rope(rms(q, m.wl(il, "attn_q_norm.weight")), pos);
        expand(ggml_cpy(ctx, q, cols3(m.c_q)));
        const int64_t coff = cache_win ? (p0 % cache_win) : p0;   // FlashKV: the window's write offset
        ggml_tensor* k = ggml_reshape_3d(ctx, mm(m.wl(il, "attn_k.weight"), xn), g.head_dim, g.n_kv, T);
        k = rope(rms(k, m.wl(il, "attn_k_norm.weight")), pos);
        ggml_tensor* v = ggml_reshape_3d(ctx, mm(m.wl(il, "attn_v.weight"), xn), g.head_dim, g.n_kv, T);
        expand(ggml_cpy(ctx, k, ggml_view_3d(ctx, s.kc, g.head_dim, g.n_kv, T, s.kc->nb[1], s.kc->nb[2],
                                             (size_t) coff * s.kc->nb[2])));
        expand(ggml_cpy(ctx, v, ggml_view_3d(ctx, s.vc, g.head_dim, g.n_kv, T, s.vc->nb[1], s.vc->nb[2],
                                             (size_t) coff * s.vc->nb[2])));

        ggml_tensor* iq = ggml_reshape_3d(ctx, mm(m.wl(il, "indexer.q_proj.weight"), xn), g.ix_dim, g.ix_heads, T);
        iq = rope(rms(iq, m.wl(il, "indexer.q_norm.weight")), pos);
        expand(ggml_cpy(ctx, iq, cols3(m.c_iq)));
        ggml_tensor* ik = ggml_reshape_2d(ctx, mm(m.wl(il, "indexer.k_proj.weight"), xn), g.ix_dim, T);
        ik = rms(ik, m.wl(il, "indexer.k_norm.weight"));
        ik = ggml_reshape_2d(ctx, rope(ggml_reshape_3d(ctx, ik, g.ix_dim, 1, T), pos), g.ix_dim, T);
        expand(ggml_cpy(ctx, ik, ggml_view_2d(ctx, s.ikc, g.ix_dim, T, s.ikc->nb[1], (size_t) p0 * s.ikc->nb[1])));

        // the scores of every cached key against the slice's index queries: [Tk, ix_heads, T]
        if (!want_scores) return nullptr;   // MAYA_MM3_IKC_SHARE: this layer reuses a kept set
        const int64_t Tk = p0 + T;
        ggml_tensor* ik_all = ggml_view_2d(ctx, s.ikc, g.ix_dim, Tk, s.ikc->nb[1], 0);
        // a quantized ikc (MAYA_MM3_IKC_Q4) has no mul_mat pipeline against BF16 src1 - feed F32
        ggml_tensor* iq_s = s.ikc->type == GGML_TYPE_Q4_0 ? ggml_cast(ctx, cols3(m.c_iq), GGML_TYPE_F32)
                                                         : cols3(m.c_iq);
        ggml_tensor* scores = ggml_mul_mat(ctx, ik_all, iq_s);
        ggml_set_output(scores);
        expand(scores);
        return scores;
    }

    // The front half of select(): pool the scores to block maxima (the pool skips out-of-range
    // reads, which is the causal -inf padding of a block's future tokens), suppress the blocks
    // past the query's own, boost the local blocks above every real score, and take the top-k
    // blocks per (index head, query).  Shared by the dense mask path (select) and the sparse
    // gather path (attend_sparse), so both consume the identical kept set.
    struct SelTop {
        ggml_tensor* top;      // [k, H, T] I32 kept block ids, best first
        ggml_tensor* bidx_h;   // [nblk, H, T] F32 block ids (the mask path's equality base)
        ggml_tensor* one;      // scalar 1 input (the mask path's one_minus)
        int k;
        int64_t nblk;
    };
    SelTop select_top(ggml_tensor* scores) {
        const int64_t Tk = p0 + T;
        const int H = g.ix_heads;
        const int64_t blk = g.ix_blk;
        const int64_t nblk = (Tk + blk - 1) / blk;
        const int k = (int) std::min<int64_t>(g.ix_topk, nblk);
        const float one_f = 1.0f;
        ggml_tensor* one = input(GGML_TYPE_F32, 1, 1, &one_f, 4);

        // block scores [nblk, H, T]: max over each block's tokens (pad the tail block with -inf)
        ggml_tensor* sc = scores;
        if (nblk * blk > Tk) {
            const float neg_f = -INFINITY;   // an input only when consumed: an unused upload gets no buffer
            ggml_tensor* negc = input(GGML_TYPE_F32, 1, 1, &neg_f, 4);
            ggml_tensor* first = ggml_view_3d(ctx, sc, 1, H, T, sc->nb[1], sc->nb[2], 0);
            ggml_tensor* donor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nblk * blk - Tk, H, T);
            ggml_tensor* neg = ggml_add(ctx, ggml_scale(ctx, ggml_repeat(ctx, first, donor), 0.0f), negc);
            sc = ggml_concat(ctx, sc, neg, 0);
        }
        ggml_tensor* bs = ggml_pool_1d(ctx, sc, GGML_OP_POOL_MAX, (int) blk, (int) blk, 0);

        // the query's block (gathered from the state table) and the block ids; ggml's binary ops only
        // broadcast the second operand into the first's shape, so both are repeated to common shapes
        ggml_tensor* qb = ggml_get_rows(ctx, ggml_view_2d(ctx, m.c_blk, 1, m.n_ctx, m.c_blk->nb[0], 0), pos_i);
        ggml_tensor* qbt = ggml_reshape_3d(ctx, qb, 1, 1, T);
        ggml_tensor* bidx = ggml_reshape_3d(ctx, ggml_arange(ctx, 0.0f, (float) nblk, 1.0f), nblk, 1, 1);
        ggml_tensor* shape_n1t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nblk, 1, T);
        ggml_tensor* qbt_r = ggml_repeat(ctx, qbt, shape_n1t);
        ggml_tensor* bidx_r = ggml_repeat(ctx, bidx, shape_n1t);
        ggml_tensor* bidx_h = ggml_repeat(ctx, bidx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nblk, H, T));
        auto one_minus = [&](ggml_tensor* x) { return ggml_add(ctx, ggml_scale(ctx, x, -1.0f), one); };
        // le1[b, t] = 1 iff b <= qb(t); inw adds the local window's lower edge b >= qb - ix_local + 1
        ggml_tensor* le1 = ggml_clamp(ctx, ggml_add(ctx, ggml_sub(ctx, qbt_r, bidx_r), one), 0.0f, 1.0f);
        ggml_tensor* inw = ggml_clamp(ctx, ggml_add(ctx, ggml_sub(ctx, bidx_r, qbt_r),
                                                  ggml_scale(ctx, one, (float) g.ix_local)), 0.0f, 1.0f);
        ggml_tensor* lb = ggml_mul(ctx, le1, inw);                                     // [nblk, 1, T]
        // future blocks drop to -1e38 (only picked when nothing real remains, and the causal term
        // below masks their tokens anyway); local blocks rise to +1e38, above every real score
        ggml_tensor* eff = ggml_add(ctx, ggml_add(ctx, bs, ggml_scale(ctx, one_minus(le1), -1e38f)),
                                    ggml_scale(ctx, lb, 1e38f));                       // [nblk, H, T]
        ggml_tensor* top = ggml_argsort_top_k(ctx, eff, k);                            // [k, H, T] I32
        return {top, bidx_h, one, k, nblk};
    }

    // The kept-block masks, built in-graph from graph 1's scores - select_masks' semantics exactly,
    // with no host round-trip: take select_top's kept set, expand it back to a token mask with the
    // causal term folded in (0 for a kept causal token, a large negative otherwise - the softmax's
    // exp underflows to the same exact 0 the host's -inf gives).  Needs ix_local >= 1 like the model
    // ships: the query's own block is then force-kept, so its pooled score (which includes that
    // block's future tokens) is never compared - for every other block the pooled max is over
    // causal tokens only, exactly the host's.  Returns one [Tk, T] F32 mask per index head.
    std::vector<ggml_tensor*> select(ggml_tensor* scores) {
        const int64_t Tk = p0 + T;
        const int H = g.ix_heads;
        const SelTop st = select_top(scores);
        ggml_tensor* top = st.top;
        ggml_tensor* bidx_h = st.bidx_h;
        const int k = st.k;
        const int64_t nblk = st.nblk;
        auto one_minus = [&](ggml_tensor* x) { return ggml_add(ctx, ggml_scale(ctx, x, -1.0f), st.one); };
        // the kept set as a 0/1 block mask: the picks are distinct, so the per-pick indicators sum to 0/1
        ggml_tensor* kbm = nullptr;
        for (int j = 0; j < k; ++j) {
            ggml_tensor* pj = ggml_cast(ctx, ggml_view_3d(ctx, top, 1, H, T, top->nb[1], top->nb[2],
                                                          (size_t) j * top->nb[0]), GGML_TYPE_F32);
            ggml_tensor* eq = one_minus(ggml_clamp(ctx, ggml_abs(ctx, ggml_sub(ctx, bidx_h, pj)), 0.0f, 1.0f));
            kbm = kbm ? ggml_add(ctx, kbm, eq) : eq;
        }
        // expand blocks to tokens (each token takes its block's row) and fold in the causal term
        ggml_tensor* shape_tt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Tk, T);
        ggml_tensor* sidx = ggml_repeat(ctx, ggml_reshape_2d(ctx, ggml_arange(ctx, 0.0f, (float) Tk, 1.0f), Tk, 1), shape_tt);
        ggml_tensor* post = ggml_repeat(ctx, ggml_reshape_2d(ctx, ggml_arange(ctx, (float) p0, (float) (p0 + T), 1.0f), 1, T), shape_tt);
        ggml_tensor* fut = ggml_clamp(ctx, ggml_sub(ctx, sidx, post), 0.0f, 1.0f);      // [Tk, T], 1 where future
        ggml_tensor* rows = ggml_view_2d(ctx, m.c_blk, Tk, 1, m.c_blk->nb[0], 0);
        ggml_tensor* donor2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Tk, T);
        ggml_tensor* bidxT = ggml_cast(ctx, ggml_repeat(ctx, rows, donor2), GGML_TYPE_I32);
        std::vector<ggml_tensor*> masks;
        for (int h = 0; h < H; ++h) {
            ggml_tensor* ah = ggml_view_3d(ctx, kbm, 1, nblk, T, kbm->nb[0], kbm->nb[2],
                                           (size_t) h * kbm->nb[1]);
            ggml_tensor* tok = ggml_get_rows(ctx, ah, bidxT);                          // [1, Tk, T]
            ggml_tensor* tok2 = ggml_view_2d(ctx, tok, Tk, T, tok->nb[2], 0);
            masks.push_back(ggml_scale(ctx, ggml_add(ctx, one_minus(tok2), fut), -1e38f));
        }
        expand(masks.back());
        return masks;
    }

    // The sparse consumer for select_top's kept set: per KV head, gather the kept blocks' K/V rows
    // straight from the cache and attend over those ~k*blk rows only, instead of graph 2's dense
    // pass over all Tk positions with the kept set folded into a mask.  The kept set is identical,
    // so the math is identical up to the softmax's reduction order over the same elements; the
    // causal term is a compact [k*blk, T] mask built from the gathered positions themselves (a
    // gathered position past the query's own position - its own block's future tokens, or a tail
    // block clamped into range - takes the same -1e38 the dense mask gives it).  Returns the
    // attention output as [n_head * head_dim, T], exactly graph 2's att.
    ggml_tensor* attend_sparse(int il, ggml_tensor* top) {
        const Mm3LayerState& s = m.ls[(size_t) il];
        const int64_t Tk = p0 + T;
        const int64_t blk = g.ix_blk;
        const int G = g.n_head / g.n_kv;
        const int k = (int) top->ne[0];
        const int64_t kept = (int64_t) k * blk;
        const float scale = 1.0f / std::sqrt((float) g.head_dim);
        ggml_tensor* q = cols3(m.c_q);
        // token offsets within a block [blk, 1, 1] and the query positions [1, T]
        ggml_tensor* offs = ggml_reshape_3d(ctx, ggml_arange(ctx, 0.0f, (float) blk, 1.0f), blk, 1, 1);
        ggml_tensor* posq = ggml_reshape_2d(ctx, ggml_arange(ctx, (float) p0, (float) (p0 + T), 1.0f), 1, T);
        std::vector<ggml_tensor*> groups;
        for (int h = 0; h < g.n_kv; ++h) {
            // this head's kept blocks as F32 token positions [blk, k, T] (unclamped: the mask
            // below is built from these, so out-of-range positions mask themselves out)
            ggml_tensor* th = ggml_view_3d(ctx, top, k, 1, T, top->nb[1], top->nb[2],
                                           (size_t) h * top->nb[1]);
            ggml_tensor* base = ggml_scale(ctx, ggml_cast(ctx, th, GGML_TYPE_F32), (float) blk);
            ggml_tensor* base_r = ggml_repeat(ctx, ggml_view_3d(ctx, base, 1, k, T, base->nb[0], base->nb[2], 0),
                                              ggml_new_tensor_3d(ctx, GGML_TYPE_F32, blk, k, T));
            ggml_tensor* offs_r = ggml_repeat(ctx, offs, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, blk, k, T));
            ggml_tensor* pf = ggml_add(ctx, base_r, offs_r);                            // [blk, k, T]
            ggml_tensor* p2f = ggml_view_2d(ctx, pf, kept, T, pf->nb[2], 0);           // [kept, T]
            ggml_tensor* p2i = ggml_cast(ctx, ggml_clamp(ctx, p2f, 0.0f, (float) (Tk - 1)), GGML_TYPE_I32);
            // the compact causal mask [kept, 1, T]: 1e38-negative where the gathered position is
            // past the query's own position
            ggml_tensor* pos_r = ggml_repeat(ctx, posq, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kept, T));
            ggml_tensor* fut = ggml_clamp(ctx, ggml_sub(ctx, p2f, pos_r), 0.0f, 1.0f);
            ggml_tensor* cmask = ggml_view_3d(ctx, ggml_scale(ctx, fut, -1e38f), kept, 1, T,
                                              (size_t) kept * 4, (size_t) kept * 4, 0);
            // the head's cache slice as a [head_dim, Tk, 1] source: get_rows wants its index
            // tensor's ne[1] to equal the source's ne[2], so the chunk's indices go in flat
            // (p2i's chunk columns are one contiguous run) and the result is viewed back as 3D
            ggml_tensor* kv = ggml_view_3d(ctx, s.kc, g.head_dim, Tk, 1, s.kc->nb[2], s.kc->nb[2],
                                           (size_t) h * s.kc->nb[1]);
            ggml_tensor* vv = ggml_view_3d(ctx, s.vc, g.head_dim, Tk, 1, s.vc->nb[2], s.vc->nb[2],
                                           (size_t) h * s.vc->nb[1]);
            std::vector<ggml_tensor*> chunks;
            for (int c0 = 0; c0 < T; c0 += m.o.attn_chunk) {
                const int tc = std::min(m.o.attn_chunk, T - c0);
                ggml_tensor* pc = ggml_view_1d(ctx, p2i, kept * tc, (size_t) c0 * p2i->nb[1]);
                ggml_tensor* kg2 = ggml_cast(ctx, ggml_get_rows(ctx, kv, pc), GGML_TYPE_F32);
                ggml_tensor* vg2 = ggml_cast(ctx, ggml_get_rows(ctx, vv, pc), GGML_TYPE_F32);
                ggml_tensor* kg = ggml_view_3d(ctx, kg2, g.head_dim, kept, tc, kg2->nb[1],
                                               kg2->nb[1] * (size_t) kept, 0);   // [head_dim, kept, tc]
                ggml_tensor* vg = ggml_view_3d(ctx, vg2, g.head_dim, kept, tc, vg2->nb[1],
                                               vg2->nb[1] * (size_t) kept, 0);
                ggml_tensor* qc = ggml_view_3d(ctx, q, g.head_dim, G, tc, q->nb[1], q->nb[2],
                                               (size_t) h * G * q->nb[1] + (size_t) c0 * q->nb[2]);
                ggml_tensor* mk = ggml_view_3d(ctx, cmask, kept, 1, tc, cmask->nb[1], cmask->nb[1],
                                               (size_t) c0 * cmask->nb[1]);
                ggml_tensor* sc = ggml_mul_mat(ctx, kg, qc);                           // [kept, G, tc]
                sc = ggml_soft_max(ctx, ggml_add(ctx, ggml_scale(ctx, sc, scale), mk));
                ggml_tensor* vt = ggml_cont(ctx, ggml_permute(ctx, vg, 1, 0, 2, 3));   // [kept, head_dim, tc]
                chunks.push_back(ggml_mul_mat(ctx, vt, sc));                           // [head_dim, G, tc]
            }
            ggml_tensor* o = chunks[0];
            for (size_t i = 1; i < chunks.size(); ++i) o = ggml_concat(ctx, o, chunks[i], 2);
            groups.push_back(o);
        }
        ggml_tensor* att = groups[0];
        for (size_t i = 1; i < groups.size(); ++i) att = ggml_concat(ctx, att, groups[i], 1);
        return ggml_cont(ctx, ggml_reshape_2d(ctx, att, (int64_t) g.n_head * g.head_dim, T));
    }

    // graph 2 of layer il: the sparse attention over the host's masks, the MLP, the residual writes;
    // the head too when last (its logits are the graph's output then)
    ggml_tensor* graph2(int il, const std::vector<ggml_tensor*>& masks, bool last, ggml_tensor** logits_out,
                        ggml_tensor* h_in = nullptr) {
        const Mm3LayerState& s = m.ls[(size_t) il];
        const int64_t Tk = p0 + T;
        const int G = g.n_head / g.n_kv;
        const float scale = 1.0f / std::sqrt((float) g.head_dim);
        ggml_tensor* q = cols3(m.c_q);
        std::vector<ggml_tensor*> groups;
        for (int h = 0; h < g.n_kv; ++h) {
            ggml_tensor* kf = ggml_cpy(ctx,
                                       ggml_view_2d(ctx, s.kc, g.head_dim, Tk, s.kc->nb[2], (size_t) h * s.kc->nb[1]),
                                       ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.head_dim, Tk));
            ggml_tensor* vf = ggml_cpy(ctx,
                                       ggml_view_2d(ctx, s.vc, g.head_dim, Tk, s.vc->nb[2], (size_t) h * s.vc->nb[1]),
                                       ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.head_dim, Tk));
            ggml_tensor* vt = ggml_cont(ctx, ggml_transpose(ctx, vf));   // [Tk, head_dim], materialised
            std::vector<ggml_tensor*> chunks;
            for (int c0 = 0; c0 < T; c0 += m.o.attn_chunk) {
                const int tc = std::min(m.o.attn_chunk, T - c0);
                ggml_tensor* qc = ggml_view_3d(ctx, q, g.head_dim, G, tc, q->nb[1], q->nb[2],
                                               (size_t) h * G * q->nb[1] + (size_t) c0 * q->nb[2]);
                ggml_tensor* mk = ggml_view_3d(ctx, masks[(size_t) h], Tk, 1, tc, masks[(size_t) h]->nb[1],
                                               masks[(size_t) h]->nb[1], (size_t) c0 * masks[(size_t) h]->nb[1]);
                ggml_tensor* sc = ggml_mul_mat(ctx, kf, qc);                       // [Tk, G, tc]
                sc = ggml_soft_max(ctx, ggml_add(ctx, ggml_scale(ctx, sc, scale), mk));
                chunks.push_back(ggml_mul_mat(ctx, vt, sc));                       // [head_dim, G, tc]
            }
            ggml_tensor* o = chunks[0];
            for (size_t i = 1; i < chunks.size(); ++i) o = ggml_concat(ctx, o, chunks[i], 2);
            groups.push_back(o);
        }
        ggml_tensor* att = groups[0];
        for (size_t i = 1; i < groups.size(); ++i) att = ggml_concat(ctx, att, groups[i], 1);
        att = ggml_cont(ctx, ggml_reshape_2d(ctx, att, (int64_t) g.n_head * g.head_dim, T));
        return graph2_tail(il, att, last, logits_out, h_in);
    }

    // the fused consumer (ggml_sparse_msa): the kernel walks select_top's kept blocks itself,
    // staging each block's rows once for the whole head group - nothing is gathered and no mask
    // is built.  Metal only; MAYA_MM3_FUSED_ATTN selects it per slice (see run_slice).
    ggml_tensor* attend_fused(int il, ggml_tensor* top) {
#ifdef MAYA_METAL_SPARSE_MSA
        const Mm3LayerState& s = m.ls[(size_t) il];
        const float scale = 1.0f / std::sqrt((float) g.head_dim);
        ggml_tensor* o = ggml_sparse_msa(ctx, cols3(m.c_q), s.kc, s.vc, top, scale, (int) p0,
                                         (int) g.ix_blk);
        return ggml_cont(ctx, ggml_reshape_2d(ctx, o, (int64_t) g.n_head * g.head_dim, T));
#else
        (void) il;
        (void) top;
        return nullptr;   // never called: fused_attn_mode() is 0 without the ggml patch
#endif
    }

    // graph 2 with the fused consumer, then the shared tail
    ggml_tensor* graph2_fused(int il, ggml_tensor* top, bool last, ggml_tensor** logits_out,
                              ggml_tensor* h_in = nullptr) {
        return graph2_tail(il, attend_fused(il, top), last, logits_out, h_in);
    }

    // the FlashKV consumer (ggml_sparse_msa_paged): the kept blocks resolve through the host's
    // page table (pt_in) into the shared pool caches or this layer's resident window (s.kc/s.vc)
    ggml_tensor* attend_fused_paged(int il, ggml_tensor* top) {
#ifdef MAYA_METAL_SPARSE_MSA_PAGED
        const Mm3LayerState& s = m.ls[(size_t) il];
        const float scale = 1.0f / std::sqrt((float) g.head_dim);
        ggml_tensor* o = ggml_sparse_msa_paged(ctx, cols3(m.c_q), m.kvp_k, m.kvp_v, top, pt_in, s.kc, s.vc,
                                               scale, (int) p0, (int) g.ix_blk);
        return ggml_cont(ctx, ggml_reshape_2d(ctx, o, (int64_t) g.n_head * g.head_dim, T));
#else
        (void) il;
        (void) top;
        return nullptr;   // never called: run_slice_paged refuses without the paged patch
#endif
    }
    ggml_tensor* graph2_fused_paged(int il, ggml_tensor* top, bool last, ggml_tensor** logits_out,
                                    ggml_tensor* h_in) {
        return graph2_tail(il, attend_fused_paged(il, top), last, logits_out, h_in);
    }

    // graph 2 with the sparse consumer: attend_sparse over select_top's kept blocks, then the
    // shared tail.  Selected per slice by sparse_slice (see run_slice).
    ggml_tensor* graph2_sparse(int il, ggml_tensor* top, bool last, ggml_tensor** logits_out,
                               ggml_tensor* h_in = nullptr) {
        return graph2_tail(il, attend_sparse(il, top), last, logits_out, h_in);
    }

    // everything in graph 2 after the attention output: the output projection, the MLP (dense
    // lead or routed + shared experts), the residual writes, and the head when last
    ggml_tensor* graph2_tail(int il, ggml_tensor* att, bool last, ggml_tensor** logits_out,
                             ggml_tensor* h_in) {
        const Mm3LayerState& s = m.ls[(size_t) il];
        ggml_tensor* base = h_in ? h_in : cols(m.c_h);
        ggml_tensor* h = ggml_add(ctx, base, mm(m.wl(il, "attn_output.weight"), att));

        ggml_tensor* xn = rms(h, m.wl(il, "ffn_norm.weight"));
        ggml_tensor* f;
        if (il < g.n_dense_lead) {
            f = ggml_swiglu_oai(ctx, mm(m.wl(il, "ffn_gate.weight"), xn), mm(m.wl(il, "ffn_up.weight"), xn),
                                g.swiglu_alpha, g.swiglu_limit);
            f = mm(m.wl(il, "ffn_down.weight"), f);
        } else {
            ggml_tensor* sh = ggml_swiglu_oai(ctx, mm(m.wl(il, "ffn_gate_shexp.weight"), xn),
                                              mm(m.wl(il, "ffn_up_shexp.weight"), xn), g.swiglu_alpha,
                                              g.swiglu_limit);
            sh = mm(m.wl(il, "ffn_down_shexp.weight"), sh);
            // the router in-graph (the GLM engine's route()): sigmoid, the correction bias, top-k, the
            // chosen probabilities renormalised and scaled
            ggml_tensor* probs = ggml_sigmoid(ctx, mm(m.wl(il, "ffn_gate_inp.weight"), xn));   // [n_expert, T]
            ggml_tensor* biased = ggml_add(ctx, probs, m.wl(il, "exp_probs_b.bias"));
            ggml_tensor* top = ggml_cont(ctx, ggml_argsort_top_k(ctx, biased, g.n_expert_used));   // [k, T]
            ggml_tensor* wts = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, g.n_expert, T), top);
            ggml_tensor* w2 = ggml_reshape_2d(ctx, wts, g.n_expert_used, T);
            ggml_tensor* sum = ggml_clamp(ctx, ggml_sum_rows(ctx, w2), 6.103515625e-5f, INFINITY);
            wts = ggml_reshape_3d(ctx, ggml_div(ctx, w2, sum), 1, g.n_expert_used, T);
            if (g.routed_scale != 1.0f) wts = ggml_scale(ctx, wts, g.routed_scale);
            if (m.use_pool) {
                // the router cut: carries out, the host pages the experts in, and
                // graph2_experts (a fresh graph) runs them from the slot ids
                expand(ggml_cpy(ctx, h, cols(m.c_ph)));
                expand(ggml_cpy(ctx, xn, cols(m.c_px)));
                expand(ggml_cpy(ctx, sh, cols(m.c_psh)));
                expand(ggml_cpy(ctx, top, cols(m.c_ptop)));
                expand(ggml_cpy(ctx, ggml_reshape_2d(ctx, wts, g.n_expert_used, T), cols(m.c_pwts)));
                routed_il = il;
                return nullptr;
            }
            ggml_tensor* x3 = ggml_reshape_3d(ctx, xn, g.n_embd, 1, T);
            ggml_tensor* up = mm_id(m.wl(il, "ffn_up_exps.weight"), x3, top);
            ggml_tensor* gate = mm_id(m.wl(il, "ffn_gate_exps.weight"), x3, top);
            ggml_tensor* hh = ggml_swiglu_oai(ctx, gate, up, g.swiglu_alpha, g.swiglu_limit);
            ggml_tensor* down = ggml_mul(ctx, mm_id(m.wl(il, "ffn_down_exps.weight"), hh, top), wts);
            ggml_tensor* routed = ggml_view_2d(ctx, down, g.n_embd, T, down->nb[2], 0);
            for (int i = 1; i < g.n_expert_used; ++i)
                routed = ggml_add(ctx, routed,
                                   ggml_view_2d(ctx, down, g.n_embd, T, down->nb[2], (size_t) i * down->nb[1]));
            f = ggml_add(ctx, routed, sh);
        }
        ggml_tensor* h2 = ggml_add(ctx, h, f);
        if (stream_out) *stream_out = h2;
        expand(ggml_cpy(ctx, h2, cols(m.c_h)));
        if (last) {
            ggml_tensor* cols_in = logits_rows > 1
                                       ? ggml_view_2d(ctx, h2, g.n_embd, logits_rows, h2->nb[1],
                                                      (size_t) (T - logits_rows) * h2->nb[1])
                                       : ggml_view_2d(ctx, h2, g.n_embd, 1, h2->nb[1],
                                                      (size_t) (T - 1) * h2->nb[1]);
            ggml_tensor* logits = mm(m.w("output.weight"), rms(cols_in, m.w("output_norm.weight")));
            ggml_set_output(logits);
            expand(logits);
            *logits_out = logits;
        }
        return h2;
    }

    // the experts half of a pooled MoE layer: the router ran in the previous graph
    // (graph2_tail's cut), the host paged the selected experts into the pool, and
    // slots ([k, T] I32, an input) says where each (expert, token) pair sits
    ggml_tensor* graph2_experts(int il, ggml_tensor* slots, bool last, ggml_tensor** logits_out) {
        ggml_tensor* xn = cols(m.c_px);
        ggml_tensor* x3 = ggml_reshape_3d(ctx, xn, g.n_embd, 1, T);
        ggml_tensor* up = mm_id(m.pool.tensor(il, 1), x3, slots);
        ggml_tensor* gate = mm_id(m.pool.tensor(il, 0), x3, slots);
        ggml_tensor* hh = ggml_swiglu_oai(ctx, gate, up, g.swiglu_alpha, g.swiglu_limit);
        ggml_tensor* wts = ggml_reshape_3d(ctx, cols(m.c_pwts), 1, g.n_expert_used, T);
        ggml_tensor* down = ggml_mul(ctx, mm_id(m.pool.tensor(il, 2), hh, slots), wts);
        ggml_tensor* routed = ggml_view_2d(ctx, down, g.n_embd, T, down->nb[2], 0);
        for (int i = 1; i < g.n_expert_used; ++i)
            routed = ggml_add(ctx, routed,
                               ggml_view_2d(ctx, down, g.n_embd, T, down->nb[2], (size_t) i * down->nb[1]));
        ggml_tensor* f = ggml_add(ctx, routed, cols(m.c_psh));
        ggml_tensor* h2 = ggml_add(ctx, cols(m.c_ph), f);
        if (stream_out) *stream_out = h2;
        expand(ggml_cpy(ctx, h2, cols(m.c_h)));
        if (last) {
            ggml_tensor* cols_in = logits_rows > 1
                                       ? ggml_view_2d(ctx, h2, g.n_embd, logits_rows, h2->nb[1],
                                                      (size_t) (T - logits_rows) * h2->nb[1])
                                       : ggml_view_2d(ctx, h2, g.n_embd, 1, h2->nb[1],
                                                      (size_t) (T - 1) * h2->nb[1]);
            ggml_tensor* logits = mm(m.w("output.weight"), rms(cols_in, m.w("output_norm.weight")));
            ggml_set_output(logits);
            expand(logits);
            *logits_out = logits;
        }
        return h2;
    }
};

}  // namespace

bool Mm3Metal::Impl::compute(ggml_cgraph* gf,
                             const std::vector<std::pair<ggml_tensor*, std::vector<uint8_t>>>& up,
                             std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        err = "cannot allocate the compute graph";
        return false;
    }
    for (const auto& [t, d] : up) {
        if (!t->buffer) {
            std::fprintf(stderr, "compute: upload tensor has no buffer: name='%s' type=%d ne=[%lld,%lld,%lld] bytes=%zu\n",
                         ggml_get_name(t), (int) t->type, (long long) t->ne[0], (long long) t->ne[1],
                         (long long) t->ne[2], d.size());
            err = "compute: an upload tensor has no backend buffer (see stderr)";
            return false;
        }
        ggml_backend_tensor_set(t, d.data(), 0, d.size());
    }
    const auto t1 = std::chrono::steady_clock::now();
    st.host_seconds += std::chrono::duration<double>(t1 - t0).count();
    ++st.graphs;
    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
        err = "the compute graph failed";
        return false;
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    st.gpu_seconds += dt;
    if (std::getenv("MAYA_METAL_PROFILE"))
        std::fprintf(stderr, "graph %d nodes %.1f ms\n", ggml_graph_n_nodes(gf), dt * 1e3);
    return true;
}

// ref.py's msa_select on the host, from graph 1's scores [Tk, ix_heads, T]: per (group, query) the kept
// blocks become a 0 / -inf mask [Tk, T] per group (graph 2 broadcasts it over the group's query heads).
// The fallback path - Builder::select builds the same masks in-graph for the shipped geometry.
bool select_masks(const Mm3Geometry& g, const float* scores, int64_t Tk, int T, int64_t p0,
                  std::vector<std::vector<float>>& masks) {
    const int64_t nblk = (Tk + g.ix_blk - 1) / g.ix_blk;
    masks.assign((size_t) g.ix_heads, std::vector<float>((size_t) Tk * T, -INFINITY));
    std::vector<float> bs((size_t) nblk);
    std::vector<int> order((size_t) nblk);
    for (int h = 0; h < g.ix_heads; ++h) {
        float* mk = masks[(size_t) h].data();
        for (int t = 0; t < T; ++t) {
            const int64_t p = p0 + t;
            const int64_t qb = p / g.ix_blk;
            const float* sc = scores + (size_t) h * Tk + (size_t) t * Tk * g.ix_heads;
            for (int64_t b = 0; b <= qb; ++b) {
                const int64_t s0 = b * g.ix_blk, s1 = std::min(s0 + g.ix_blk, p + 1);
                float mx = -INFINITY;
                for (int64_t s = s0; s < s1; ++s) mx = std::max(mx, sc[s]);
                bs[(size_t) b] = mx;
            }
            // the local blocks are forced in, then the best of the rest up to topk in total
            std::vector<char> kept((size_t) nblk, 0);
            int n_kept = 0;
            for (int64_t b = std::max<int64_t>(0, qb - g.ix_local + 1); b <= qb; ++b) {
                kept[(size_t) b] = 1;
                ++n_kept;
            }
            if (n_kept < g.ix_topk) {
                std::iota(order.begin(), order.begin() + (qb + 1), 0);
                std::sort(order.begin(), order.begin() + (qb + 1),
                          [&](int a, int b) { return bs[(size_t) a] > bs[(size_t) b]; });
                for (int64_t i = 0; i <= qb && n_kept < g.ix_topk; ++i) {
                    const int b = order[(size_t) i];
                    if (!kept[(size_t) b]) {
                        kept[(size_t) b] = 1;
                        ++n_kept;
                    }
                }
            }
            for (int64_t s = 0; s <= p; ++s)
                if (kept[(size_t) (s / g.ix_blk)]) mk[(size_t) t * Tk + s] = 0.0f;
        }
    }
    return true;
}

// Whether Builder::select can build the masks in-graph for this geometry: one mask per index head is
// what graph 2 consumes (a mask per KV head), the boost arithmetic needs the local window inside the
// top-k, and ix_local >= 1 keeps the query's own block force-kept so its pooled score (the one block
// whose max runs over future tokens too) is never compared.  MAYA_MM3_HOST_SELECT forces the host path.
static bool gpu_select_ok(const Mm3Geometry& g) {
    if (std::getenv("MAYA_MM3_HOST_SELECT")) return false;
    return g.ix_heads == g.n_kv && g.ix_blk >= 1 && g.ix_topk >= 1 && g.ix_local >= 1 &&
           g.ix_local <= g.ix_topk;
}

// Whether this slice takes the sparse consumer (attend_sparse) instead of the dense mask path.
// Measured on the M5 Max with the production pack (2026-11-28, A/B in docs/MM3-SPARSE-ATTN.md):
// at prefill slices (T = 512) the graph-op gather materialises each query's own kept K/V and
// loses badly to the dense GEMM path (53-89 tok/s vs 75-293), but at decode slices (T = 1) the
// gather is tiny and the dense path's per-token full-cache copies dominate - at 10.6K context
// sparse decodes at 12.3 tok/s against dense's 2.5, and at short context the two are level
// (~17 vs ~16).  So: sparse for decode-sized slices (T <= 8 also covers a DSpark verify window),
// dense for everything bigger.  Default on; MAYA_MM3_NO_SPARSE forces the dense path everywhere.
static bool kv_q4() {
    static const bool on = std::getenv("MAYA_MM3_KV_Q4") != nullptr;
    return on;
}

static bool sparse_slice(int T) {
    if (kv_q4()) return false;  // graph-op sparse reads the caches with get_rows; Q4 needs the fused kernel
    if (std::getenv("MAYA_MM3_NO_SPARSE")) return false;
    return T <= 8;
}

// The fused kernel is the default consumer: it beat dense and the graph-op gather at every
// measured point (2026-11-28: prefill 216 vs 75 tok/s at 25K context, decode 17.0 vs 12.3 vs
// 2.5 at 10.6K).  MAYA_MM3_NO_FUSED restores the hybrid gate (graph-op sparse for decode
// slices, dense for prefill); MAYA_MM3_FUSED_ATTN = 0 / "prefill" / "decode" scopes it for
// A/B runs.  Compiled out entirely without the ggml patch.
static int fused_attn_mode() {
#ifdef MAYA_METAL_SPARSE_MSA
    if (kv_q4()) return 1;
    if (std::getenv("MAYA_MM3_NO_FUSED")) return 0;
    const char* v = std::getenv("MAYA_MM3_FUSED_ATTN");
    if (!v || !*v) return 1;
    if (*v == '0') return 0;
    const std::string sv(v);
    if (sv == "prefill") return 2;
    if (sv == "decode") return 3;
    return 1;
#else
    return 0;
#endif
}

// Byte budget for one committed fused graph.  The node-count barrier alone is not
// context-safe: the indexer scores cost Tk * ix_heads * T * 4 bytes per layer, so a
// graph that fits at 25K context OOMs the Metal backend at 65K (seen 2026-11-28: the
// backend wedged mid-prefill and every later request failed).  MAYA_MM3_FUSE_MB
// overrides the budget in MiB (default 3072).
static int64_t fuse_byte_budget() {
    const char* v = std::getenv("MAYA_MM3_FUSE_MB");
    const int64_t mb = v ? std::atoll(v) : 3072;
    return (mb > 0 ? mb : 3072) << 20;
}

bool Mm3Metal::Impl::run_slice(const int32_t* tok, int T, std::vector<float>& logits, std::string& err,
                               int logits_rows, std::vector<float>* rows_out) {
    const size_t mem = ggml_tensor_overhead() * kGraphNodes + ggml_graph_overhead_custom(kGraphNodes, false);
    if (arena.size() < mem) arena.resize(mem);
    const int64_t Tk = pos + T;
    std::vector<int32_t> ids(tok, tok + T);
    // one fused layer's context-scaling transient (the indexer scores, F32) plus a
    // fixed allowance for the rest of the layer's intermediates
    const int64_t layer_bytes = Tk * (int64_t) g.ix_heads * T * 4 + (16 << 20);
    const bool gpu_sel = gpu_select_ok(g);
    if (use_pool && !gpu_sel) {
        err = "the expert pool needs the in-graph block selection path";
        return false;
    }
    // the sparse consumer (attend_sparse) for the fused path: same kept set, gathered instead of
    // densified - gated per slice by sparse_slice (decode-sized slices only, see its note)
    const bool sparse = gpu_sel && sparse_slice(T);
    const int fmode = fused_attn_mode();
    const bool fused = gpu_sel && o.use_gpu && fmode != 0 &&
                       (fmode == 1 || (fmode == 2 && !sparse_slice(T)) ||
                        (fmode == 3 && sparse_slice(T)));
    // the scores readback is the host path's alone (select_masks' input, in the two-graph branch
    // below); the fused path never touches it, and on a long prompt it is pure waste - at the
    // 65,536-token cap with a 512-token slice it zero-fills ~512 MB on every slice
    std::vector<float> scores;
    if (!gpu_sel) scores.resize((size_t) Tk * g.ix_heads * T);
    std::vector<std::vector<float>> masks;
    // the draft's taps: this slice's output streams at the tap layers, tap-major [NT][T][dim]
    const std::vector<int>& dtaps = has_draft ? draft.geo().taps : std::vector<int>();
    std::vector<float> taps_stage;
    if (has_draft) taps_stage.assign((size_t) dtaps.size() * T * g.n_embd, 0.0f);
    auto tap_j = [&](int il) {
        for (size_t j = 0; j < dtaps.size(); ++j)
            if (dtaps[j] == il) return (int) j;
        return -1;
    };
    // the readbacks after a layer's attending graph: the last layer's logits and the draft's taps
    auto finish = [&](ggml_tensor* logits_t, ggml_tensor* tap_t, int tj, bool last) {
        if (last) {
            if (rows_out) {
                std::vector<float> all((size_t) g.n_vocab * logits_rows);
                ggml_backend_tensor_get(logits_t, all.data(), 0, all.size() * sizeof(float));
                rows_out->assign((size_t) T * g.n_vocab, 0.0f);
                for (int r = 0; r < logits_rows; ++r)
                    for (int v = 0; v < g.n_vocab; ++v)
                        (*rows_out)[(size_t) (T - logits_rows + r) * g.n_vocab + v] =
                            all[(size_t) v + (size_t) r * g.n_vocab];
                logits.assign(all.begin() + (size_t) (logits_rows - 1) * g.n_vocab, all.end());
            } else {
                logits.resize((size_t) g.n_vocab);
                ggml_backend_tensor_get(logits_t, logits.data(), 0, logits.size() * sizeof(float));
            }
        }
        if (tj >= 0 && tap_t) {
            std::vector<float> h2((size_t) g.n_embd * T);
            ggml_backend_tensor_get(tap_t, h2.data(), 0, h2.size() * sizeof(float));
            float* dst = taps_stage.data() + (size_t) tj * T * g.n_embd;
            for (int t = 0; t < T; ++t)
                for (int d = 0; d < g.n_embd; ++d)
                    dst[(size_t) t * g.n_embd + d] = h2[(size_t) d + (size_t) t * g.n_embd];
        }
    };
    ggml_context* fuse_ctx = nullptr;
    Builder* fuse_b = nullptr;
    ggml_tensor* fuse_h = nullptr;
    int fuse_layers = 0;   // layers built into the current fused graph
    // MAYA_MM3_IKC_SHARE=N: layers with il % N != 0 reuse the previous scoring layer's kept
    // blocks and skip their own indexer scan (IndexShare-style). share_top lives in the
    // current segment's graph; it is reset wherever the segment is committed or cut.
    static const int ikc_share = [] { const char* e = std::getenv("MAYA_MM3_IKC_SHARE");
                                      return e ? std::max(1, std::atoi(e)) : 1; }();
    ggml_tensor* share_top = nullptr;
    std::vector<std::pair<ggml_tensor*, int>> pending_taps;   // (tap tensor, tap index) awaiting the segment's end
    if (kv_ssd)
        return run_slice_paged(tok, T, logits, err, logits_rows, rows_out, finish, tap_j, taps_stage,
                               has_draft);
    for (int il = 0; il < g.n_layer; ++il) {
        const bool last = il == g.n_layer - 1;
        ggml_tensor* logits_t = nullptr;
        if (gpu_sel) {
            // Several layers per commit. The per-layer graph was already fused (graph 1 + select +
            // graph 2); the remaining cost is the drain between layers. The next layer takes the
            // previous layer's h2 directly, so the write to c_h does not have to land first. Commit
            // at a draft tap (the host reads it), at the last layer, when the graph is half full,
            // or always when MAYA_MM3_NO_FUSE is set.
            const bool fuse = std::getenv("MAYA_MM3_NO_FUSE") == nullptr;
            if (!fuse_ctx) {
                ggml_init_params ip{mem, arena.data(), true};
                fuse_ctx = ggml_init(ip);
                fuse_b = new Builder(*this, g, fuse_ctx, ggml_new_graph_custom(fuse_ctx, kGraphNodes, false), T, pos, {});
            }
            ggml_tensor* idt = nullptr;
            if (il == 0)
                idt = fuse_b->input(GGML_TYPE_I32, T, 1, ids.data(), ids.size() * 4);
            const bool reuse_top = ikc_share > 1 && share_top != nullptr &&
                                   (il % ikc_share) != 0 && (fused || sparse);
            ggml_tensor* sc = fuse_b->graph1(il, idt, fuse_h, !reuse_top);
            ggml_tensor* tap_t = nullptr;
            const int tj = tap_j(il);
            fuse_b->stream_out = tj >= 0 ? &tap_t : nullptr;
            if (last) fuse_b->logits_rows = logits_rows;
            ggml_tensor* h2;
            if (fused) {
                ggml_tensor* top = reuse_top ? share_top : fuse_b->select_top(sc).top;
                if (!reuse_top) share_top = top;
                h2 = fuse_b->graph2_fused(il, top, last, &logits_t, fuse_h);
            } else if (sparse) {
                ggml_tensor* top = reuse_top ? share_top : fuse_b->select_top(sc).top;
                if (!reuse_top) share_top = top;
                h2 = fuse_b->graph2_sparse(il, top, last, &logits_t, fuse_h);
            } else {
                std::vector<ggml_tensor*> mt = fuse_b->select(sc);
                h2 = fuse_b->graph2(il, mt, last, &logits_t, fuse_h);
            }
            if (fuse_b->routed_il >= 0) {
                // the router cut: commit here, page the layer's experts in, and
                // continue this segment with the experts graph
                const int ril = fuse_b->routed_il;
                std::vector<std::pair<ggml_tensor*, std::vector<uint8_t>>> up0;
                for (Upload& u : fuse_b->uploads) up0.push_back({u.t, std::move(u.data)});
                const bool ok0 = compute(fuse_b->gf, up0, err);
                if (ok0) {
                    for (auto& pt : pending_taps) finish(nullptr, pt.first, pt.second, false);
                }
                pending_taps.clear();
                delete fuse_b;
                fuse_b = nullptr;
                fuse_layers = 0;
                ggml_free(fuse_ctx);
                fuse_ctx = nullptr;
                fuse_h = nullptr;
                share_top = nullptr;
                if (!ok0) return false;
                const int k = g.n_expert_used;
                std::vector<int32_t> topbuf((size_t) k * o.n_ubatch);
                ggml_backend_tensor_get(c_ptop, topbuf.data(), 0, topbuf.size() * sizeof(int32_t));
                std::vector<int32_t> experts((size_t) k * T), slots((size_t) k * T);
                std::copy(topbuf.begin(), topbuf.begin() + (size_t) k * T, experts.begin());
                pool.count(ril, experts.data(), experts.size());
                if (!pool.ensure(ril, experts.data(), experts.size(), slots.data(), err)) return false;
                ggml_init_params ip2{mem, arena.data(), true};
                fuse_ctx = ggml_init(ip2);
                fuse_b = new Builder(*this, g, fuse_ctx, ggml_new_graph_custom(fuse_ctx, kGraphNodes, false), T, pos, {});
                ggml_tensor* sl = fuse_b->input(GGML_TYPE_I32, k, T, slots.data(), slots.size() * sizeof(int32_t));
                ggml_tensor* tap2 = nullptr;
                if (tj >= 0) fuse_b->stream_out = &tap2;
                if (last) fuse_b->logits_rows = logits_rows;
                h2 = fuse_b->graph2_experts(ril, sl, last, &logits_t);
                if (tj >= 0 && tap2) {
                    ggml_set_output(tap2);
                    pending_taps.push_back({tap2, tj});
                }
            }
            fuse_h = h2;
            ++fuse_layers;
            if (tj >= 0 && tap_t) {
                ggml_set_output(tap_t);   // keep the tap's buffer alive to the segment's end
                pending_taps.push_back({tap_t, tj});
            }
            const bool barrier = !fuse || last || ggml_graph_n_nodes(fuse_b->gf) > 16000 ||
                                 (int64_t) fuse_layers * layer_bytes > fuse_byte_budget();
            if (barrier) {
                std::vector<std::pair<ggml_tensor*, std::vector<uint8_t>>> up;
                for (Upload& u : fuse_b->uploads) up.push_back({u.t, std::move(u.data)});
                const bool ok = compute(fuse_b->gf, up, err);
                if (ok) {
                    finish(logits_t, nullptr, -1, last);
                    for (auto& pt : pending_taps) finish(nullptr, pt.first, pt.second, false);
                }
                pending_taps.clear();
                delete fuse_b;
                fuse_b = nullptr;
                fuse_layers = 0;
                ggml_free(fuse_ctx);
                fuse_ctx = nullptr;
                fuse_h = nullptr;
                share_top = nullptr;
                if (!ok) return false;
            }
            continue;
        }
        for (int part = 0; part < 2; ++part) {
            ggml_init_params ip{mem, arena.data(), true};
            ggml_context* ctx = ggml_init(ip);
            Builder b{*this, g, ctx, ggml_new_graph_custom(ctx, kGraphNodes, false), T, pos, {}};
            std::vector<std::pair<ggml_tensor*, std::vector<uint8_t>>> up;
            if (part == 0) {
                ggml_tensor* idt = nullptr;
                if (il == 0)
                    idt = b.input(GGML_TYPE_I32, T, 1, ids.data(), ids.size() * 4);
                ggml_tensor* sc = b.graph1(il, idt);
                for (Upload& u : b.uploads) up.push_back({u.t, std::move(u.data)});
                if (!compute(b.gf, up, err)) {
                    ggml_free(ctx);
                    return false;
                }
                ggml_backend_tensor_get(sc, scores.data(), 0, scores.size() * sizeof(float));
                ggml_free(ctx);
                if (!select_masks(g, scores.data(), Tk, T, pos, masks)) {
                    err = "block selection failed";
                    return false;
                }
            } else {
                std::vector<ggml_tensor*> mt;
                for (int h = 0; h < g.ix_heads; ++h)
                    mt.push_back(b.input(GGML_TYPE_F32, Tk, T, masks[(size_t) h].data(),
                                         masks[(size_t) h].size() * sizeof(float)));
                ggml_tensor* tap_t = nullptr;
                const int tj = tap_j(il);
                b.stream_out = tj >= 0 ? &tap_t : nullptr;
                if (last) b.logits_rows = logits_rows;
                b.graph2(il, mt, last, &logits_t);
                for (Upload& u : b.uploads) up.push_back({u.t, std::move(u.data)});
                if (!compute(b.gf, up, err)) {
                    ggml_free(ctx);
                    return false;
                }
                finish(logits_t, tap_t, tj, last);
                ggml_free(ctx);
            }
        }
    }
    if (has_draft && !draft.context(taps_stage.data(), T, pos, err)) return false;
    return true;
}

// ---------------------------------------------------------------- FlashKV (MAYA_MM3_KV_SSD)
//
// The paged forward (docs/FLASHKV-DESIGN.md): the layers' kc/vc are resident windows of kv_win
// positions. A sub-slice never crosses a window wrap and never exceeds one indexer block, so a
// layer's cache writes land inside one window block per cache. Per layer the flow is two graphs
// with a host step between them - graph A writes the new K/V into the window and runs the
// indexer to its top-k, the host resolves those blocks through the page table (window first,
// then the SSD-backed pool, faulting pages in and syncing their bytes into the shared pool
// tensors), and graph B runs the paged fused consumer over the table. The indexer cache stays
// fully resident: it is what makes the selections the table is built from.

bool Mm3Metal::Impl::kv_spill_wb(int il, int64_t wb, std::string& err) {
    const Mm3LayerState& s = ls[(size_t) il];
    const int32_t lb = kv_win_blk[(size_t) il][(size_t) wb];
    if (lb < 0 || kv_on_disk[(size_t) il][(size_t) lb]) return true;
    const size_t kb = (size_t) g.ix_blk * s.kc->nb[2];   // vc shares kc's shape and type
    std::vector<uint8_t> page(kv_store->page_bytes());
    ggml_backend_tensor_get(s.kc, page.data(), (size_t) wb * kb, kb);
    ggml_backend_tensor_get(s.vc, page.data() + kb, (size_t) wb * kb, kb);
    if (!kv_pool->store_page(mm3kv::page_id((uint32_t) il, (uint64_t) lb, (uint64_t) kv_pages_ctx),
                             page.data())) {
        err = "FlashKV: the KV store refused a spilled block";
        return false;
    }
    kv_on_disk[(size_t) il][(size_t) lb] = 1;
    return true;
}

bool Mm3Metal::Impl::kv_spill_all(std::string& err) {
    const int64_t wblk = kv_win / g.ix_blk;
    for (int il = 0; il < g.n_layer; ++il)
        for (int64_t wb = 0; wb < wblk; ++wb)
            if (!kv_spill_wb(il, wb, err)) return false;
    if (!kv_store->sync()) {
        err = "FlashKV: the KV store would not sync";
        return false;
    }
    return true;
}

bool Mm3Metal::Impl::kv_write_meta(int64_t at_pos, std::string& err) {
    const ggml_type kv_type = std::getenv("MAYA_MM3_KV_Q4") ? GGML_TYPE_Q4_0 : GGML_TYPE_BF16;
    std::ofstream out(kv_ssd_dir + "/session.meta", std::ios::trunc);
    if (!out) {
        err = "FlashKV: cannot write the session meta in " + kv_ssd_dir;
        return false;
    }
    out << "pos " << at_pos << "\nn_ctx " << n_ctx << "\nblk " << g.ix_blk << "\nhead_dim " << g.head_dim
        << "\nn_kv " << g.n_kv << "\nkv_type " << (int) kv_type << "\nwin " << kv_win << "\n";
    return (bool) out;
}

void Mm3Metal::Impl::kv_reset_state() {
    kv_win_blk.assign((size_t) g.n_layer, std::vector<int32_t>((size_t) (kv_win / g.ix_blk), -1));
    kv_on_disk.assign((size_t) g.n_layer, std::vector<uint8_t>((size_t) kv_pages_ctx, 0));
    kv_slot_ver.assign((size_t) kv_pool_pages, 0);
    if (kv_store) kv_pool.reset(new mm3kv::PagePool(*kv_store, (size_t) kv_pool_pages));
    kv_saved_pos = 0;
    // kv_restore_pos survives reset(): load() reads the meta in init_state, then reset() runs
    // before kv_apply_restore consumes it - clearing it here would silently drop every restore
}

void Mm3Metal::Impl::kv_apply_restore() {
    const int64_t blk = g.ix_blk;
    const int64_t wblk = kv_win / blk;
    const int64_t rb = kv_restore_pos / blk;   // the block holding the resume position (partly live)
    std::vector<uint8_t> page(kv_store->page_bytes());
    for (int il = 0; il < g.n_layer; ++il) {
        Mm3LayerState& s = ls[(size_t) il];
        const size_t kb = (size_t) blk * s.kc->nb[2];
        for (int64_t b = 0; b < rb; ++b) kv_on_disk[(size_t) il][(size_t) b] = 1;
        for (int64_t b = std::max<int64_t>(0, rb - wblk + 1); b <= rb; ++b) {
            kv_win_blk[(size_t) il][(size_t) (b % wblk)] = (int32_t) b;
            if (!kv_store->read(mm3kv::page_id((uint32_t) il, (uint64_t) b, (uint64_t) kv_pages_ctx),
                                page.data()))
                continue;
            ggml_backend_tensor_set(s.kc, page.data(), (size_t) (b % wblk) * kb, kb);
            ggml_backend_tensor_set(s.vc, page.data() + kb, (size_t) (b % wblk) * kb, kb);
        }
    }
    kv_saved_pos = kv_restore_pos;
}

bool Mm3Metal::Impl::run_slice_paged(const int32_t* tok, int T, std::vector<float>& logits, std::string& err,
                                     int logits_rows, std::vector<float>* rows_out,
                                     const std::function<void(ggml_tensor*, ggml_tensor*, int, bool)>& finish,
                                     const std::function<int(int)>& tap_j, std::vector<float>& taps_stage,
                                     bool has_draft) {
#ifdef MAYA_METAL_SPARSE_MSA_PAGED
    (void) rows_out;   // the readbacks go through run_slice's finish, which holds it
    if (!gpu_select_ok(g)) {
        err = "FlashKV needs the in-graph block selection path";
        return false;
    }
    if (fused_attn_mode() == 0) {
        err = "FlashKV needs the fused sparse consumer (ggml_sparse_msa)";
        return false;
    }
    const size_t mem = ggml_tensor_overhead() * kGraphNodes + ggml_graph_overhead_custom(kGraphNodes, false);
    if (arena.size() < mem) arena.resize(mem);
    const int64_t blk = g.ix_blk;
    const int64_t wblk = kv_win / blk;
    std::vector<int32_t> ids(tok, tok + T);
    int done = 0;
    while (done < T) {
        const int64_t cur = pos + done;
        int n;
        if (has_draft) {
            if (T > blk || cur % kv_win + T > kv_win) {
                err = "FlashKV: a draft verify slice must fit one block inside the window";
                return false;
            }
            n = T;
        } else {
            n = (int) std::min<int64_t>({(int64_t) (T - done), blk, kv_win - (cur % kv_win)});
        }
        const bool fin_slice = done + n == T;
        for (int il = 0; il < g.n_layer; ++il) {
            const bool last = il == g.n_layer - 1;
            const bool fin = last && fin_slice;
            Mm3LayerState& s = ls[(size_t) il];
            // claim this sub-slice's window blocks: spill what they hold first, and mark the
            // claimed blocks' disk copies stale (the window is the live copy from here on)
            const int64_t wb0 = (cur % kv_win) / blk;
            const int64_t wbn = (cur % kv_win + n - 1) / blk;
            for (int64_t wb = wb0; wb <= wbn; ++wb) {
                if (!kv_spill_wb(il, wb, err)) return false;
                const int32_t lb = (int32_t) (cur / blk + (wb - wb0));
                kv_win_blk[(size_t) il][(size_t) wb] = lb;
                kv_on_disk[(size_t) il][(size_t) lb] = 0;
            }
            // graph A: projections, the windowed cache writes, the indexer scores, the top-k
            std::vector<int32_t> topc;
            int topk = 0;
            {
                ggml_init_params ip{mem, arena.data(), true};
                ggml_context* ctx = ggml_init(ip);
                Builder b{*this, g, ctx, ggml_new_graph_custom(ctx, kGraphNodes, false), n, cur, {}};
                b.cache_win = kv_win;
                ggml_tensor* idt = nullptr;
                if (il == 0) idt = b.input(GGML_TYPE_I32, n, 1, ids.data() + done, (size_t) n * 4);
                ggml_tensor* sc = b.graph1(il, idt);
                Builder::SelTop sel = b.select_top(sc);
                ggml_set_output(sel.top);
                b.expand(sel.top);   // FlashKV fix 2026-12-08: without the expand, select_top's
                                     // chain (and its scalar `one` input) never enters the graph,
                                     // gets no backend buffer, and the upload aborts the process
                std::vector<std::pair<ggml_tensor*, std::vector<uint8_t>>> up;
                for (Upload& u : b.uploads) up.push_back({u.t, std::move(u.data)});
                const bool okc = compute(b.gf, up, err);
                if (okc) {
                    topk = (int) sel.top->ne[0];
                    const int64_t s0 = sel.top->nb[0] / 4, s1 = sel.top->nb[1] / 4, s2 = sel.top->nb[2] / 4;
                    std::vector<int32_t> raw(ggml_nbytes(sel.top) / 4);
                    ggml_backend_tensor_get(sel.top, raw.data(), 0, raw.size() * 4);
                    topc.assign((size_t) topk * g.ix_heads * n, 0);
                    for (int t = 0; t < n; ++t)
                        for (int h = 0; h < g.ix_heads; ++h)
                            for (int j = 0; j < topk; ++j)
                                topc[((size_t) t * g.ix_heads + h) * topk + j] =
                                    raw[(size_t) (j * s0 + h * s1 + t * s2)];
                }
                ggml_free(ctx);
                if (!okc) return false;
            }
            if (kv_trace) {
                for (int t = 0; t < n; ++t)
                    for (int h = 0; h < g.ix_heads; ++h)
                        for (int j = 0; j < topk; ++j)
                            std::fprintf(kv_trace, "%lld,%d,%d\n", (long long) (cur + t), il,
                                         topc[((size_t) t * g.ix_heads + h) * topk + j]);
                std::fflush(kv_trace);
            }
            // the page table: window first, then the pool. A block the table cannot place stays
            // -1 and the kernel skips it - never read as another block.
            std::vector<int32_t> pt((size_t) kv_pages_ctx, -1);
            std::vector<int32_t> seen;
            {
                std::vector<char> inseen((size_t) kv_pages_ctx, 0);
                for (int32_t lb : topc) {
                    if (lb < 0 || lb >= kv_pages_ctx || inseen[(size_t) lb]) continue;
                    inseen[(size_t) lb] = 1;
                    seen.push_back(lb);
                    if (kv_win_blk[(size_t) il][(size_t) (lb % wblk)] == lb) {
                        pt[(size_t) lb] = (int32_t) (-(lb % wblk) - 2);
                        continue;
                    }
                    if (!kv_on_disk[(size_t) il][(size_t) lb]) continue;
                    const uint64_t pid = mm3kv::page_id((uint32_t) il, (uint64_t) lb, (uint64_t) kv_pages_ctx);
                    const uint8_t* bytes = kv_pool->acquire(pid);
                    if (!bytes) continue;
                    const int slot = kv_pool->slot_of(pid);
                    const uint64_t ver = kv_pool->version_of(pid);
                    if (slot >= 0 && kv_slot_ver[(size_t) slot] != ver) {
                        const size_t kb = (size_t) blk * s.kc->nb[2];
                        ggml_backend_tensor_set(kvp_k, bytes, (size_t) slot * kb, kb);
                        ggml_backend_tensor_set(kvp_v, bytes + kb, (size_t) slot * kb, kb);
                        kv_slot_ver[(size_t) slot] = ver;
                    }
                    kv_pool->release(pid);
                    pt[(size_t) lb] = slot;
                }
            }
            // the next layer will likely want the same blocks: warm them while this layer runs
            if (il + 1 < g.n_layer)
                for (int32_t lb : seen)
                    if (kv_on_disk[(size_t) (il + 1)][(size_t) lb])
                        kv_pool->prefetch(mm3kv::page_id((uint32_t) (il + 1), (uint64_t) lb,
                                                         (uint64_t) kv_pages_ctx));
            // graph B: the paged fused consumer + the shared tail
            {
                ggml_init_params ip{mem, arena.data(), true};
                ggml_context* ctx = ggml_init(ip);
                Builder b{*this, g, ctx, ggml_new_graph_custom(ctx, kGraphNodes, false), n, cur, {}};
                ggml_tensor* top_in = b.input(GGML_TYPE_I32, topk, g.ix_heads, topc.data(),
                                              topc.size() * 4, n);
                b.pt_in = b.input(GGML_TYPE_I32, kv_pages_ctx, 1, pt.data(), pt.size() * 4);
                ggml_tensor* tap_t = nullptr;
                const int tj = tap_j(il);
                b.stream_out = tj >= 0 ? &tap_t : nullptr;
                if (fin) b.logits_rows = logits_rows;
                ggml_tensor* logits_t = nullptr;
                b.graph2_fused_paged(il, top_in, fin, &logits_t, nullptr);
                std::vector<std::pair<ggml_tensor*, std::vector<uint8_t>>> up;
                for (Upload& u : b.uploads) up.push_back({u.t, std::move(u.data)});
                const bool okc = compute(b.gf, up, err);
                if (okc) finish(fin ? logits_t : nullptr, tap_t, tj, fin);
                ggml_free(ctx);
                if (!okc) return false;
            }
        }
        done += n;
    }
    if (has_draft && !draft.context(taps_stage.data(), T, pos, err)) return false;
    if (kv_save && pos + T - kv_saved_pos >= blk) {
        if (!kv_spill_all(err)) return false;
        if (!kv_write_meta(pos + T, err)) return false;
        kv_saved_pos = pos + T;
    }
    return true;
#else
    (void) tok; (void) logits; (void) logits_rows; (void) rows_out; (void) finish; (void) tap_j;
    (void) taps_stage; (void) has_draft;
    err = "FlashKV: this build has no paged sparse-msa (the metal-sparse-msa-paged patch did not apply)";
    return false;
#endif
}

// ---------------------------------------------------------------- public API

Mm3Metal::Mm3Metal() : p_(new Impl) {}
Mm3Metal::~Mm3Metal() = default;

void Mm3Metal::set_options(const Mm3Options& o) { p_->o = o; }

bool Mm3Metal::load(const std::string& path, int64_t max_ctx, std::string& err) {
    Impl& m = *p_;
    if (max_ctx < 1 || m.o.n_ubatch < 1 || m.o.attn_chunk < 1) {
        err = "the context, the slice and the attention chunk need at least one token";
        return false;
    }
    m.n_ctx = max_ctx;
    if (const char* d = std::getenv("MAYA_MM3_KV_SSD_DIR")) m.kv_ssd_dir = d;
    else m.kv_ssd_dir = path + ".kvssd";
    if (std::getenv("MAYA_MM3_KV_SSD")) std::filesystem::create_directories(m.kv_ssd_dir);
    if (!m.open_files(path, err) || !m.read_geometry(err) || !m.init_backends(err) || !m.load_weights(err) ||
        !m.init_state(err))
        return false;
    reset();
    if (m.kv_ssd && m.kv_restore_pos > 0) {
        m.kv_apply_restore();
        m.pos = m.kv_restore_pos;
        m.kv_restore_pos = 0;   // consumed: a later reset() starts a fresh session, not a restore
    }
    return true;
}

void Mm3Metal::reset() {
    p_->pos = 0;
    p_->snap_pos = -1;
    if (p_->kv_ssd) p_->kv_reset_state();
    if (p_->has_draft) p_->draft.reset_context();
}

bool Mm3Metal::save_kv_session(std::string& err) {
    Impl& m = *p_;
    if (!m.kv_ssd) {
        err = "FlashKV is off (MAYA_MM3_KV_SSD is not set)";
        return false;
    }
    if (!m.kv_spill_all(err)) return false;
    if (!m.kv_write_meta(m.pos, err)) return false;
    m.kv_saved_pos = m.pos;
    return true;
}

void Mm3Metal::snapshot_save() { p_->snap_pos = p_->pos; }

bool Mm3Metal::snapshot_restore() {
    if (p_->snap_pos < 0) return false;
    p_->pos = p_->snap_pos;
    return true;
}

int64_t Mm3Metal::snapshot_position() const { return p_->snap_pos; }
int Mm3Metal::ubatch() const { return p_->o.n_ubatch; }

bool Mm3Metal::forward(const std::vector<int32_t>& tokens, std::vector<float>& logits, std::string& err) {
    Impl& m = *p_;
    if (tokens.empty()) {
        err = "empty forward";
        return false;
    }
    if (m.pos + (int64_t) tokens.size() > m.n_ctx) {
        err = "context full (" + std::to_string(m.n_ctx) + " tokens)";
        return false;
    }
    for (size_t at = 0; at < tokens.size(); at += (size_t) m.o.n_ubatch) {
        const int n = (int) std::min(tokens.size() - at, (size_t) m.o.n_ubatch);
        if (!m.run_slice(tokens.data() + at, n, logits, err)) return false;
        m.pos += n;
        m.st.tokens += (uint64_t) n;
    }
    return true;
}

bool Mm3Metal::load_draft(const std::string& dir, std::string& err) {
    Impl& m = *p_;
    if (!m.draft.load(dir, m.w("token_embd.weight"), m.w("output.weight"), m.n_ctx, err)) return false;
    m.has_draft = true;
    return true;
}

int Mm3Metal::draft_block() const { return p_->has_draft ? p_->draft.geo().block : 0; }

bool Mm3Metal::draft_propose(int32_t anchor, int64_t pos, int n, std::vector<int32_t>& drafts,
                             std::vector<float>& confs, std::string& err) {
    if (!p_->has_draft) {
        drafts.clear();
        confs.clear();
        return true;
    }
    return p_->draft.propose(anchor, pos, n, drafts, confs, err);
}

bool Mm3Metal::draft_propose_s(int32_t anchor, int64_t pos, int n, std::vector<int32_t>& drafts,
                               std::vector<float>& confs, std::vector<float>& qprobs,
                               std::vector<float>& qlse, const std::vector<float>*& vv, float temp,
                               uint64_t rng_seed, uint64_t rng_ctr, std::string& err) {
    vv = nullptr;
    if (!p_->has_draft) {
        drafts.clear();
        confs.clear();
        qprobs.clear();
        qlse.clear();
        return true;
    }
    if (!p_->draft.propose(anchor, pos, n, drafts, confs, err, temp, rng_seed, rng_ctr)) return false;
    qprobs = p_->draft.last_qp();
    qlse = p_->draft.last_qlse();
    vv = &p_->draft.last_vv();
    return true;
}

bool Mm3Metal::forward_rows(const std::vector<int32_t>& tokens, std::vector<float>& rows, std::string& err) {
    Impl& m = *p_;
    if (tokens.empty()) {
        err = "empty forward";
        return false;
    }
    if ((int64_t) tokens.size() > m.o.n_ubatch) {
        err = "a verify window is wider than one slice";
        return false;
    }
    if (m.pos + (int64_t) tokens.size() > m.n_ctx) {
        err = "context full (" + std::to_string(m.n_ctx) + " tokens)";
        return false;
    }
    std::vector<float> logits;
    if (!m.run_slice(tokens.data(), (int) tokens.size(), logits, err, (int) tokens.size(), &rows))
        return false;
    m.pos += (int64_t) tokens.size();
    m.st.tokens += tokens.size();
    return true;
}

void Mm3Metal::rewind_to(int64_t pos) {
    if (pos < 0) pos = 0;
    if (pos > p_->n_ctx) pos = p_->n_ctx;
    p_->pos = pos;
}

int64_t Mm3Metal::position() const { return p_->pos; }
int64_t Mm3Metal::max_context() const { return p_->n_ctx; }
const Mm3Geometry& Mm3Metal::geometry() const { return p_->g; }
const Mm3Stats& Mm3Metal::stats() const { return p_->st; }

std::string Mm3Metal::describe() const {
    const Impl& m = *p_;
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "MiniMax-M3.1-Flash, %d layers (%d dense lead), %d experts top-%d; weights %.2f GB, state "
                  "%.2f GB (%lld ctx) on %s",
                  m.g.n_layer, m.g.n_dense_lead, m.g.n_expert, m.g.n_expert_used, m.st.weight_bytes / 1e9,
                  m.st.state_bytes / 1e9, (long long) m.n_ctx, m.gpu ? ggml_backend_name(m.gpu) : "CPU");
    return buf;
}

}  // namespace maya::metal
