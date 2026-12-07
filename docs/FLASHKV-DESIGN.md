# FlashKV for Maya — SSD-backed paged KV for MiniMax-M3.1-Flash (Metal)

Started 2026-12-07 at Duckets' order. Branch `mm3-flashkv`, worktree
`~/maya-worktrees/mm3-flashkv` (from project-maya-ik2 main 4a5b7898).
Upstream source studied: MiniMax-AI/MFlashKV (repo cloned at
~/workspace/mflashkv-study on the VM, paper PDF included there).

## Duckets' constraint (2026-12-07)

The KV has to actually live **on disk**. A RAM-only imitation gives up the
capacity that makes MiniMax 3.1 Flash fast at long context — and a naive
disk path that stalls decode on page faults would nerf speed by ridiculous
amounts. The whole job is: disk-backed KV **with** the speed preserved,
via the MFlashKV mechanisms (paged layout, LRU pool, lookahead prefetch).

## What MFlashKV is, and what we can / cannot take

Paper (MiniMax-M4, production): sparse-attention KV served from an
HBM–SSD hierarchy — trained 2-layer lookahead makes block selections
known early, index compressed and kept in HBM, KV page-aligned in 4 KiB
blocks on SSD, one exact-LRU HBM pool shared across layers and warmed
from prefill selections, GPU-driven batched async transport.

Released repo = **only the transport**: CUDA SM90+ / DOCA GPUNetIO /
RoCE + a Linux kernel module that takes over the NVMe controller, or
Ascend 950. No Metal, no macOS. It cannot build or run on the Mac Studio
or Batman. We take the **design**, not the code.

Not available to us: the trained lookahead head (it's part of M4; M3.1
has no such head and we are not retraining it). Substitute: temporal
locality — the previous token's per-layer selections predict the next
token's (sparse selections drift slowly), plus prefill selections for
pool warming. Hit rate is measured, not assumed (stage 1 gate).

## Where Maya's Metal mm3 engine stands today (verified in-tree)

- KV caches are ggml tensors sized [dim, n_ctx] held fully resident in
  unified memory: `src/metal/mm3_metal_load.cpp` — Q4_0 KV ≈ 35 KB/token
  (MAYA_MM3_KV_Q4), Q4_0 indexer key cache ≈ 15 KB/token
  (MAYA_MM3_IKC_Q4). 150K context proved 2026-11-28 on exactly this.
- Attention is **sparse**: the indexer selects top-k blocks per query and
  the fused kernel reads only those (mm3_metal.cpp, kv_q4() path). Decode
  touches a small, known subset of pages per token — the precondition
  that makes paged KV viable at all.
- The CUDA path already has `--kv-streaming` (ring in VRAM, **all**
  positions in pinned host RAM, mm3_model.hpp:60). The Metal path has no
  equivalent: full residency or nothing. RAM is the ceiling: at 256K the
  KV alone is ~13 GB (Q4 KV + Q4 IKC) on top of a ~93 GB model — the
  expert pool bought 150K; it cannot buy arbitrarily long or persistent
  KV.
- Expert paging already proves the pattern on this engine: GPU hot
  slots, pinned host pool, SSD cold store, promotion on reuse
  (mm3_model.hpp Stats). FlashKV applies the same tiering to KV pages.

## Design

1. **Page format.** One page = 64 consecutive positions of one layer's
   K+V in their existing Q4_0 layout (page ≈ 64 × per-token-layer bytes,
   kept a multiple of 4 KiB). Pages are the unit of residency, eviction,
   prefetch and disk I/O — never partial pages.
2. **Disk store.** One sparse file per session on the **internal NVMe**
   (Sabrent is 99% full; internal has ~220 GB free and is the faster
   device). Layout: [layer][page] at fixed offsets, so any page is one
   `pread` at a computable offset — no index file to corrupt. Write-behind:
   newly produced pages are written async; fsync only on session save /
   clean shutdown. A saved store **is** a persistent KV: reopening a
   session resumes with KV intact (MFlashKV's multi-turn agent case).
3. **RAM pool.** Fixed budget (env `MAYA_MM3_KV_SSD_GB`, default sized
   like the expert pool), exact LRU shared across **all layers** (per
   the paper — per-layer pools waste budget on layers with flat
   selection distributions). Pool pages are pinned ggml buffers; the
   fused sparse kernel reads from pool slots via a page table, the same
   indirection the expert pool already uses.
4. **Prefetch (the speed mechanism).** A worker thread issues async
   `pread`s for pages predicted needed before the layer that needs them
   runs: (a) previous token's selections for this layer, (b) prefill
   selections at session start, (c) sequential neighbours during
   prefill (prefill is dense — stream pages straight through, pool
   holds only the selected tail). Decode must never block on a fault
   that prefetch could have covered; uncovered faults stall, are
   counted, and feed the hit-rate gate.
5. **Indexer cache stays resident.** The IKC is the selection oracle —
   paging it would make prefetch impossible. It stays Q4 in RAM
   (~15 KB/token; 1M tokens ≈ 15 GB — the honest next ceiling, noted,
   not solved here).

## Gates (no gate, no merge — same standard as the rest of the fork)

- **Correctness:** temp-0 token-for-token identity vs the resident-KV
  build on the standard mm3 test set + a 150K long-doc recall prompt,
  with paging forced at a tiny pool (worst case thrash) and at the
  default pool.
- **Speed:** decode tok/s at 65K / 150K / 256K vs resident baseline on
  the same prompts. Bar: ≤10% loss at 150K, and 256K runs at all
  (impossible resident). Prefill within 15% at 150K.
- **Hit rate:** prefetch coverage logged per run; <90% coverage at the
  default pool means the predictor, not the disk, gets fixed first.

## Stages

- **0 — this doc** + code mapping. Done 2026-12-07.
- **1 — page store + LRU pool as a standalone component** — DONE
  2026-12-07 (the component half): `src/mm3/mm3_kvstore.hpp` (PageStore:
  sparse fixed-offset pages, one pread each; PagePool: exact LRU across
  layers, pin-safe eviction, write-through store_page, prefetch worker
  with in-flight dedup) + `tests/mm3_kvstore_test.cpp`, 20 checks, all
  passing on Linux and macOS/clang, wired into CMake/ctest. The test
  binary doubles as the trace-replay harness (`<trace.csv> <pool_pages>`,
  previous-step selections as the predictor): on a synthetic
  drifting-locality trace it reports 43.4% faults at a 64-page pool vs
  3.8% at 512 pages — harness proven, numbers synthetic only. Still
  owed: the real-trace replay, which needs indexer selection dumps from
  a live 150K run (stage 2) and the MiniMax pack (see blockers).
- **2 — wire into mm3_metal** behind `MAYA_MM3_KV_SSD=1`, page table in
  the fused sparse path only (graph-op fallback path stays resident).
  **CODE DONE 2026-12-07; gates not run yet (no pack — see blockers).**
  As built: a new ggml op variant `ggml_sparse_msa_paged`
  (third_party/ggml/metal-sparse-msa-paged.patch, applied after the
  sparse-msa patch; cmake fails soft with a probe, so a drifted patch
  costs the feature, not the build) resolves each selected block
  through a host-built page table — pool slot, resident-window slot,
  or absent (skipped) — with causality always from the logical block
  id. The layers' kc/vc are resident windows (`MAYA_MM3_KV_SSD_WIN`,
  default 8192 positions): graph A writes the new K/V into the window
  (its cache views wrap by the window) and runs the indexer to its
  top-k; the host spills evicted window blocks to the store, builds
  the table, and syncs faulted pages into the shared pool tensors
  (`MAYA_MM3_KV_SSD_GB`, default 8); graph B runs the paged consumer.
  `MAYA_MM3_KV_TRACE=<file>` dumps the real selection trace
  (step,layer,block CSV) for the stage-1 replay harness. v1 limits,
  deliberate: the expert pool must be off (routed experts resident),
  and a DSpark verify slice must fit one block inside the window.
  The full engine builds clean with the paged path compiled in
  (verified in the built binary); the correctness/speed gates below
  still require the pack and a live run.
- **3 — persistent sessions**: serve-level save/resume of the KV store.
  **CODE DONE 2026-12-07, untested (same pack blocker).**
  `MAYA_MM3_KV_SSD_SAVE=1` spills and rewrites `session.meta` at slice
  ends (throttled to once per block of new tokens);
  `Mm3Metal::save_kv_session()` does the same on demand; a load with
  `MAYA_MM3_KV_SSD_RESTORE=1` validates the meta against the geometry,
  marks the leading blocks on-disk, preloads the window tail from the
  store, and resumes at the saved position. `MAYA_MM3_KV_SSD_DIR`
  places the store (default `<gguf path>.kvssd/`).
- **4 — bench + gates**, write-up into the minimax-kernel repo like the
  previous mm3 work. The trace dump (stage 2) + replay harness
  (stage 1) are the bench's measuring half; the run itself waits on
  the pack.

## Blockers / state at start

- MiniMax pack was deleted 2026-11-29 (Duckets' order then). Re-download
  = peasantsmith Maya-XS, pinned rev 0ac57407, ~90 GB, to **internal**
  disk. Not started: the Mac is mid weather-training (attempt 14 + gate
  benches) and training owns the machine. Pull starts when the Mac is
  free; nothing in stages 0–1 design depends on waiting.
- Sabrent 9.7 GB free — disk store and pack both go internal.
- No LM Studio involvement; Maya serve only, and the :8086 production
  serve is never touched by this work.
