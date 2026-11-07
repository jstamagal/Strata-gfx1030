// The Engine (engine.hpp) for a dense qwen4exp model (FNX_MODEL=q4d, shapes from q4d_shapes.hpp): the 27B's engine (s27_engine.cu,
// upstream sFNX) with Flash-Next's layer design: the residual as HC streams read and written by the hyper-connection mixes (hc.cuh)
// around each half, the PLE block at PLE_LAYER, the recurrent core's sigmoid gate, the final mixer before the head. The attention
// is split by heads (s27_attn.cuh) over the positions the indexer selects (q4d_qsa.cuh: every card the same selection, each over
// its own KV heads; every position while a row sees QSA_TOP_K or fewer). The draft layer is the GGUF's blk.NL when it has one
// (--mtp nextn: mtp_enqueue, llama.cpp graph_mtp's); the prompt runs through decode windows of MAXT rows (q4d_prefill.cu).
// What follows is the 27B's header comment:
// The Engine (engine.hpp) for Qwen3.8-27B (make FNX_MODEL=27b): dense, split across the cards as Flash-Next is. Every
// layer on every card: the recurrent heads, the FFN by FF width (ffd_lo), the attention by heads (s27_attn.cuh: each
// card's K/V for its own KV heads (s27_attn.cuh counts them for the build's card count), no exchange), the
// vocabulary; the residual and the norms copied, two sums a layer (s27_ring3.cuh). The draft layer is the GGUF's
// nextn block (CardW::mtp), its head the Mtp's rows.
// Its layers, embeddings, pages and prompt path are here and in s27_prefill.cu; lanes, windows, commits, states, the
// draft layer's window, the sampler's candidates and the window graphs are engine_common.cu's (engine_parts.hpp).
#include "engine.hpp"
#include "engine_parts.hpp"
#include "env.hpp"
#include "q4d_qsa.cuh"
#include "tensor_convert.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace fnx {

namespace {
// bo[t] *= sigmoid(g . x[t]): the dense FFN's output gate (q4d_shapes.hpp Q4D_FFN_GATED; Flash-Next's shared-expert gate), on each
// card's addend before the sum (the same scale on every card, so the sum is scaled)
__global__ void k_q4d_out_gate(float* bo, const float* g, const float* x) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    float d = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) d = fmaf(g[i], x[(size_t) t * N + i], d);
    const float s = 1.f / (1.f + __expf(-s27_block_sum(d, sh)));
    for (int i = threadIdx.x; i < N; i += blockDim.x) bo[(size_t) t * N + i] *= s;
}

// x summed across the cards (every card ends with the sum), three fp16 values a word (s27_ring3.cuh). On the box GPU 0
// sits on the other socket from 1 and 2: storing straight to both peers (2 hops, not the ring's 4) measured slower at
// every window size, 28.9 against 19.4 ms at 4 rows, from the traffic it sends across the sockets; the ring with two
// values a word (kernels.cu's) took 19.4 ms against 18.5 at 4 rows, 25.9 against 23.8 at 8
void sum_cards(CardBuf& b, float* x, int T, const int* ctl, int call) {
    ring_call_check(call, "sum_cards");
    if (b.ring32) {
        ring_sum(b.ring, x, T, (const unsigned*) (ctl + 1), call, b.st);
        return;
    }
    k_ring3<<<R3_BLOCKS, 256, 0, b.st>>>(b.r3, x, T, (const unsigned*) (ctl + 1), call);
    ck(cudaGetLastError(), "ring3");
}

// out[t][r] = w[r] . y[t] for a Q8_0 matrix (the 27B's are all Q8_0: the loader checks). q8s beat three kernels written
// for these shapes (activations in registers with split columns; a lane on 64 columns; activations in shared memory,
// whole rows a warp): at 4 rows 13.8 ms of matrices a window against 14.9, 21.9 and ~15.2. The rest of the gap to the
// same bytes in a few big matrices (11.5 ms at 4 rows) is at the boundaries between the window's 257 dependent
// matrices, and stayed there as one persistent launch with a grid barrier between matrices (13.8 ms), with each block
// prefetching its next rows into L2 before the barrier (15.1), with an L2 prefetch on a second stream (14.8 to 15.7)
// and with capped persistent grids (13.2 to 16.8)
// A matrix in a K-quant type or Q5_1 (a file's own, kept: gguf.cpp leaves them unconverted) goes through mmvq instead, one job of T rows.
void mv(CardBuf& b, const DW& w, const void* y, float* out, int T) {
    if (w.s.q) q8s_gemv(w.s, w.n_out, w.n_in, y, out, w.n_out, T, b.st);
    else mmvq(w, 0, b.dense[T], nullptr, 1, y, out, w.n_out, b.st);
}

// the rows of a window: one sequence's at *ctl + t on the current lane's pages (lr empty), or a batched window's
struct Rows {
    const int* ctl;
    LaneRows lr;
    const int* const* tabs;   // a batched window's rows' rotary tables (null: rope's own, the current lane's)
};

// an attention layer's mixer half on one card: the last half's sum folded into R (pend) and the norm, the card's q heads
// and their share of the KV heads projected, the window's K/V stored, attention over every position, the card's heads through
// wo, summed across the cards into b.bo (folded into R by the next half)
void attn_half(CardBuf& b, const LayerW& L, float* R, bool pend, int slot, const Rows& rows, int q0, int kv0, int call, int T, float eps,
               const Rope& rope, int max_pools, bool qsa_dense) {
    // the hc read: R' = R + the FFN half's sum folded in with its inject (pend), mixed = the attention's input, its q8_1 rows in xq
    hc_read(R, pend ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed, b.inj_a, b.hcs, b.err, T, b.st,
            b.xq);
    // the indexer (q4d_qsa.cuh): this window's raw keys and complete blocks into the pages, then each row's selection (the
    // rows past QSA_TOP_K positions'; FNX_QSA_DENSE=1: none, every row attends every position)
    qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
    k_q4q_prep<<<dim3(T, QSA_HEADS + 1), Q4Q_DIM, 0, b.st>>>(b.qsa_y, L.idx_qn, b.pool, slot, rows.ctl, b.pt, rows.lr, rows.tabs, eps, rope, b.qsa_q);
    k_q4q_pool<<<T, Q4Q_DIM, 0, b.st>>>(b.pool, slot, rows.ctl, b.pt, rows.lr, rows.tabs, L.idx_kn, eps, rope);
    if (!qsa_dense) {
        k_q4q_score<<<dim3((max_pools + 255) / 256, T), 256, 0, b.st>>>(b.qsa_q, b.pool, slot, rows.ctl, b.pt, rows.lr, b.qsa_scores, max_pools);
        k_q4q_select<<<T, Q4Q_SEL_THREADS, 0, b.st>>>(b.qsa_scores, b.qsa_cells, b.qsa_ncells, max_pools, rows.ctl, rows.lr);
    }
    ck(cudaGetLastError(), "qsa");
    mv(b, L.wq, b.xq, b.qkv, T);
    k_s27_prep<<<dim3(S27_NQ + 2 * S27_NKV, T), HD, 0, b.st>>>(b.qkv, S27_QKV, L.q_norm, L.k_norm, b.pool, slot, rows.ctl, b.pt, rows.lr,
                                                                rows.tabs, eps, rope);
    k_s27_attn<<<dim3(S27_ASPLIT, T, S27_NQ), 128, 0, b.st>>>(b.qkv, S27_QKV, b.pool, slot, rows.ctl, b.pt, rows.lr, kv0, q0, b.apart,
                                                               qsa_dense ? nullptr : b.qsa_cells, b.qsa_ncells, Q4Q_MAXSEL);
    k_s27_merge<<<dim3(T, S27_NQ), HD, 0, b.st>>>(b.qkv, S27_QKV, b.apart, b.att);
    ck(cudaGetLastError(), "attention");
    quantize_q8_1(b.att, b.xq, S27_NQ * HD, T, b.st);
    mv(b, L.wo, b.xq, b.bo_a, T);
    sum_cards(b, b.bo_a, T, rows.ctl, call);
}

// the FFN half: the hc read with the mixer half's sum folded in, the card's FF slice (gate | up, swiglu, down), the output gate,
// summed across the cards into bo_f
void ffn_q4d(CardBuf& b, const CardW& w, const LayerW& L, float* R, const int* ctl, int call, int T, float eps) {
    const int ffs = w.fd1 - w.fd0;
    hc_read(R, b.bo_a, b.inj_a, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], eps, b.mixed, b.inj_f, b.hcs, b.err, T, b.st, b.xq);
    mv(b, L.ffn_gu, b.xq, b.gu, T);
    swiglu_stacked_q8_1(b.gu, b.hq, ffs, T, b.st);
    mv(b, L.ffn_down, b.hq, b.bo_f, T);
    if (L.ffn_out_gate) {
        k_q4d_out_gate<<<T, 256, 0, b.st>>>(b.bo_f, L.ffn_out_gate, b.mixed);
        ck(cudaGetLastError(), "ffn out gate");
    }
    sum_cards(b, b.bo_f, T, ctl, call);
}
}  // namespace

Engine::Engine(Model& m, int max_ctx, int lanes) : m_(m), max_ctx_(max_ctx) {
    rope_.base = m_.rope_base;
    long long env_orig = 0;
    if (std::getenv("FNX_YARN_ORIG_CTX")) {
        env_orig = env_int("FNX_YARN_ORIG_CTX", 0);
        if (env_orig <= 0 || env_orig > INT32_MAX)
            throw std::runtime_error("FNX_YARN_ORIG_CTX: want a trained context length from 1 to " + std::to_string(INT32_MAX) + ", got " +
                                     std::to_string(env_orig));
    }
    const RopeChoice rc = choose_rope(m_.yarn_factor, m_.yarn_orig, m_.ctx_train, std::getenv("FNX_ROPE_SCALE") ? rope_scale() : -1.0, env_orig);
    if (max_ctx > rc.limit)
        throw std::runtime_error("context " + std::to_string(max_ctx) + " is past the " + std::to_string(rc.limit) + " the rotary covers (" +
                                 (rc.S ? "trained " + std::to_string(rc.orig) + " x YaRN " + std::to_string(rc.S)
                                       : "the model's trained length; FNX_ROPE_SCALE=S (--rope-scale S) covers trained x S") +
                                 ")");
    if (rc.S) {
        rope_ = yarn_rope(m_.rope_base, rc.orig, rc.S, NROT);
        std::fprintf(stderr, "q4d: rope scaling YaRN x%.4f%s: n_ctx_orig %lld, pairs %.0f..%.0f of %d blended, mscale %.4f\n", rc.S,
                     rc.from_model ? " (the model's own)" : "", rc.orig, rope_.c_low, rope_.c_high, NROT / 2, rope_.mscale);
    }
    if (std::getenv("FNX_KV8") && env_int("FNX_KV8", 0) != 0)
        throw std::runtime_error("FNX_KV8: the dense engine keeps its K/V in f16; int8 K/V is Flash-Next's engine's");
    // Flash-Next's engine settings (experts, the arena, hyper-connections, QSA, its prompt path's knobs): the 27B has none of
    // what they set, so one given is a mistake, not a run of the default
    for (const char* k : {"FNX_EXPERT_RAM_GIB", "FNX_EXPERT_PROFILE", "FNX_ARENA", "FNX_ARENA_RESERVE_MIB", "FNX_ARENA_BASE_PAGES",
                          "FNX_ARENA_CHURN", "FNX_NO_TWIN", "FNX_RING_TAG_START", "FNX_PF_OVERLAP",
                          "FNX_PF_PASS", "FNX_PF_STAGE_ROWS", "FNX_PF_STAGE_MIB", "FNX_PF_RING_SM", "FNX_PF_ATT_PIECES", "FNX_PF_QSA_ROWS",
                          "FNX_PF_ATTN_DEC", "FNX_PF_F16ACC", "FNX_PF_MOE_Q8", "FNX_PF_DRAFT8", "FNX_ROUTE_COUNT", "FNX_ROUTE_TRACE",
                          "FNX_PREFETCH_PROBE", "FNX_PF_SEQ_START", "FNX_MTP_EXPERTS", "FNX_PF_GEMM_LOG",
                          "FNX_PF_HC_CHECK"})
        if (std::getenv(k)) throw std::runtime_error(std::string(k) + " is Flash-Next's engine's: the dense engine has nothing it sets");
    if (env_flag("FNX_QSA_DENSE"))
        std::fprintf(stderr, "q4d: FNX_QSA_DENSE=1: the indexer's selection is off, every row attends every position (not the model past %d)\n",
                     QSA_TOP_K);
    const long long pf_rows = env_int("FNX_PF_ROWS", pf_c_);
    if (pf_rows < MAXT || pf_rows > 8192 || pf_rows % MAXT)
        throw std::runtime_error("FNX_PF_ROWS: a multiple of " + std::to_string(MAXT) + " from " + std::to_string(MAXT) + " to 8192, got " +
                                 std::to_string(pf_rows));
    pf_c_ = (int) pf_rows;
    const int extra_pages = (std::max(lanes, 1) - 1) * lane_block_pages();
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m.cards[c];
        CardBuf* b = new CardBuf();
        b->dev = w.dev;
        ck(cudaSetDevice(w.dev), "cudaSetDevice");   // FNX_HOSTRING: no peer access; the sums go through page-locked host memory
        ck(cudaStreamCreateWithFlags(&b->st, cudaStreamNonBlocking), "stream");
        own_stream(b->st);
        ck(cudaEventCreate(&b->ev0), "event");
        own_event(b->ev0);
        ck(cudaEventCreate(&b->ev1), "event");
        own_event(b->ev1);
        if (w.nq != S27_NQ || w.nkv != S27_NKV || w.q0 != c * S27_NQ || w.kv0 != w.q0 / (NQH / NKVH) || w.L[3].wq.n_out != S27_QKV)
            throw std::runtime_error("q4d: card " + std::to_string(c) + "'s attention heads are not the split s27_attn.cuh runs");
        const int ffs = w.fd1 - w.fd0;
        b->R = dalloc<float>((size_t) MAXT * D);
        b->mixed = dalloc<float>((size_t) MAXT * N);
        b->bo_a = dalloc<float>((size_t) MAXT * N);
        b->bo_f = dalloc<float>((size_t) MAXT * N);
        b->bo = b->bo_a;
        b->inj_a = dalloc<float>((size_t) MAXT * HC);
        b->inj_f = dalloc<float>((size_t) MAXT * HC);
        b->hcs = dalloc<float>(hc_scratch_floats(MAXT));
        if (const int g = hc_prepare(b->hcs); g < hc_blocks())
            std::fprintf(stderr, "q4d: card %d: %d SMs: the hc read runs its %d blocks of work on %d\n", c, g, hc_blocks(), g);
        b->ple_emb = dalloc<float>((size_t) MAXT * N);
        b->ple_key = dalloc<float>((size_t) 3 * MAXT * D);
        b->ple_val = dalloc<float>((size_t) MAXT * N);
        b->ple_hsnap = dalloc<float>((size_t) MAXT * 9 * D);
        b->hfin = dalloc<float>((size_t) MAXT * N);
        b->xq = dalloc<uint8_t>((size_t) MAXT * q8_1_bytes(S27_XQ_COLS));
        b->xtq = dalloc<int8_t>((size_t) MAXT * S27_XQ_COLS);
        b->xtd = dalloc<float>((size_t) MAXT * S27_XQ_COLS / 32);
        q8_twin(b->xq, (size_t) MAXT * q8_1_bytes(S27_XQ_COLS), b->xtq, b->xtd);
        b->hq = dalloc<uint8_t>((size_t) MAXT * q8_1_bytes(ffs));
        q8_twin(b->hq, (size_t) MAXT * q8_1_bytes(ffs), dalloc<int8_t>((size_t) MAXT * ffs), dalloc<float>((size_t) MAXT * ffs / 32));
        for (const void* q : {(const void*) b->xq, (const void*) b->hq}) own([q] { q8_untwin(q); });
        b->qkvz = dalloc<float>((size_t) MAXT * (w.conv_ch() + w.nv() * HS));
        b->ab = dalloc<float>((size_t) MAXT * 2 * w.nv());
        b->gdn_scratch = dalloc<float>(gdn_scratch_floats(w.nv()));
        b->qkv = dalloc<float>((size_t) MAXT * S27_QKV);
        b->att = dalloc<float>((size_t) MAXT * S27_NQ * HD);
        b->apart = dalloc<float>((size_t) MAXT * S27_NQ * S27_ASPLIT * (HD + 2));
        for (int t = 1; t <= MAXT; ++t) {
            Job j{};
            j.w = 0;
            j.n = t;
            for (int r = 0; r < t; ++r) j.y[r] = r, j.out[r] = r;
            b->dense[t] = dalloc<Job>(1);
            ck(cudaMemcpy(b->dense[t], &j, sizeof j, cudaMemcpyHostToDevice), "dense job");
        }
        b->qsa_y = dalloc<float>((size_t) MAXT * Q4Q_ROWS);
        b->qsa_q = dalloc<float>((size_t) MAXT * QSA_HEADS * Q4Q_DIM);
        b->qsa_scores = dalloc<float>((size_t) MAXT * (max_ctx / Q4Q_POOL + 1));
        b->qsa_cells = dalloc<int>((size_t) MAXT * Q4Q_MAXSEL);
        b->qsa_ncells = dalloc<int>(MAXT);
        b->gu = dalloc<float>((size_t) MAXT * 2 * ffs);
        b->head_logits = dalloc<float>((size_t) MAXT * (w.v1 - w.v0));
        b->best_v = dalloc<float>(MAXT);
        b->best_i = dalloc<int>(MAXT);
        b->am_keys = dalloc<unsigned long long>(MAXT);
        b->err = dalloc<unsigned>(1);
        b->S.assign(NL, nullptr);
        b->chist.assign(NL, nullptr);
        b->snap.assign(NL, nullptr);
        b->hsnap.assign(NL, nullptr);
        const size_t snap_floats = (size_t) (MAXT - 1) * w.nv() * HS * HS;
        int n_rec = 0;
        for (int l = 0; l < NL; ++l) n_rec += is_attn(l) ? 0 : 1;
        b->snap_block = dalloc<float>(snap_floats * n_rec);
        b->snap_block_bytes = snap_floats * n_rec * sizeof(float);
        for (int l = 0, k = 0; l < NL; ++l)
            if (!is_attn(l)) {
                b->S[l] = dalloc<float>((size_t) w.nv() * HS * HS);
                b->chist[l] = dalloc<float>((size_t) 2 * 3 * w.conv_ch());
                b->snap[l] = b->snap_block + snap_floats * k++;
                b->hsnap[l] = dalloc<float>((size_t) MAXT * 3 * w.conv_ch());
            }
        b->ctl = dalloc<int>(2);
        b->r3.card = c;
        b->r3.in = hxalloc<unsigned long long>(r3_in_words());
        b->r3.ag = hxalloc<unsigned long long>(r3_ag_words());
        b->r3.err = b->err;
        if ((b->ring32 = ring_f32())) {
            b->ring.card = c;
            b->ring.in = hxalloc<unsigned long long>(ring_in_words(MAXT));
            b->ring.ag = hxalloc<unsigned long long>(ring_ag_words(MAXT));
            b->ring.f32 = true;
            b->ring.err = b->err;
        }
        cb_.push_back(b);
    }
    std::fprintf(stderr, "q4d: HOSTRING build: the cards exchange through page-locked host memory; peer access is never enabled\n");
    for (int c = 0; c < NCARD; ++c) {
        cb_[c]->r3.next_in = cb_[(c + 1) % NCARD]->r3.in;
        cb_[c]->r3.next_ag = cb_[(c + 1) % NCARD]->r3.ag;
        cb_[c]->ring.next_in = cb_[(c + 1) % NCARD]->ring.in;
        cb_[c]->ring.next_ag = cb_[(c + 1) % NCARD]->ring.ag;
    }
    // the prompt path's buffers now, so the pool below is sized from what is left after them
    prefill_alloc();
    // the K/V pool: as many pages as every card's free VRAM holds beside FNX_KV_RESERVE_MIB (default 1024: the window
    // graphs captured at first use, cuBLAS's workspaces, the lanes' page tables and rotary tables), at least the whole
    // context and the extra lanes' blocks. A page is the card's own KV heads' worth (s27_attn.cuh counts them per card
    // count): three cards, 8.9 MB — 34.8 KB a position, 16 attention layers and the draft layer, two heads of 256 f16
    // for K and V; four cards, one head, half that.
    const long long reserve_mib = env_int("FNX_KV_RESERVE_MIB", 1024);
    if (reserve_mib < 0) throw std::runtime_error("FNX_KV_RESERVE_MIB: want MiB >= 0, got " + std::to_string(reserve_mib));
    const size_t page_bytes = S27_PAGE * sizeof(__half);
    const int ctx_pages = max_ctx / S27_PP + 2;
    int n_pages = INT32_MAX;
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
        size_t fr = 0, tot = 0;
        ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
        const size_t reserve = (size_t) reserve_mib << 20;
        const int fit = fr > reserve ? (int) ((fr - reserve) / page_bytes) : 0;
        if (fit < ctx_pages + extra_pages)
            throw std::runtime_error("q4d: card " + std::to_string(c) + " has " + std::to_string(fr >> 20) + " MiB free: " +
                                     std::to_string(ctx_pages + extra_pages) + " K/V pages (" + std::to_string(max_ctx) + " positions and " +
                                     std::to_string(std::max(lanes, 1) - 1) + " more lanes' states) and " + std::to_string(reserve_mib) +
                                     " MiB in reserve (FNX_KV_RESERVE_MIB) do not fit");
        n_pages = std::min(n_pages, fit);
    }
    if (std::getenv("FNX_KV_PAGES")) {
        const long long want = env_int("FNX_KV_PAGES", 0);
        if (want < ctx_pages + extra_pages || want > n_pages)
            throw std::runtime_error("FNX_KV_PAGES: want " + std::to_string(ctx_pages + extra_pages) + " to " + std::to_string(n_pages));
        n_pages = (int) want;
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf* b = cb_[c];
        ck(cudaSetDevice(b->dev), "cudaSetDevice");
        b->n_pages = n_pages;
        b->pool = dalloc<__half>((size_t) n_pages * S27_PAGE);
        b->pt = dalloc<int>((size_t) n_pages);
        LaneDev L;
        L.pt = b->pt;
        L.S = b->S;
        L.chist = b->chist;
        L.ctl = dalloc<int>(2);
        L.ple_hist = dalloc<float>((size_t) 9 * D);
        b->ple_hist = L.ple_hist;
        b->lanes.push_back(L);
        size_t fr = 0, tot = 0;
        ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
        std::fprintf(stderr, "q4d: card %d: %d K/V pages (%d positions), %zu MiB free after them\n", c, n_pages, n_pages * S27_PP, fr >> 20);
    }
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "init sync"); }
    lanes_.emplace_back();
    for (int i = n_pages; i-- > 0;) free_pages_.push_back(i);   // taken from the back: low pages first
}

// the ring words' 16-bit tags (s27_ring3.cuh) wrap every 256 tags: every card idle, every buffer zeroed each time the
// tags cross a multiple of 128, so no word left in a slot is 256 tags old
void Engine::clear_rings() {
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "ring clear sync"); }
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaMemset(b->r3.in, 0, r3_in_words() * 8), "ring clear");
        ck(cudaMemset(b->r3.ag, 0, r3_ag_words() * 8), "ring clear");
        if (b->ring32) {
            ck(cudaMemset(b->ring.in, 0, ring_in_words(MAXT) * 8), "ring clear");
            ck(cudaMemset(b->ring.ag, 0, ring_ag_words(MAXT) * 8), "ring clear");
        }
    }
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "ring clear sync"); }
}

void Engine::tags_room(unsigned n) {
    if (tag_max_ + n + 1u >= TAG_END) {
        clear_rings();
        std::fprintf(stderr, "q4d: ring tags reached %u: tags start again\n", tag_max_);
        tag_max_ = 1;
        return;
    }
    if ((tag_max_ + n) / 128u != tag_max_ / 128u) clear_rings();
}

// Strata's additions to the shared engine that the 27B does not carry: DFlash2 (Flash-Next's drafter) and the draft layer over several lanes in one window
void Engine::df2_attach(df2::Bridge&) { throw std::runtime_error("q4d: DFlash2 is Flash-Next's drafter"); }
void Engine::df2_tap_window(int, int) {}
void Engine::mtp_enqueue_lanes(const std::vector<DraftReq>&, int) { throw std::runtime_error("q4d: no draft layer yet"); }

// the 27B has no expert arena: the pool's pages are its own
void Engine::arena_reclaim(double) {}
void Engine::arena_churn() {}
std::vector<int> Engine::arena_lent() const { return {}; }

void Engine::ensure_pages(int n_pos) { ensure_pages_of(cur_, n_pos); }

void Engine::ensure_pages_of(int lane, int n_pos) {
    LaneHost& L = lanes_[(size_t) lane];
    const int need = n_pos / S27_PP + 1;
    if (need > cb_[0]->n_pages) throw Refused("context full: " + std::to_string(n_pos) + " positions");
    const size_t had = L.pages.size();
    if (const int short_by = need - (int) had - (int) free_pages_.size(); short_by > 0 && on_pool_short && !in_pool_short_ && pending_.empty()) {
        const int was = cur_;
        in_pool_short_ = true;
        try {
            on_pool_short(lane, short_by);
        } catch (...) {
            in_pool_short_ = false;
            throw;
        }
        in_pool_short_ = false;
        if (cur_ != was) throw std::runtime_error("on_pool_short left lane " + std::to_string(cur_) + " current, not " + std::to_string(was));
    }
    if (need - (int) had > (int) free_pages_.size())
        throw Refused("the K/V pool is full (" + std::to_string(n_pos) + " positions on this lane, " + std::to_string(need - (int) had) +
                      " more pages wanted, " + std::to_string(free_pages_.size()) + " free)");
    while ((int) L.pages.size() < need) {
        L.pages.push_back(free_pages_.back());
        free_pages_.pop_back();
    }
    if (L.pages.size() == had) return;
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaMemcpy(b->lanes[(size_t) lane].pt + had, L.pages.data() + had, (L.pages.size() - had) * sizeof(int), cudaMemcpyHostToDevice),
           "page table");
    }
}

// the 27B routes no experts
std::vector<unsigned long long> Engine::probe_counts() const { return {}; }
std::vector<unsigned> Engine::route_counts() const { return {}; }
std::vector<unsigned> Engine::route_trace(size_t) const { return {}; }

std::vector<int> Engine::graph_key(const std::vector<int>& lanes) const {
    std::vector<int> k(lanes);
    // a lane's rotary table is either none or its own buffer (made once), so whether it has one names the pointer a
    // graph holds: in a batched window's rows, or a single lane's window as an argument
    for (int l : lanes) k.push_back(cb_[0]->lanes[(size_t) l].mrope != nullptr);
    return k;
}

// a lane's states on each card, carved from a run of pool pages: recurrent states, conv histories (two halves)
int Engine::lane_block_pages() const {
    int n = 0;
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m_.cards[c];
        size_t bytes = 256 * 64;   // alignment
        for (int l = 0; l < NL; ++l)
            if (!is_attn(l)) bytes += (size_t) w.nv() * HS * HS * 4 + (size_t) 2 * 3 * w.conv_ch() * 4 + 512;
        bytes += (size_t) 9 * D * 4 + 256;   // the PLE history
        const size_t page = S27_PAGE * sizeof(__half);
        n = std::max(n, (int) ((bytes + page - 1) / page));
    }
    return n;
}

int Engine::add_lane() {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("add_lane: a window is not committed");
    const int n = lane_block_pages();
    std::vector<int> fr(free_pages_);
    std::sort(fr.begin(), fr.end());
    int start = -1;
    for (int i = (int) fr.size() - n; i >= 0; --i)
        if (fr[(size_t) i + n - 1] - fr[(size_t) i] == n - 1) {
            start = fr[(size_t) i];
            break;
        }
    if (start < 0) throw std::runtime_error("add_lane: no run of " + std::to_string(n) + " free pages in the K/V pool");
    free_pages_.erase(std::remove_if(free_pages_.begin(), free_pages_.end(), [&](int p) { return p >= start && p < start + n; }),
                      free_pages_.end());
    LaneHost h;
    h.block0 = start;
    h.block_n = n;
    lanes_.push_back(h);
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        char* at = (char*) (b.pool + (size_t) start * S27_PAGE);
        ck(cudaMemset(at, 0, (size_t) n * S27_PAGE * sizeof(__half)), "lane block");
        auto take = [&](size_t bytes) {
            char* p = at;
            at += (bytes + 255) & ~(size_t) 255;
            return p;
        };
        LaneDev L;
        L.pt = dalloc<int>((size_t) b.n_pages);
        L.S.assign(NL, nullptr);
        L.chist.assign(NL, nullptr);
        for (int l = 0; l < NL; ++l)
            if (!is_attn(l)) {
                L.S[l] = (float*) take((size_t) w.nv() * HS * HS * 4);
                L.chist[l] = (float*) take((size_t) 2 * 3 * w.conv_ch() * 4);
            }
        L.ple_hist = (float*) take((size_t) 9 * D * 4);
        L.ctl = dalloc<int>(2);
        b.lanes.push_back(L);
    }
    return (int) lanes_.size() - 1;
}

// the token rows and their PLE rows (Flash-Next's gather: n-grams of the token and the PLE_ORDERS - 1 before it, PLE_HPN heads an order)
void Engine::embed_rows(int p0, int T, const std::function<int(int)>& tok_at_cell, float* emb, float* ple) const {
    std::memset(ple, 0, (size_t) T * N * sizeof(float));
    static const int8_t kv4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const Tensor& pt = *m_.ple_table;
    const size_t prb = pt.row_bytes();
    const auto tok_at = [&](int q) -> int64_t {
        const int t = tok_at_cell(q);
        return t >= IMAGE_TOK ? m_.ple_image : t;
    };
    auto h2f_ = [](uint16_t h) {
        const uint32_t sg = (h >> 15) & 1, e = (h >> 10) & 31, mm = h & 1023;
        float f;
        if (e == 0) f = std::ldexp((float) mm, -24);
        else if (e == 31) f = mm ? NAN : INFINITY;
        else f = std::ldexp((float) (mm + 1024), (int) e - 25);
        return sg ? -f : f;
    };
    for (int t = 0; t < T; ++t) {
        const int p = p0 + t;
        embed_token(tok_at_cell(p), p, emb + (size_t) t * N);
        int64_t ctx[PLE_ORDERS];
        ctx[0] = tok_at(p);
        bool cut = false;
        for (int s = 1; s < PLE_ORDERS; ++s) {
            const int q = p - s;
            const int64_t tk = q >= 0 ? tok_at(q) : -1;
            cut = cut || tk < 0 || tk == m_.ple_eos;
            ctx[s] = cut ? m_.ple_eos : tk;
        }
        for (int n = 2; n <= PLE_ORDERS; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * m_.ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * m_.ple_mult[j];
            for (int gi = 0; gi < PLE_HPN; ++gi) {
                const int h = (n - 2) * PLE_HPN + gi;
                const uint64_t r = mixed % m_.ple_vocab[h] + m_.ple_off[h];
                const uint8_t* src = pt.data + r * prb;
                if (pt.type != T_Q8_0 && pt.type != T_IQ4_NL) {   // any other type: the converter's reader (model.cpp checked it)
                    conv::dequantize(pt.type, src, (size_t) PLE_DIM, &ple[(size_t) t * N + h * PLE_DIM]);
                    continue;
                }
                for (int bb = 0; bb < PLE_DIM / 32; ++bb) {
                    float* dst = &ple[(size_t) t * N + h * PLE_DIM + bb * 32];
                    uint16_t dh;
                    if (pt.type == T_Q8_0) {
                        std::memcpy(&dh, src + bb * 34, 2);
                        const float d = h2f_(dh);
                        for (int j = 0; j < 32; ++j) dst[j] = d * (float) (int8_t) src[bb * 34 + 2 + j];
                        continue;
                    }
                    std::memcpy(&dh, src + bb * 18, 2);   // IQ4_NL
                    const float d = h2f_(dh);
                    const uint8_t* qs = src + bb * 18 + 2;
                    for (int j = 0; j < 16; ++j) {
                        dst[j] = d * kv4[qs[j] & 15];
                        dst[j + 16] = d * kv4[qs[j] >> 4];
                    }
                }
            }
        }
    }
}

// the token rows into each of the HC streams, and the PLE rows; a batched window never carries a picture's cells
void Engine::embed_into(int r, int k, int p0, const std::function<int(int)>& tok_at, const char* batched) {
    if (batched)
        for (int j = 0; j < k; ++j)
            if (tok_at(p0 + j) >= IMAGE_TOK) throw std::runtime_error(std::string(batched) + ": an image cell in a batched window");
    if (!h_.ple) h_.ple = halloc<float>((size_t) MAXT * N);
    std::vector<float> emb((size_t) k * N);
    embed_rows(p0, k, tok_at, emb.data(), h_.ple + (size_t) r * N);
    for (int j = 0; j < k; ++j)
        for (int c = 0; c < HC; ++c) std::memcpy(h_.R0 + (size_t) (r + j) * D + c * N, emb.data() + (size_t) j * N, N * sizeof(float));
}

void Engine::rows_upload(CardBuf& b, int T) {
    ck(cudaMemcpyAsync(b.R, h_.R0, (size_t) T * D * 4, cudaMemcpyHostToDevice, b.st), "R0");
    ck(cudaMemcpyAsync(b.ple_emb, h_.ple, (size_t) T * N * 4, cudaMemcpyHostToDevice, b.st), "ple");
}

// a sequence's device state on one card, in a fixed order: (pointer, bytes) pieces
std::vector<std::pair<char*, size_t>> state_pieces(CardBuf& b, const CardW& w, bool, int pos, bool kv, unsigned hist_half,
                                                   const std::vector<int>& pages) {
    std::vector<std::pair<char*, size_t>> v;
    for (int l = 0; l < NL; ++l)
        if (!is_attn(l)) {
            v.emplace_back((char*) b.S[l], (size_t) w.nv() * HS * HS * sizeof(float));
            v.emplace_back((char*) (b.chist[l] + (size_t) hist_half * 3 * w.conv_ch()), (size_t) 3 * w.conv_ch() * sizeof(float));
        }
    v.emplace_back((char*) b.ple_hist, (size_t) 9 * D * sizeof(float));
    if (kv)   // the pages holding positions 0 .. pos (every layer's K/V, the draft layer's too)
        for (int i = 0; i <= pos / S27_PP && i < (int) pages.size(); ++i)
            v.emplace_back((char*) (b.pool + (size_t) pages[(size_t) i] * S27_PAGE), S27_PAGE * sizeof(__half));
    return v;
}

// the layers of a window of T rows (one sequence's, or a batched window's from lanes: b.lane_rows[T], with the
// recurrent core in gdn), then the head: the output norm with the last sum folded in (kept in hfin for the draft
// layer), this card's vocabulary, its argmax
void Engine::enqueue_layers(int T, bool lanes, const GdnFn& gdn, bool dumps) {
    const float eps = m_.eps;
    static const bool qsa_dense = env_flag("FNX_QSA_DENSE");
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    auto dd = [&](const std::string& name, int layer, const float* p, int n) {
        if (dumps) dump_dev(name, layer, p, T, n);
    };
    // a card's rows: its window's at *b.ctl + t on its current lane's pages and rotary table, or a batched window's from
    // b.lane_rows, each with its own lane's
    auto rows_of = [&](CardBuf& b) {
        const int* const* lr = b.lane_rows[(size_t) T];
        return lanes ? Rows{b.ctl, LaneRows{lr, lr + MAXT}, lr + 2 * MAXT} : Rows{b.ctl, LaneRows{}, nullptr};
    };
    for (int l = 0; l < NL; ++l) {
        each([&](int, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            bool pend = l > 0;
            if (l == PLE_LAYER) {   // the PLE block: the pending FFN sum written into R first, then R += the gated PLE rows
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                pend = false;
                quantize_q8_1(b.ple_emb, b.xq, N, T, b.st);
                mv(b, w.ple_key, b.xq, b.ple_key, T);
                mv(b, w.ple_value, b.xq, b.ple_val, T);
                ple_post(b.R, b.ple_key, b.ple_val, w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv, w.ple_conv, b.ple_hist, b.ple_hsnap, T, eps,
                         b.st, b.ple_key + (size_t) MAXT * D);
            }
            if (!is_attn(l)) {
                const int nv = w.nv();
                hc_read(b.R, pend ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed, b.inj_a, b.hcs,
                        b.err, T, b.st, b.xq);
                // ab beside qkvz in one launch where kernels.cu compiled it (the 27B's shapes: any Q8_0 qkvz of 4096 rows or more;
                // Flash-Next's: 4096..8191), else one after the other
#if FNX_Q4D_SHAPES == FNX_Q4D_QWEN4_27B
                const bool fused = L.qkvz.s.q && 2 * nv <= 160 && L.qkvz.n_out >= 4096;
#else
                const bool fused = L.qkvz.s.q && 2 * nv <= 160 && L.qkvz.n_out >= 4096 && L.qkvz.n_out < 8192;
#endif
                if (fused) q8s_gemv_f32(L.qkvz.s, L.qkvz.n_out, L.qkvz.n_in, b.xq, b.qkvz, L.ab, b.mixed, b.ab, 2 * nv, T, b.st);
                else mv(b, L.qkvz, b.xq, b.qkvz, T), gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st);
                gdn(b, w, L, l);
                mv(b, L.ssm_out, b.xq, b.bo_a, T);
                sum_cards(b, b.bo_a, T, b.ctl, call);
            } else {
                attn_half(b, L, b.R, pend, s27_slot(l), rows_of(b), w.q0, w.kv0, call, T, eps, rope_of(lanes ? nullptr : b.mrope),
                          max_ctx_ / Q4Q_POOL + 1, qsa_dense);
            }
        });
        ++call;
        dd("hc_mixed", l, cb_[0]->mixed, N);
        dd("mixer_out", l, cb_[0]->bo_a, N);
        each([&](int, CardBuf& b, const CardW& w) { ffn_q4d(b, w, w.L[l], b.R, b.ctl, call, T, eps); });
        ++call;
        dd("ffn_mixed", l, cb_[0]->mixed, N);
        dd("ffn_out", l, cb_[0]->bo_f, N);
        dd("R_pending", l, cb_[0]->R, D);
    }
    each([&](int, CardBuf& b, const CardW& w) {
        // the final mixer (no inject) with the last FFN sum folded in, then this card's vocabulary
        hc_read(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.err, T, b.st, b.xq);
        ck(cudaMemcpyAsync(b.hfin, b.mixed, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, b.st), "hfin");
        mv(b, w.out, b.xq, b.head_logits, T);
        argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.err, b.st);
    });
    dd("result_norm", -1, cb_[0]->hfin, N);
}

// every card's work for one window of T rows of the current lane, in stream order (captured into a graph unless dumping)
void Engine::enqueue(int T, bool dumps) {
    enqueue_layers(
        T, false,
        [&](CardBuf& b, const CardW& w, const LayerW& L, int l) {
            gdn_core(b.qkvz, b.ab, b.chist[l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.S[l], b.xq, b.ctl, b.gdn_scratch, b.snap[l],
                     b.hsnap[l], w.nk, w.nv(), w.vmap, T, m_.eps, b.st);
        },
        dumps);
}

}  // namespace fnx

namespace fnx {

// enqueue()'s layers for a window of one row per lane (row r: lanes[r]): each row's recurrent core on its lane's state,
// its attention at its lane's position on its lane's pages (b.lane_rows[T])
void Engine::enqueue_batch(const std::vector<int>& lanes) {
    const int T = (int) lanes.size();
    enqueue_layers(
        T, true,
        [&](CardBuf& b, const CardW& w, const LayerW& L, int l) {
            float** rec = b.lane_gdn[(size_t) T];
            const GdnLanes gl{rec + (size_t) l * MAXT, rec + (size_t) (NL + l) * MAXT, b.lane_rows[(size_t) T]};
            gdn_core_lanes(b.qkvz, b.ab, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.gdn_scratch, w.nk, w.nv(), w.vmap, gl, T, m_.eps, b.st);
        },
        false);
}

// enqueue_batch()'s layers for a window of several rows a lane (verify_rows): each lane's recurrent rows chained through
// its state as a window of its own (snapshots kept for commit_rows), every row's attention at its own position
// (b.row_pos) on its lane's pages
void Engine::enqueue_rows(const std::vector<int>& lanes, const std::vector<int>& counts) {
    const RowSegs sg = row_segs(counts);
    const int T = sg.T;
    (void) lanes;
    enqueue_layers(
        T, true,
        [&](CardBuf& b, const CardW& w, const LayerW& L, int l) {
            float** rec = b.lane_gdn[(size_t) T];
            for (const RowGroup& g : sg.groups) {
                const GdnLanes gl{rec + (size_t) l * MAXT + g.s0, rec + (size_t) (NL + l) * MAXT + g.s0, b.seg_ctl[(size_t) T] + g.s0,
                                  b.seg_row0[(size_t) T] + g.s0, b.snap[l], b.hsnap[l]};
                gdn_core_segs(b.qkvz, b.ab, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.gdn_scratch, w.nk, w.nv(), w.vmap, gl, g.n,
                              g.count, m_.eps, b.st);
            }
        },
        false);
}

void Engine::mtp_attach(const Mtp& mtp) {
    if (mtp.cards.size() != (size_t) NCARD) throw std::runtime_error("mtp_attach: the draft layer is not on every card");
    if (!m_.cards[0].has_mtp) throw std::runtime_error("q4d: this GGUF has no draft layer (start with --mtp none)");
    mtp_ = &mtp;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const MtpCard& mc = mtp.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        b.mtp_emb = dalloc<float>((size_t) MAXT * N);
        b.mtp_src = dalloc<float>((size_t) MAXT * D);
        b.mtp_cat = dalloc<float>((size_t) HC * MAXT * 2 * N);
        const size_t xb = (size_t) HC * MAXT * q8_1_bytes(2 * N);
        b.mtp_xq = dalloc<uint8_t>(xb);
        q8_twin(b.mtp_xq, xb, dalloc<int8_t>((size_t) HC * MAXT * 2 * N), dalloc<float>((size_t) HC * MAXT * 2 * N / 32));
        own([q = (const void*) b.mtp_xq] { q8_untwin(q); });
        b.mtp_R = dalloc<float>((size_t) MAXT * D);
        b.mtp_out = dalloc<float>((size_t) MAXT * N);
        b.mtp_logits = dalloc<float>((size_t) std::max(1, mc.dv1 - mc.dv0));
        b.mtp_bv = dalloc<float>(1);
        b.mtp_bi = dalloc<int>(1);
        b.mtp_ctl = dalloc<int>(2);
        b.mtp_pen = dalloc<int>(1 + 2 * PEN_CAP);
        b.mtp_pen_par = dalloc<float>(3);
        b.mtp_tk_v = dalloc<float>(TOPK_N);
        b.mtp_tk_i = dalloc<int>(TOPK_N);
        b.mtp_tk_err = dalloc<unsigned>(1);
        b.mtp_zero = dalloc<int>(1);
    }
    if (!h_.mtp_emb) {
        h_.mtp_emb = halloc<float>((size_t) MAXT * N);
        h_.mtp_ctl = halloc<int>(2);
        h_.mtp_pen = halloc<int>((size_t) NCARD * (1 + 2 * PEN_CAP));
        h_.mtp_pen_par = halloc<float>(3);
        h_.mtp_tk_v = halloc<float>((size_t) NCARD * TOPK_N);
        h_.mtp_tk_i = halloc<int>((size_t) NCARD * TOPK_N);
        h_.mtp_tk_err = halloc<unsigned>(NCARD);
    }
    draft_index_.assign((size_t) m_.vocab, -1);
    for (size_t i = 0; i < mtp.vocab.size(); ++i) draft_index_[(size_t) mtp.vocab[i]] = (int) i;
    if (!h_.bv) {
        h_.bv = halloc<float>(NCARD * MAXT);
        h_.bi = halloc<int>(NCARD * MAXT);
        h_.err = halloc<unsigned>(NCARD);
    }
}

namespace {
// the draft layer's input rows (llama.cpp graph_mtp): block (t, s): [enorm(e_t) | hnorm(h_t stream s)] into cat row s T + t (each
// stream's rows together: one matvec a stream). hnorm per stream with its own gamma, or with all = 1 one RMS over the row's D
// values (sFNX's Flash-Next draft layer) with the same gammas
__global__ void __launch_bounds__(1024) k_q4d_mtp_cat(const float* __restrict__ e, const float* __restrict__ h, const float* __restrict__ en_w,
                                                      const float* __restrict__ hn_w, float* __restrict__ cat, float eps, int all, int T) {
    __shared__ float sh[32];
    const int t = blockIdx.x, s = blockIdx.y;
    const float* et = e + (size_t) t * N;
    const float* ht = h + (size_t) t * D;
    float se = 0.f, shh = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) se += et[i] * et[i];
    const int h0 = all ? 0 : s * N, h1 = all ? D : (s + 1) * N;
    for (int i = h0 + threadIdx.x; i < h1; i += blockDim.x) shh += ht[i] * ht[i];
    const float re = rsqrtf(s27_block_sum(se, sh) / (float) N + eps);
    const float rh = rsqrtf(s27_block_sum(shh, sh) / (float) (h1 - h0) + eps);
    float* out = cat + ((size_t) s * T + t) * 2 * N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        out[i] = et[i] * re * en_w[i];
        out[N + i] = ht[s * N + i] * rh * hn_w[s * N + i];
    }
}
}  // namespace

// one draft-layer window of T rows of (token embedding mtp_emb, source mtp_src: the HC-wide residual) at cells mtp_ctl[0]..
// (llama.cpp graph_mtp): R_s = eh_proj [enorm(e) | hnorm(h_s)] for each stream, the layer as a trunk attention layer (the draft
// layer's slot of the pages) and the FFN, its own final mixer (mtp_R stays the residual: a chained pass reads it), then the last
// row through this card's rows of the draft head, its penalties, its argmax. FNX_MTP_HNORM_ALL=1: one RMS over the D values
void Engine::mtp_enqueue(int T) {
    const float eps = m_.eps;
    static const bool hn_all = env_flag("FNX_MTP_HNORM_ALL");
    static const bool qsa_dense = env_flag("FNX_QSA_DENSE");
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        k_q4d_mtp_cat<<<dim3(T, HC), 1024, 0, b.st>>>(b.mtp_emb, b.mtp_src, w.mtp_enorm, w.mtp_hnorm, b.mtp_cat, eps, hn_all ? 1 : 0, T);
        ck(cudaGetLastError(), "draft cat");
        quantize_q8_1(b.mtp_cat, b.mtp_xq, 2 * N, HC * T, b.st);
        for (int s = 0; s < HC; ++s) {   // stream s's T rows into R's stream s
            const void* y = (const uint8_t*) b.mtp_xq + (size_t) s * T * q8_1_bytes(2 * N);
            if (w.mtp_eh.s.q) q8s_gemv(w.mtp_eh.s, N, 2 * N, y, b.mtp_R + (size_t) s * N, D, T, b.st);
            else mmvq(w.mtp_eh, 0, b.dense[T], nullptr, 1, y, b.mtp_R + (size_t) s * N, D, b.st);
        }
        attn_half(b, w.mtp, b.mtp_R, false, S27_SLOTS - 1, Rows{b.mtp_ctl, LaneRows{}, nullptr}, w.q0, w.kv0, 0, T, eps, rope_of(b.mrope),
                  max_ctx_ / Q4Q_POOL + 1, qsa_dense);
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        ffn_q4d(b, w, w.mtp, b.mtp_R, b.mtp_ctl, 1, T, eps);
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        const MtpCard& mc = mtp_->cards[c];
        const int nv = mc.dv1 - mc.dv0;
        ck(cudaSetDevice(b.dev), "set");
        // the draft layer's own final mixer, the FFN sum folded into mtp_R (the next pass's source); its q8_1 rows in xq
        hc_read(b.mtp_R, b.bo_f, b.inj_f, w.mtp_head_norm, w.mtp_head_down, w.mtp_head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.err, T,
                b.st, b.xq);
        mv(b, mc.head, (const uint8_t*) b.xq + (size_t) (T - 1) * q8_1_bytes(N), b.mtp_logits, 1);
        penalize_row(b.mtp_logits, nv, b.mtp_pen, b.mtp_pen_par, b.st);
        argmax(b.mtp_logits, nv, 1, mc.dv0, b.mtp_bv, b.mtp_bi, b.am_keys, b.err, b.st);
    }
}

}  // namespace fnx
