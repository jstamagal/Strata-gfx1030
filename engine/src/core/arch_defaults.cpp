// src/core/arch_defaults.cpp - see include/strata/core/arch_defaults.hpp.
#include "strata/core/arch_defaults.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/amd_community.hpp"
#include "strata/core/gfx11_extra.hpp"
#include "strata/core/gfx12_extra.hpp"

#include "strata/kernels/gfx_arch.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

namespace {
bool arch_is_gfx103x(const char* gcn) {
    return strata::kernels::gfx_arch_is(gcn, "gfx1030") || strata::kernels::gfx_arch_is(gcn, "gfx1031") ||
           strata::kernels::gfx_arch_is(gcn, "gfx1032");
}
}  // namespace

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch) {
    return arch_default_env(gcn_arch, strata::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch, bool defaults026) {
#if defined(_WIN32)
    return arch_default_env(gcn_arch, defaults026, true);
#else
    return arch_default_env(gcn_arch, defaults026, false);
#endif
}

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch, bool defaults026, bool windows) {
    std::vector<std::pair<std::string, std::string>> t;
    if (strata::kernels::gfx_arch_is_gfx12(gcn_arch)) {
        // gfx1200 / gfx1201 (RDNA4): the PROMPT half of the gfx1151 table (reported exact on an R9700 in #1478, re-checked
        // bitwise in notes-142-amd.md) plus four decode switches measured one at a time on an R9700 in 0.2.7 (p620, IQ3_S,
        // engine 0.1.51, 8K prompt, rotated pairs): ATTN_LANECELL + ATTN_MERGE_V2 +1.9%, TSUM +1.9%, EXPDEC +0.6%, GDN_SPLIT
        // 0.0%; the four together +3.5% (3/3 pairs) with the answer md5 identical to the default.  The rest of the gfx1151
        // decode half stays out (PF_GEMM/PF_FUSED are bit-changing; Q8_PACKED, SH_STREAM and QFUSE were measured on other
        // cards only, and the whole half measured slower here when it was tried as one block).
        // STRATA_HCD_EXACT is left out: it needs the gfx1151 hipBLASLt tuning table, finds none on gfx12, says so on every start
        // and does nothing (measured: with and without it identical, 0.0 to +0.1%).
        // STRATA_GDN_CONVL2 is AMD-only on purpose: it is not bitwise on CUDA 13.3 sm_120 (#1522), and this table is never
        // consulted by a CUDA build.
        const char* off12 = std::getenv("STRATA_GFX12_DEFAULTS");
        if (off12 != nullptr && off12[0] == '0') return t;
        t = {
            {"STRATA_GDN_HEAD", "1"},
            {"STRATA_GDN_PP", "2"},
            {"STRATA_GDN_CONVL2", "1"},
            {"STRATA_GDN_NOY", "1"},
            {"STRATA_CVEC_FUSE", "1"},
        };
        if (defaults026) return t;   // STRATA_DEFAULTS=026: v0.2.6's table, the prompt half only
        // decode (bit-identical on the R9700 measurement above)
        t.push_back({"STRATA_ATTN_LANECELL", "1"});
        t.push_back({"STRATA_ATTN_MERGE_V2", "1"});
        t.push_back({"STRATA_TSUM", "1"});
        t.push_back({"STRATA_EXPDEC", "1"});
        // AMD-Q (p620, R9700, IQ3_S, serve, interleaved pairs): the constant-trip loads of Blackwell's BW-DENSE (bit 0 the router-shaped bf16 read,
        // bit 1 the GDN a/b projection) and two load-ordering variants of the Q8 hyper-connection read (2 rows a warp loaded together in the
        // up read, the down read's staging loads of all tokens together); each is the same arithmetic in the same order (kernel hashes equal).
        t.push_back({"STRATA_SMALL_UNR", "3"});
        t.push_back({"STRATA_GR_Q32_G", "2"});
        t.push_back({"STRATA_GR_Q8_PFS", "1"});
        return t;
    }
    if (arch_is_gfx103x(gcn_arch)) {
        // gfx1030 / gfx1031 / gfx1032 (RDNA2), measured on 2x Radeon PRO V620 (docs/AMD_HIP.md, docs/RDNA2.md).
        // STRATA_GFX103X_DEFAULTS=0 turns the whole table off; STRATA_GFX103X_EXPERIMENTAL=0 only its second half.
        const char* off103 = std::getenv("STRATA_GFX103X_DEFAULTS");
        if (off103 != nullptr && off103[0] == '0') return t;
        // PROVEN: bitwise equal to the default kernels (parity tests) or the same residuals / the same answers end to end.
        t = {
            // prompt
            {"STRATA_GDN_HEAD", "1"},              // the barrier-free GDN recurrence: bitwise; recurrence 1.76x
            {"STRATA_GDN_PP", "2"},
            {"STRATA_GDN_NOY", "1"},
            {"STRATA_PF_Q4_WIDE", "1"},            // Q4_0 / Q4_1 prompt experts on tiles without LDS reads: bitwise; Q4_0 prompts +15-18%
            {"STRATA_DQ8", "1"},                   // dense dequant with 16-byte stores: bitwise; with HC_GATED16 prompts +6%
            {"STRATA_HC_GATED16", "1"},            // the hyper-connection mix reads the up projection's halves: bitwise
            {"STRATA_PF_STREAM_ROUTED", "1"},      // only the routed streamed experts are copied: same residuals; Q4_0 prompts +40%
            {"STRATA_PF_DIRECT", "1"},             // experts read where they lie (llama.cpp patch 0003): same residuals
            {"STRATA_PF_NL", "1"},                 // IQ4_NL down products on the no-LDS tile: MMQ's bits
            {"STRATA_PF_Q51", "1"},                // Q5_1 down products on the same tile: MMQ's bits
            {"STRATA_MMQ_RESIDENT_SORT_NE", "1"},  // same bits
            // as before the 0.2.0 merge: upstream turned these two the other way by default
            {"STRATA_MMQ_KQ", "1"},                // K-quant experts / dense Q6_K through MMQ (upstream: opt-in since 0.2.0)
            {"STRATA_QUANT_GATHER", "1"},          // the MMQ input's q8_1 rows by gather (upstream: scatter by default, same bytes)
            // decode
            {"STRATA_SH_STREAM", "1"},             // the shared expert on its own stream
            {"STRATA_QFUSE", "1"},                 // activation q8_1 images written by their producers
            {"STRATA_HC_WIDE", "3"},               // hyper-connection reads one block per row: bitwise; with the next two decode +7%
            {"STRATA_GR_NORM_FAST", "1"},          // same answers
            {"STRATA_TSUM", "1"},                  // several warp sums as one transposed butterfly: same answers
            {"STRATA_EXP_MODE", "8"},              // routed experts on the LDS layouts: bitwise; decode +3-4%
            {"STRATA_HEAD_WIDE", "1"},             // head + greedy pick + non-finite check in one launch: bitwise
            {"STRATA_ROUTE_PLAN", "1"},            // router top-10 and the all-resident plan in one launch: bitwise
            {"STRATA_HEAD_SAMPLE", "1"},           // sampled draws as nodes of the window graph: bitwise
            {"STRATA_PL_LOOKUP_STREAK", "12"},     // a copied stretch stays on lookup windows: same answers; copy-heavy text +70%
        };
        // OWNER-TUNED: the GPU-kernel switches the owner's 18 Qwen3.8 configs on 2x V620 share (engine 0.1.66, build b8c216dfc) that the two
        // halves above do not set, generated from those configs (not typed); CPU / SSD / RAM / two-GPU switches are not here (per PC).  STRATA_GFX103X_OWNER=0 turns only these off.
        const char* own103 = std::getenv("STRATA_GFX103X_OWNER");
        if (!(own103 != nullptr && own103[0] == '0')) {
          const std::pair<const char*, const char*> own[] = {
            {"STRATA_DENSE_MMQ", "0"},
            {"STRATA_GDN_CHUNKED", "0"},
            {"STRATA_SELECT_SIMT", "1"},
            {"STRATA_GDN_CONVL2", "1"},
            {"STRATA_HIP_MTP_PRIORITY", "1"},
            {"STRATA_PL_EARLY_CHAIN", "1"},
            {"STRATA_ATTN_MERGE_V2", "1"},
            {"STRATA_HC_DOWNINJ", "1"},
            {"STRATA_NODE_FUSE", "1"},
            {"STRATA_HC_WIDE8", "1"},
            {"STRATA_HC_UP_TSUM", "1"},
            {"STRATA_MTP_FUSE", "1"},
            {"STRATA_EXP_IQ2S", "1"},
            {"STRATA_PL_LOOKUP_RESYNC", "1"},
            {"STRATA_PF_SIDE_STREAM", "1"},
            {"STRATA_PF_NOWIDEN", "1"},
            {"STRATA_PF_IQ_TJ", "20"},
            {"STRATA_PF_Q2", "1"},
            {"STRATA_PF_NL_TJ", "20"},
            {"STRATA_PF_NL_PERM", "1"},
            {"STRATA_HC_DOWNSK", "8"},
            {"STRATA_HC_UPMIX16", "1"},
            {"STRATA_IDX_PAIR", "1"},
            {"STRATA_QSA_GATE_Q8", "1"},
            {"STRATA_PF_IQ2S", "1"},
            {"STRATA_PF_IQ3", "1"},
          };
          for (const auto& kv : own) t.emplace_back(kv.first, kv.second);
        }
        const char* exp103 = std::getenv("STRATA_GFX103X_EXPERIMENTAL");
        if (exp103 != nullptr && exp103[0] == '0') return t;
        // EXPERIMENTAL: on, and measured faster on that box, but either rounding-level (not bitwise) or checked on fewer
        // models and contexts.  More testing is wanted on each (docs/RDNA2.md says what).
        const std::pair<const char*, const char*> exp[] = {
            {"STRATA_HIP_PROMPT_F16", "1"},        // the prompt's 16-bit GEMMs FP16 in and out: not bit-identical; prompts +73-112%
            {"STRATA_PA_DOT4", "1"},               // int8-KV prompt attention on v_dot4_i32_i8: FP32-level error, not bitwise; prompts +4%
            {"STRATA_EXPERT_DOWN_L", "1"},         // the 4-row down kernel behind any gate/up format: bitwise in the lab, one end-to-end run
            {"STRATA_KV_PREFETCH", "1"},           // the next streamed layer's K/V staged ahead: prompts +5% at depth
            {"STRATA_SPLIT_MTP_BATCH", "1"},       // the draft layer's pass after a prompt chunk batched (layer split)
            {"STRATA_TOPK_STREAM", "1"},           // the wide top-k kernel on HIP: same ids in the parity test
            {"STRATA_TOPK_AUTO", "1"},             // decode top-k picks its kernel by the real depth: same ids in the parity test
            {"STRATA_KV_PF_RESIDENT", "1"},        // the prompt path reads streamed K/V from the VRAM slots: bit-exact on six requests
            {"STRATA_MMVQ_ROW", "1"},              // decode dense projections one wavefront per row: same text, one A/B run
            {"STRATA_MMVQ_SET", "1"},              // a layer's projections of one input in one launch
            {"STRATA_NORM_ROPE", "2"},             // RMSNorm + RoPE in one launch
        };
        for (const auto& kv : exp) t.emplace_back(kv.first, kv.second);
        return t;
    }
    if (!strata::kernels::gfx_arch_is_gfx1151(gcn_arch)) return t;
    const char* off = std::getenv("STRATA_GFX1151_DEFAULTS");
    if (off != nullptr && off[0] == '0') return t;
    // Exact (bitwise) on Aurora, each with its measured gain in aurora_s23.md:
    t = {
        // prompt
        {"STRATA_GDN_HEAD", "1"},        // the GDN recurrence, four lanes a column + the grid-stride norm (S23)
        {"STRATA_GDN_PP", "2"},          //   two columns per lane: 64K prompt +2.9% (stream A, round 2)
        {"STRATA_GDN_CONVL2", "1"},      // conv + q/k L2 norm in one kernel: 64K -0.3 s (stream A)
        {"STRATA_GDN_NOY", "1"},         // no dead FP32 store of the norm (stream A)
        {"STRATA_CVEC_FUSE", "1"},       // a steered layer's write, control vector and next norm in one pass (S23)
        {"STRATA_HCD_EXACT", "1"},       // the HC down GEMM in hipBLASLt solution 1176's k order: 64K +1.8% (stream S)
        {"STRATA_PF_PAD", "1"},          // padded GEMM row strides (acts with STRATA_PF_GEMM; inert without it) (S23)
        {"STRATA_TOPK_REG_MIN_BLOCKS", "4096"},   // the register top-k from 16K cells, not 28K: same ids; per 2,048 queries the ref takes 1.0 / 2.4 / 3.9 ms at 16K / 20K / 24K cells, the scan 0.87 / 0.93 / 1.00
        // decode
        {"STRATA_Q8_PACKED", "1"},       // the packed Q8_0 decode layout: +2.3% (S26)
        {"STRATA_Q6_PACKED", "1"},       // the packed Q6_K heads (S26)
        {"STRATA_MMVF_ROWS", "1"},       // bf16 multi-row GEMV, 4 rows per block (S25)
        {"STRATA_ATTN_LANECELL", "1"},   // decode attention scores, one cell per thread (S25)
        {"STRATA_EXPERT_V2", "1"},       // the grouped decode experts, IQ3_S gate/up + IQ4_NL down (S26)
        {"STRATA_TSUM", "1"},            // several warp sums as one transposed butterfly (S26)
        {"STRATA_LFUSE", "1"},           // fewer launches around the shared expert and the KV append (S26)
        {"STRATA_GDN_SPLIT", "1"},       // the GDN step over 4 blocks per head (S25/S26)
        {"STRATA_QFUSE", "1"},           // activation q8_1 images written by their producers (S26)
        {"STRATA_PLE_BATCH", "1"},       // the verify window's PLE key / value projections at once (S25)
        {"STRATA_SH_STREAM", "1"},       // the shared expert on its own stream: decode +1.8% / +6.7% (UD-Q4_K_XL) (140-m)
    };
    // 0.2.7: Windows gfx1151 leaves the shared-expert fork off (the HIP default).  Interleaved A/B on a Strix Halo Windows PC (Qwen
    // IQ3_S, engine 0.1.51, 9 chat answers each, 4K prompt): decode 43.9 / 43.6 / 43.2 tok/s with it, 48.3 / 46.0 / 46.6 without
    // (+6.9% median), prompts unchanged, the token ids identical either way (docs/STRIX_HALO_WINDOWS.md).  Linux gfx1151 keeps the
    // fork on until it is measured there.  STRATA_SH_STREAM=1 turns it back on; STRATA_DEFAULTS=026 keeps v0.2.6's table.
    if (windows && !defaults026) {
        for (auto it = t.begin(); it != t.end(); ++it) {
            if (it->first == "STRATA_SH_STREAM") { t.erase(it); break; }
        }
        // round 0215 (STRIX-PK): two load-ordering switches of the decode kernels, each the same arithmetic in the same order as without it
        // (the kernel hashes are equal; first-token logits and outputs identical in the engine).  UD-Q4_K_XL on a Strix Halo Windows PC, DFlash2
        // serve, 4 request rounds x 2 passes x 4 prompts, interleaved: window time -0.25% (25 of 32 pairs faster, the same window and token count in
        // every pair), alone +0.2% / +0.3%.  Small but consistent; Linux gfx1151 is unmeasured and keeps its table.
        t.push_back({"STRATA_SMALL_UNR", "3"});
        t.push_back({"STRATA_GR_Q8_PFS", "1"});
    }
    return t;
}

bool gfx12_prefill_share_default(const char* gcn_arch, bool defaults026) {
    if (defaults026 || !strata::kernels::gfx_arch_is_gfx12(gcn_arch)) return false;
    const char* off12 = std::getenv("STRATA_GFX12_DEFAULTS");
    return !(off12 != nullptr && off12[0] == '0');
}

bool gfx12_prefill_share_default(const char* gcn_arch) {
    return gfx12_prefill_share_default(gcn_arch, strata::qwen_defaults_026());
}

bool igpu_prompt_defaults_arch(const char* gcn_arch) {
    return strata::kernels::gfx_arch_is(gcn_arch, "gfx1103") || strata::kernels::gfx_arch_is(gcn_arch, "gfx1150") ||
           strata::kernels::gfx_arch_is(gcn_arch, "gfx1151");
}

bool igpu_prompt_set_enabled(const char* gcn_arch, bool windows) {
    const char* off = std::getenv("STRATA_IGPU_DEFAULTS");
    if (off != nullptr && off[0] == '0') return false;
    const char* e = std::getenv("STRATA_IGPU_PROMPT_SET");
    if (e != nullptr && e[0] == '1') return true;
    if (e != nullptr && e[0] == '0') return false;
    // 0.2.8: Strix Halo (gfx1151) gets the matrix-core prompt set on Windows by default.  Measured on the strix box
    // (Qwen3.8-Flash-Next IQ3_S, engine 0.1.52, ids prompts of 4,095 / 8,191 tokens, interleaved pairs, one engine at a
    // time): 4K 690 -> 1,090 and 8K 785 -> 1,183 on the f-024-strix-pp branch (0.2.3 engine, the same switches as
    // environment variables), i.e. x1.58 / x1.51; the first-token KL against the accepted HC_Q8 bar was 0.0088 mean
    // (0.0228 allowed), top-1 the same on every prompt.  Linux gfx1151 stays opt-in until it is measured there; gfx1103
    // keeps its own rule below.
    if (windows && strata::kernels::gfx_arch_is(gcn_arch, "gfx1151")) return true;
    return kIgpuPromptSetDefaultOn && !windows && strata::kernels::gfx_arch_is(gcn_arch, "gfx1103");
}

bool igpu_uma_arena_default(const char* gcn_arch, bool integrated, bool windows, bool on) {
    if (!integrated) return false;
    const char* reg = std::getenv("STRATA_UMA_REGISTER");
    if (reg != nullptr && reg[0] == '1') return false;
    // 0.2.1.2: a Strix Halo (gfx1151) on Windows.  Registering the 47 GiB arena with the driver took ALL the free VRAM (91 GiB before,
    // 0 after; BIOS carve-out 64 GB + 32 GB shared): the expert cache got 0 slots and the engine exited ("the embedding buffer
    // failed"), 3 of 3 starts (notes-022-strix.md).  Unregistered, the arena is held by the working-set lock and the cache gets
    // 24,576 slots.  Independent of `on` (that is the 780M's opt-in).  STRATA_ARENA_PIN_GIB=N / 0 still registers it.
    if (windows) return strata::kernels::gfx_arch_is(gcn_arch, "gfx1151");
    return on && strata::kernels::gfx_arch_is(gcn_arch, "gfx1103");
}

bool igpu_arena_no_thp_default(const char* gcn_arch, bool integrated, bool windows) {
    if (!integrated || windows) return false;
    return strata::kernels::gfx_arch_is(gcn_arch, "gfx1103") || strata::kernels::gfx_arch_is(gcn_arch, "gfx1150") ||
           strata::kernels::gfx_arch_is(gcn_arch, "gfx1151") || strata::kernels::gfx_arch_is(gcn_arch, "gfx1152") ||
           strata::kernels::gfx_arch_is(gcn_arch, "gfx1153");
}

bool igpu_kfd_settle_default(const char* gcn_arch, bool integrated, bool windows) {
    return igpu_arena_no_thp_default(gcn_arch, integrated, windows);   // the same device class
}

bool igpu_cache_drop_default(const char* gcn_arch, bool integrated, bool windows) {
    return igpu_arena_no_thp_default(gcn_arch, integrated, windows);   // the same device class
}

bool igpu_fused_prompt_default(const char* gcn_arch, bool integrated, bool windows) {
    if (!integrated || windows) return false;
    return igpu_prompt_defaults_arch(gcn_arch);
}

std::vector<std::pair<std::string, std::string>> igpu_default_env(const char* gcn_arch, bool integrated) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!integrated || !igpu_prompt_defaults_arch(gcn_arch)) return t;
#if defined(_WIN32)
    const bool win = true;
#else
    const bool win = false;
#endif
    if (!igpu_prompt_set_enabled(gcn_arch, win)) return t;
    // Measured on a Radeon 780M (gfx1103, P2006, Q2_0, notes-153-igpu.md / notes-148-amd.md): prompts 109.5 -> 214.7 tok/s
    // with the first four, 233 with HC_UPMIX, decode unchanged.  Dense projections are 63% of a prompt's GPU time there.
    t = {
        {"STRATA_HIP_WMMA", "1"},      // the prompt attention on matrix cores
        {"STRATA_PF_GEMM", "1"},       // the prompt's FP16 projections on the 128 x 256 WMMA GEMM
        {"STRATA_PA_FAST", "1"},       // the prompt attention with single FP16 q and p
        {"STRATA_SELECT_WMMA", "1"},   // the block scorer on matrix cores
        {"STRATA_HC_UPMIX", "1"},      // the hyper-connection up projection with its epilogue
    };
    // gfx1151 (Strix Halo) on Windows: SELECT_WMMA is in since 0.2.9 (x1.008 at 8K, x1.037 at 32K, x1.077 at 64K), and PF_FUSED (the
    // fused int8 gate/up prompt experts, #136) measured x1.12 there and joins the set.  The 780M and the 890M keep the
    // table above exactly as measured on them.
    if (win && strata::kernels::gfx_arch_is(gcn_arch, "gfx1151")) {
        t = {
            {"STRATA_HIP_WMMA", "1"},
            {"STRATA_PF_GEMM", "1"},
            {"STRATA_PA_FAST", "1"},
            {"STRATA_HC_UPMIX", "1"},
            {"STRATA_PF_FUSED", "1"},
            {"STRATA_SELECT_WMMA", "1"},   // 0.2.9: the block scorer on matrix cores; not bitwise (about 10 of 2,051 selected cells flip at the cutoff
                                           // for queries past ~5K tokens), x1.008 at 8K, x1.037 at 32K, x1.077 at 64K (STRIX-Q-RESULTS.md)
            // 0.2.19 (RDNA3 Wave-2): upgrade gfx1151 Windows prompt experts to native_h11p_kernel (STRATA_PF_F16=2, 128-tok FP16 WMMA),
            // cover Q5_K/Q8_0 layers with STRATA_PF_P1A_L2=1, and enable Wave32 WMMA DFlash2 (2.78x) + rdna_gr/rdna_mmvq (HIP_FAST_DEC=1).
            // Live Strix Halo IQ3_S: +7.5% decode (62.68 -> 67.41 tps), +2.9% pp4k, +1.7% pp8k, +7.6% short pp, KL 4.2e-11..7.6e-7, top1 EXACT.
            {"STRATA_PF_F16", "2"},
            // Round 0215 (STRIX-FIT): the down rows of the F16 expert kernels go to the combine as FP16 (half the bytes written and read).
            {"STRATA_PF_DM16", "1"},
            // The Q4_K / Q5_K gate/up + Q5_1 / Q8_0 down layers (48 of 48 in UD-Q4_K_XL) on the F16 WMMA kernels of src/prefill/moe_p1a.cu.
            {"STRATA_PF_P1A", "1"},
            {"STRATA_PF_P1A_L2", "1"},
            {"STRATA_DFLASH_WMMA", "1"},
            {"STRATA_HIP_FAST_DEC", "1"},
        };
    }
    return t;
}

static void set_default(const std::pair<std::string, std::string>& kv) {
#if defined(_WIN32)
    _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
    setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
}

static std::vector<std::pair<std::string, std::string>> parallel_stack_table() {
    return {
        {"STRATA_CKPT_POOL", "1"},
        {"STRATA_CKPT_POOL_READY", "4"},
        {"STRATA_SLOT_CKPT_MOVE", "1"},
        {"STRATA_SLOT_COPY_DIRECT", "1"},
        {"STRATA_SLOT_COPY_BATCHSYNC", "1"},
        {"STRATA_BATCH_GDN_GROUPS", "1"},
        {"STRATA_BATCH_ATTN_ROWS", "1"},
        {"STRATA_BATCH_SELF_COMMIT", "1"},
        {"STRATA_QSA_SLOTS", "1"},
    };
}

std::vector<std::pair<std::string, std::string>> parallel_default_env(const char* gcn_arch, bool windows, int batch_slots) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!windows || batch_slots < 2 || !strata::kernels::gfx_arch_is_gfx1151(gcn_arch)) return t;
    const char* off = std::getenv("STRATA_GFX1151_DEFAULTS");
    if (off != nullptr && off[0] == '0') return t;
    return parallel_stack_table();
}

std::vector<std::pair<std::string, std::string>> parallel_default_env_cuda(bool linux_cuda, int batch_slots) {
    if (!linux_cuda || batch_slots < 2) return {};
    return parallel_stack_table();
}

std::vector<std::string> apply_parallel_defaults_cuda(bool linux_cuda, int batch_slots) {
    std::vector<std::string> set;
    for (const auto& kv : parallel_default_env_cuda(linux_cuda, batch_slots)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, =0 included
        set_default(kv);
        set.push_back(kv.first);
    }
    return set;
}

std::vector<std::pair<std::string, std::string>> gdn_default_env_cuda(bool linux_cuda) {
    if (!linux_cuda) return {};
    return {{"STRATA_GDN_TC", "1"}, {"STRATA_GDN_CONVL2", "2"}};
}

std::vector<std::string> apply_gdn_defaults_cuda(bool linux_cuda) {
    std::vector<std::string> set;
    for (const auto& kv : gdn_default_env_cuda(linux_cuda)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, =0 included
        set_default(kv);
        set.push_back(kv.first);
    }
    return set;
}

std::vector<std::pair<std::string, std::string>> gdn_chunked_default_env(bool linux_host, bool all_gfx12) {
    if (!linux_host || !all_gfx12) return {};
    return {{"STRATA_GDN_CHUNKED", "1"}};
}

std::vector<std::string> apply_gdn_chunked_default(bool linux_host, bool all_gfx12) {
    std::vector<std::string> set;
    for (const auto& kv : gdn_chunked_default_env(linux_host, all_gfx12)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, =0 included
        set_default(kv);
        set.push_back(kv.first);
    }
    return set;
}

std::vector<std::pair<std::string, std::string>> launch_default_env(const char* gcn_arch, bool windows) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!windows || !strata::kernels::gfx_arch_is_gfx1151(gcn_arch)) return t;
    const char* off = std::getenv("STRATA_GFX1151_DEFAULTS");
    if (off != nullptr && off[0] == '0') return t;
    t = {{"STRATA_VERIFY_ASYNC_LAUNCH", "1"}};
    return t;
}

std::vector<std::string> apply_arch_defaults(const char* gcn_arch, bool integrated, int batch_slots, bool mmq_built) {
    std::vector<std::string> set;
    // the community-made gfx1010 / gfx1030 changes (amd_community.hpp): one line, and only on those two cards
    if (const std::string note = strata::amd_community::startup_line(gcn_arch); !note.empty())
        std::fprintf(stderr, "%s\n", note.c_str());
    for (const auto& kv : arch_default_env(gcn_arch)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
        set_default(kv);
        set.push_back(kv.first);
    }
    {   // discrete RDNA3 (gfx1100 / gfx1101 / gfx1102, gfx11_extra.hpp); kept apart from the returned list like gfx12_extra.hpp
#if defined(_WIN32)
        const bool win11 = true;
#else
        const bool win11 = false;
#endif
        if (!integrated) {
            std::vector<std::string> ex11;
            for (const auto& kv : gfx11_discrete_exact_env(gcn_arch, win11)) {
                if (std::getenv(kv.first.c_str()) != nullptr) continue;
                set_default(kv);
                ex11.push_back(kv.first);
            }
            if (!ex11.empty()) {
                std::fprintf(stderr, "strata: gfx11 (RDNA3): %zu exact speed switches on by default (STRATA_GFX11_DEFAULTS=0 turns them off; a switch you set is kept): ",
                             ex11.size());
                for (size_t i = 0; i < ex11.size(); ++i) {
                    const char* nm = std::strncmp(ex11[i].c_str(), "STRATA_", 7) == 0 ? ex11[i].c_str() + 7 : ex11[i].c_str();
                    std::fprintf(stderr, "%s%s", i ? " " : "", nm);
                }
                std::fprintf(stderr, "\n");
            }
            std::vector<std::string> wm11;
            for (const auto& kv : gfx11_discrete_wmma_env(gcn_arch)) {
                if (std::getenv(kv.first.c_str()) != nullptr) continue;
                set_default(kv);
                wm11.push_back(kv.first);
            }
            if (!wm11.empty()) {
                std::fprintf(stderr, "strata: gfx11 (RDNA3): %zu matrix-core prompt & MoE switches on by default (STRATA_GFX11_WMMA_DEFAULTS=0 or STRATA_GFX11_DEFAULTS=0 turns them off; NAME=0 turns one off): ",
                             wm11.size());
                for (size_t i = 0; i < wm11.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", wm11[i].c_str() + 7);
                std::fprintf(stderr, "\n");
            }
            std::vector<std::string> par11;
            for (const auto& kv : gfx11_discrete_parallel_env(gcn_arch, batch_slots)) {
                if (std::getenv(kv.first.c_str()) != nullptr) continue;
                set_default(kv);
                par11.push_back(kv.first);
            }
            if (!par11.empty()) {
                std::fprintf(stderr, "strata: gfx11 (RDNA3): exact parallel-request switches on for %d batch slots (STRATA_GFX11_DEFAULTS=0 turns them off; a switch you set is kept): ",
                             batch_slots);
                for (size_t i = 0; i < par11.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", par11[i].c_str() + 7);
                std::fprintf(stderr, "\n");
            }
        }
    }
    {   // gfx12 extras kept apart from the table (gfx12_extra.hpp); not counted in the returned list
        std::vector<std::string> extra;
        for (const auto& kv : gfx12_exact_extra_env(gcn_arch)) {
            if (std::getenv(kv.first.c_str()) != nullptr) continue;
            set_default(kv);
            extra.push_back(kv.first);
        }
        if (!extra.empty()) {
            std::fprintf(stderr, "strata: gfx12 (RDNA4): exact extra switches on by default (STRATA_GFX12_DEFAULTS=0 turns them off; a switch you set is kept): ");
            for (size_t i = 0; i < extra.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", extra[i].c_str() + 7);
            std::fprintf(stderr, "\n");
        }
    }
    {   // gfx12 defaults that change the answers (gfx12_extra.hpp): the matrix-core QSA scorer from 28,672 tokens; its own line
        const auto vc = gfx12_value_changing_env(gcn_arch);
        bool any = false, kq = false;
        for (const auto& kv : vc) {
            if (std::getenv(kv.first.c_str()) != nullptr) continue;
            set_default(kv);
            if (kv.first == "STRATA_MMQ_KQ") kq = true; else any = true;
        }
        if (kq && !mmq_built)   // a build without MMQ: the 'prompt kernels' line (prefill.cpp mmq_plan) follows in every such build once a prompt runs
            std::fprintf(stderr, "strata: gfx12 (RDNA4): a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own kernels; "
                                 "the 'prompt kernels' line below gives the counts\n");
        else if (kq)   // the engine says nothing more on a pack without K-quant experts: the variable is never read there
            std::fprintf(stderr, "strata: gfx12 (RDNA4): a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on llama.cpp's MMQ kernels (+10..17%% prompt speed on an R9700, "
                                 "first-token KL against the FP16 path about 0.03; STRATA_MMQ_KQ=0 or STRATA_GFX12_DEFAULTS=0 turns it off)\n");
        const char* wm = std::getenv("STRATA_SELECT_WMMA");   // the line is only true while the scorer switch is not set to 0
        if (any && !(wm != nullptr && wm[0] == '0'))
            std::fprintf(stderr, "strata: gfx12 (RDNA4): the matrix-core QSA block scorer is on once a prompt is past 28,672 tokens (+5.7%% prompt speed at 98K on an R9700, shorter prompts unchanged; "
                                 "the first-token KL against the warp kernel is 0.002 on average above 30K; STRATA_SELECT_WMMA=0 or STRATA_GFX12_DEFAULTS=0 turns it off)\n");
    }
    if (strata::kernels::gfx_arch_is_gfx12(gcn_arch) && std::getenv("STRATA_GDN_CHUNKED") == nullptr) {   // the length-gated chunked GDN scan (prefill/kernels.cu: gdn_chunked_auto)
        const char* off12 = std::getenv("STRATA_GFX12_DEFAULTS");
        if (!(off12 != nullptr && off12[0] == '0'))
            std::fprintf(stderr, "strata: RDNA4 (gfx12): prompt chunks of 30,000+ tokens use the chunked GDN scan (STRATA_GDN_CHUNKED=0 turns it off)\n");
    }
    if (!set.empty()) {
        const bool g12 = strata::kernels::gfx_arch_is_gfx12(gcn_arch);
        const bool g103 = arch_is_gfx103x(gcn_arch);
        if (g103)
            std::fprintf(stderr, "strata: gfx103x (RDNA2): %zu speed switches on by default, proven and experimental "
                                 "(STRATA_GFX103X_DEFAULTS=0 turns all off, STRATA_GFX103X_EXPERIMENTAL=0 the experimental "
                                 "ones: PROMPT_F16 PA_DOT4 EXPERT_DOWN_L KV_PREFETCH SPLIT_MTP_BATCH TOPK_STREAM TOPK_AUTO "
                                 "KV_PF_RESIDENT MMVQ_ROW MMVQ_SET NORM_ROPE; a switch you set is kept): ", set.size());
        else
        std::fprintf(stderr, "strata: %s: %zu exact speed switches on by default (%s=0 turns "
                             "them off; a switch you set is kept): ",
                     g12 ? "gfx12 (RDNA4)" : "gfx1151 (Strix Halo)", set.size(),
                     g12 ? "STRATA_GFX12_DEFAULTS" : "STRATA_GFX1151_DEFAULTS");
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    std::vector<std::string> igpu;
    for (const auto& kv : igpu_default_env(gcn_arch, integrated)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;
        set_default(kv);
        igpu.push_back(kv.first);
    }
    if (!igpu.empty()) {
        std::fprintf(stderr, "strata: integrated GPU (%s): the matrix-core prompt set is on (1.6x to 2x faster prompts on a "
                             "Radeon 780M, the answers differ in the last bits): ", gcn_arch);
        for (size_t i = 0; i < igpu.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", igpu[i].c_str() + 7);
        std::fprintf(stderr, ".  Turn one off with NAME=0 (for example STRATA_HC_UPMIX=0), all of them with STRATA_IGPU_PROMPT_SET=0");
#if defined(_WIN32)
        std::fprintf(stderr, ".  Not yet tested on Windows");
#endif
        std::fprintf(stderr, "\n");
        set.insert(set.end(), igpu.begin(), igpu.end());
    }
    std::vector<std::string> par;
#if defined(_WIN32)
    const bool win_host = true;
#else
    const bool win_host = false;
#endif
    // Linux integrated gfx11 (gfx1103 / gfx1150 / gfx1151): the prompt experts on Strata's fused int8 kernels.  Silent: the prefill's own line
    // ("prompt experts on the fused int8 kernels (STRATA_PF_FUSED=1 ...") is printed when the kernels are taken.  A value the user set is kept (=0 = MMQ).
    if (igpu_fused_prompt_default(gcn_arch, integrated, win_host) && std::getenv("STRATA_PF_FUSED") == nullptr)
        set_default({"STRATA_PF_FUSED", "1"});
    for (const auto& kv : parallel_default_env(gcn_arch, win_host, batch_slots)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;
        set_default(kv);
        par.push_back(kv.first);
    }
    if (!par.empty()) {
        std::fprintf(stderr, "strata: gfx1151 (Strix Halo): the exact parallel-request switches are on for %d batch slots (STRATA_GFX1151_DEFAULTS=0 turns them off; a switch you set is kept): ", batch_slots);
        for (size_t i = 0; i < par.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", par[i].c_str() + 7);
        std::fprintf(stderr, "\n");
        set.insert(set.end(), par.begin(), par.end());
    }
    std::vector<std::string> lau;
    for (const auto& kv : launch_default_env(gcn_arch, win_host)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;
        set_default(kv);
        lau.push_back(kv.first);
    }
    if (!lau.empty()) {
        std::fprintf(stderr, "strata: gfx1151 (Strix Halo): the verify window's graph is launched from a helper thread (the main thread serves the doorbells meanwhile; STRATA_GFX1151_DEFAULTS=0 or STRATA_VERIFY_ASYNC_LAUNCH=0 turns it off)\n");
        set.insert(set.end(), lau.begin(), lau.end());
    }
#if defined(__linux__)
    if (integrated) {
        if (std::FILE* osf = std::fopen("/proc/sys/kernel/osrelease", "r")) {
            char osrel[256] = {0};
            if (std::fgets(osrel, sizeof(osrel), osf) && wsl2_ryzen_apu_unsupported(gcn_arch, integrated, osrel)) {
                std::fprintf(stderr, "strata: WARNING: WSL2 on an integrated Ryzen APU (%s) is unsupported in ROCm 10.2 (#10097) "
                                     "and may stall or reset KFD/dxgkrnl; run the native Windows HIP build instead\n",
                             gcn_arch);
            }
            std::fclose(osf);
        }
    }
#endif
    return set;
}

}  // namespace strata::core
