// include/strata/kernels/mtp_experts.hpp - the MTP drafter's routed experts in more than one weight format, and the
// drafter's capture of its own MoE inputs for offline requantization (tools/mtp_quant.py, tools/mtp_score.py).
//
// A drafter runtime dir's experts.txt (absent: every expert is a cpu::BLOB, the S2 Q2_0 layout) can say
//     format native <gu_type> <d_type>            every expert a NativeExpertLayout blob (native_expert_grouped)
//     format mixed <gu_type> <d_type> <n_hi>      + a line "hi <id> ..." : those n_hi experts native, the rest S2
// experts.bin then holds the S2 blobs of the S2 experts in id order, then the native blobs of the others in id order.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// One plan of grouped experts, the layout moe_grouped_s2 / native_expert_grouped read: group g's blob at ptr[g], its
/// entries [start[g], start[g + 1]) with dst (the row of `out`) and tok (the activation row); counts[0] groups,
/// counts[1] entries.
struct MtpPlan {
    unsigned long long* ptr = nullptr;
    int32_t* start = nullptr;
    int32_t* counts = nullptr;
    int32_t* dst = nullptr;
    int32_t* tok = nullptr;
};

/// The routed ids (n = tokens x k, token-major) split into two plans by `map[id]`: >= 0 an S2 slot (lo_base +
/// slot * lo_blob, plan a), < 0 a native slot -(map + 1) (hi_base + slot * hi_blob, plan b).  An expert routed by
/// several tokens is one group with an entry per token.  One block; n <= 160.
void mtp_split_plan(const int32_t* ids, int n, int k_per_tok, const int32_t* map, const uint8_t* lo_base,
                    int64_t lo_blob, const uint8_t* hi_base, int64_t hi_blob, MtpPlan a, MtpPlan b, void* stream);

/// STRATA_MTP_CAPTURE: one record per MoE evaluation of the drafter, appended to a ring in mapped host memory at
/// slot (*counter % slots) and *counter incremented after the record is written (a single block; ordered on the
/// stream).  Record layout (all little-endian; `rec_bytes` = mtp_capture_record_bytes(n_embd, hc, k)):
///   int32 magic 0x4d545043 ('MTPC'), int32 version 1, int32 seq (the counter value), int32 cell (step[0]),
///   int32 out_id, float prob, int32 k, int32 n_embd, int32 hc, int32 pad[7]                    (64 bytes)
///   int32 ids[k], float w[k]                                                    (the router's picks and weights)
///   float mixed[n_embd]     the MoE input (the MLP hyper-connection read's output)
///   float R[hc * n_embd]    the residual streams before the MoE write (the attention write included)
///   float inj[hc]           the MoE's injection weights
///   float y[n_embd]         the routed experts' combine plus the shared expert (what the write adds)
///   float sample[n_embd]    the head's input (the final mixer's output)
struct MtpCaptureSrc {
    const int32_t* step = nullptr;
    const int32_t* out_id = nullptr;
    const float* prob = nullptr;
    const int32_t* ids = nullptr;
    const float* w = nullptr;
    const float* mixed = nullptr;
    const float* R = nullptr;
    const float* inj = nullptr;
    const float* y = nullptr;
    const float* sample = nullptr;
    int k = 10, n_embd = 0, hc = 0;
};
uint64_t mtp_capture_record_bytes(int n_embd, int hc, int k);
void mtp_capture_append(const MtpCaptureSrc& src, uint8_t* ring, uint32_t* counter, int slots, uint64_t rec_bytes,
                        void* stream);

}  // namespace strata::kernels
