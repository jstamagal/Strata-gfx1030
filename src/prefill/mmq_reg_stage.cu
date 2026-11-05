// A separate, renamed Q8_0 vendor instance: flag-off uses the original image.
// Both loaders use the original dot, scale, writeback and scheduler code.
#define mul_mat_q_process_tile strata_reg_mul_mat_q_process_tile
#define mul_mat_q strata_reg_mul_mat_q
#define launch_mul_mat_q strata_reg_launch_mul_mat_q
#define mul_mat_q_switch_J strata_reg_mul_mat_q_switch_J
#define mul_mat_q_case strata_reg_mul_mat_q_case
#include "prport3-mmq/mmq.cuh"
DECL_MMQ_CASE(GGML_TYPE_Q8_0);
namespace strata::prefill::mmq {
void run_q8_reg_stage(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s) {
    strata_reg_mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, a, s);
}
}
