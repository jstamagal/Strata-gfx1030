// The Metal engine shares the host loop scheduler's callers, but has no loop adapter kernels.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/shared_expert.hpp"

namespace strata::metal_engine {
void missing(const char* name);
}

namespace strata::kernels {

const LoopAdapter& loop_adapter() {
    static const LoopAdapter unloaded;
    return unloaded;
}

const LoopLoraPair* LoopAdapter::lora(int, int64_t, LoopTarget) const { return nullptr; }
bool loop_adapter_load(const std::string&, int, float, int64_t, int64_t, int64_t, std::string&, std::string& err) {
    err = "loop_adapter: --loop-adapter requires the CUDA or HIP backend";
    return false;
}
bool loop_adapter_replicate(std::string&) { return true; }
void loop_adapter_free() {}
int64_t loop_extra_gdn_slots(int64_t, int64_t, int64_t) { return 0; }
int64_t loop_extra_qsa_slots(int64_t, int64_t, int64_t) { return 0; }
std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t interval, int64_t layer_lo, int64_t layer_hi) {
    return detail::build_unlooped_schedule(n_layers, interval, layer_lo, layer_hi);
}
bool loop_split_cyclic(const std::vector<int64_t>&) { return false; }
std::vector<LoopVisit> build_loop_itinerary(int64_t, int64_t, const std::vector<int64_t>&) { return {}; }

void loop_workspace_entry(const float*, const float*, float*, int, int, void*) {
    strata::metal_engine::missing("strata::kernels::loop_workspace_entry");
}
void loop_cross_pass_mixer(const float*, const float*, float*, int, int, int, void*) {
    strata::metal_engine::missing("strata::kernels::loop_cross_pass_mixer");
}
void loop_lora_add(const float*, int, float*, int, int, int64_t, LoopTarget, int, void*) {}
void loop_lora_add_f16(const uint16_t*, int, float*, int, int, int64_t, LoopTarget, int, void*) {}
void loop_gdn_ab_epilogue(const float*, const float*, const float*, const float*, float*, float*, int, int, void*) {
    strata::metal_engine::missing("strata::kernels::loop_gdn_ab_epilogue");
}
void loop_cd_hidden(const float*, const float*, float*, float, int, void*) {
    strata::metal_engine::missing("strata::kernels::loop_cd_hidden");
}

void shared_expert_multi(int n_tok, const float* x, const uint16_t* x_bf16, const NativeSharedWeights& nw,
                         const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd,
                         int64_t n_ff, void* stream, const void* x_q8_1_ready, int lfuse, int, int64_t) {
    shared_expert_multi(n_tok, x, x_bf16, nw, gate_inp_bf16, gate, up, g, out, n_embd, n_ff, stream, x_q8_1_ready, lfuse);
}

}  // namespace strata::kernels
