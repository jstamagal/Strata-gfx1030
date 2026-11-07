// The dense qwen4exp engine's prompt path (FNX_MODEL=q4d): the prompt through decode windows of MAXT rows (the 27B's FNX_PF_WINDOWS
// check, here the only path). Every row is a decode row, so the prompt's state is the one decode windows leave; a batched GEMM prompt
// path (s27_prefill.cu's, with the hyper-connection reads) is the next step for prompt speed.
#include "engine.hpp"
#include "engine_parts.hpp"
#include "env.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace fnx {

struct Engine::Pf {
    int dev = 0;
    unsigned seq = 0;
};
struct Engine::PfRing {};

void Engine::prefill_alloc() {}

void Engine::prefill(const std::vector<int>& tokens, int after) {
    (void) after;
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("prefill: a window is not committed");
    const size_t nt = tokens.size();
    if (pos_ + (int) nt > max_ctx_) throw Refused("prefill: context full");
    for (size_t i = 0; i < nt; i += MAXT) {
        const size_t e = std::min(nt, i + MAXT);
        const int T = (int) (e - i);
        verify(std::vector<int>(tokens.begin() + (long) i, tokens.begin() + (long) e));
        commit(T);
        if (on_prefill_chunk && (e % (size_t) (8 * MAXT) == 0 || e == nt)) on_prefill_chunk((int) e);
    }
}

}  // namespace fnx
