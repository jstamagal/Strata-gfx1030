// Build the lab's actual generator and dequantization guard as CPU-only code.
// No HIP headers, runtime dependency, allocation or launch is compiled here.
#define STRATA_LAB_FIXTURE_ONLY 1
#include "decode_expert_lab.cpp"
