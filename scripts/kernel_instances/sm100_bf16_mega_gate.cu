#include <deep_gemm/impls/sm100_bf16_mega_gate.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_bf16_mega_gate_impl<
        7168, 256,
        256,
        2, 1, 1,
        8,
        false, true, false, false, false, false, false, false
    >);
};
