#include <deep_gemm/impls/sm100_mega_mhc_inference.cuh>

using namespace deep_gemm::mega_mhc_inference;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_mega_mhc_impl<
        4096, 16, 148,
        true, true, 0, 8
    >);
};
