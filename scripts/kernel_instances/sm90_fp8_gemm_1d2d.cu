#include <deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm90_fp8_gemm_1d2d_impl<
        cute::UMMA::Major::K,
        0, 4096, 12288,
        1,
        256, 128, 128,
        128, 128, 128,
        3,
        128, 256,
        2, true,
        132, GemmType::Normal,
        cutlass::bfloat16_t
    >);
};
