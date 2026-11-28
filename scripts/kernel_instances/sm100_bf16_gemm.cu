#include <deep_gemm/impls/sm100_bf16_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_bf16_gemm_impl<
        cute::UMMA::Major::K, cute::UMMA::Major::K,
        0, 4096, 4096,
        128, 256, 64,
        1,
        128, 128, 128,
        6,
        128, 128,
        2, false,
        148,
        128,
        false, false,
        GemmType::Normal, false,
        cutlass::bfloat16_t,
        epilogue::operators::Identity,
        100, 2
    >);
};
