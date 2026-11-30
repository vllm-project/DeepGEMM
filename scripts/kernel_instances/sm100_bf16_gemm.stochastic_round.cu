#include <deep_gemm/impls/sm100_bf16_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_bf16_gemm_impl<
        cute::UMMA::Major::K, cute::UMMA::Major::K,
        0, 32768, 512,
        32, 224, 64,
        1,
        128, 128, 64,
        6,
        128, 128,
        1, false,
        148,
        128,
        false, true,
        GemmType::Normal, false,
        cutlass::bfloat16_t,
        epilogue::operators::StochasticRoundToBF16,
        100, 2
    >);
};
