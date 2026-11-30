#include <deep_gemm/impls/sm120_bf16_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm120_bf16_gemm_impl<
        0, 4096, 4096,
        1,
        128, 64, 64,
        128, 128,
        128,
        3,
        128, 256,
        170,
        GemmType::Normal, false,
        cutlass::bfloat16_t,
        epilogue::operators::Identity,
        true,
        1
    >);
};
