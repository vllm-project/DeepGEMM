#include <deep_gemm/impls/sm120_bmk_bnk_mn.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm120_bmn_bnk_mn_gemm_impl<
        128, 128, 4096,
        128, 128, 64,
        4,
        128,
        2,
        128, 256
    >);
};
