#include <deep_gemm/impls/sm100_sparse_mqa_logits.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_paged_sparse_mqa_logits<
        32, 64, 8, 2, 3, 5, 4, 148, 2, false
    >);
};
