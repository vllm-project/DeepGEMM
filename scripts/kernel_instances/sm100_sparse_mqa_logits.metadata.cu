#include <deep_gemm/scheduler/sm100_sparse_mqa_logits_metadata.cuh>

using namespace deep_gemm;
using namespace deep_gemm::sched::sparse_mqa_logits;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_sparse_mqa_logits_metadata<
        false, false, 2, 512, 8, 2048, 64, 8, 148, 256
    >);
};
