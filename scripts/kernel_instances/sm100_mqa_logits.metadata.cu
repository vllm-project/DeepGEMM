#include <deep_gemm/scheduler/sm100_mqa_logits.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sched::sm100_mqa_logits_metadata<
        4, 384, 148, 3, 2, 256
    >);
};
