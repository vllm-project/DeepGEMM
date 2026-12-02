#pragma once

#include <deep_gemm/scheduler/mega_moe/inference.cuh>

namespace deep_gemm::mega_moe::inference::fp8_fp4_ext {

#if defined(__CUDACC__) or defined(__CLION_IDE__)

// Each finished L1 N block toggles its bit in `l2_full_mask`, so L2 K blocks can start as soon as they are fed
// NOTES: the mask parity per ring generation relies on the ring capacity, see `get_num_max_live_pool_blocks`
// `L1_OUT_BLOCK_N` is the L1 output width (L2 K) of one L1 N block: half of `BLOCK_N` for gated activations
template <uint32_t L1_SHAPE_N, uint32_t BLOCK_N, uint32_t BLOCK_K, uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2>
struct L2KBlockDependency {
    static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    static constexpr uint32_t kNumL1BlockNsPerL2KBlock = BLOCK_K / L1_OUT_BLOCK_N;
    static constexpr uint64_t kFullMask = kNumL1BlockNs == 64 ? ~0ull : (1ull << kNumL1BlockNs) - 1;
    DG_STATIC_ASSERT(kNumL1BlockNs <= 64, "Too many L1 N blocks for the L2 readiness mask");
    DG_STATIC_ASSERT(BLOCK_K % L1_OUT_BLOCK_N == 0, "Invalid L1/L2 shape relationship");

    const uint64_t* mask_ptr;
    uint64_t expected_mask, pending_mask = kFullMask;

    CUTLASS_DEVICE L2KBlockDependency(const uint64_t* mask_ptr, const uint32_t& generation_idx):
        mask_ptr(mask_ptr), expected_mask(generation_idx & 1 ? 0ull : kFullMask) {}

    CUTLASS_DEVICE static void arrive(const uint64_t* mask_ptr, const uint32_t& n_block_idx) {
        ptx::red_xor_rel(mask_ptr, 1ull << n_block_idx);
    }

    // Re-read the mask only when the K block is not fed yet
    CUTLASS_DEVICE void wait(const uint32_t& k_block_idx) {
        const auto k_block_mask = ((1ull << kNumL1BlockNsPerL2KBlock) - 1) << (k_block_idx * kNumL1BlockNsPerL2KBlock);
        if (pending_mask & k_block_mask) {
            do {
                pending_mask = ptx::ld_acq_gpu(mask_ptr) ^ expected_mask;
            } while (pending_mask & k_block_mask);
            ptx::fence_async_global();
        }
    }
};

#endif

} // namespace deep_gemm::mega_moe::inference::fp8_fp4_ext
