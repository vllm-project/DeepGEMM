#pragma once

#include <deep_gemm/layout/mega_moe_inference.cuh>

// Fork-only layout for `sm100_bf16_mega_moe_ext`: upstream's `MegaMoEBuffer` followed by the post-expert norm partials.
// The upstream part is untouched, so a buffer sized for this layout also fits every upstream kernel of the same shape.
namespace deep_gemm::layout::inference::ext {

struct MegaMoEExtBuffer: MegaMoEBuffer {
    // One FP32 squared-norm partial per 128 output columns of each (top-k slot, token), written by GEMM2's epilogue
    // (also to a remote source rank); the epilogue grid sync and the `combine_ready_count` release publish them with
    // the BF16 rows of `combine_token_buffer`
    Buffer combine_norm_buffer;

    CUTLASS_HOST_DEVICE
    MegaMoEExtBuffer(void* base,
                     const uint32_t& hidden,
                     const uint32_t& intermediate_hidden,
                     const uint32_t& num_ranks,
                     const uint32_t& num_experts,
                     const uint32_t& num_max_tokens_per_rank,
                     const uint32_t& num_topk,
                     const uint32_t& num_ring_tokens,
                     const uint32_t& num_sf_ring_tokens,
                     const bool& with_sf,
                     const uint32_t& num_shared_experts = 0):
        MegaMoEBuffer(base, hidden, intermediate_hidden, num_ranks, num_experts, num_max_tokens_per_rank,
                      num_topk, num_ring_tokens, num_sf_ring_tokens, with_sf, num_shared_experts) {
        combine_norm_buffer = Buffer(
            Data(get_num_norm_partial_bytes(hidden), false), num_topk, num_max_tokens_per_rank,
            combine_token_buffer.get_end_ptr());
    }

    CUTLASS_HOST_DEVICE
    static constexpr uint32_t get_num_norm_partial_bytes(const uint32_t& hidden) {
        return hidden / 128 * sizeof(float);
    }

    CUTLASS_HOST_DEVICE
    int64_t get_num_bytes() const {
        return static_cast<uint8_t*>(combine_norm_buffer.get_end_ptr())
               - reinterpret_cast<uint8_t*>(workspace.signals);
    }
};

} // namespace deep_gemm::layout::inference::ext
