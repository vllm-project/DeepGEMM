#pragma once

#include <deep_gemm/layout/mega_moe_inference.cuh>

// Fork-only layout. BF16 shared experts with FP8/FP4 routed experts widen the shared L2 buffer and omit its scale
// factors. The post-expert norm partials follow the combine rows when enabled.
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
                     const uint32_t& num_shared_experts = 0,
                     const bool& with_post_expert_norm = true,
                     const bool& shared_bf16 = false,
                     const bool& has_shared_norm_slot = false,
                     const uint32_t& shared_hidden_size = 0):
        MegaMoEBuffer(base, hidden, intermediate_hidden, num_ranks, num_experts, num_max_tokens_per_rank,
                      num_topk, num_ring_tokens, num_sf_ring_tokens, with_sf, num_shared_experts, shared_hidden_size) {
        if (shared_bf16 and num_shared_experts > 0) {
            auto* shared_start = input_topk_weights_buffer.get_end_ptr();
            shared_l1_sf_buffer = Buffer(Data(0, false), 1, 0, shared_start);
            const auto shared_width = intermediate_hidden * num_shared_experts;
            shared_l2_token_buffer = Buffer(Data(shared_width * 2), 1, num_max_tokens_per_rank, shared_start);
            shared_l2_sf_buffer = Buffer(Data(0, false), 1, 0, shared_l2_token_buffer.get_end_ptr());
            l1_token_buffer.base = shared_l2_token_buffer.get_end_ptr();
            l1_sf_buffer.base = l1_token_buffer.get_end_ptr();
            l1_topk_weights_buffer.base = l1_sf_buffer.get_end_ptr();
            l2_token_buffer.base = l1_topk_weights_buffer.get_end_ptr();
            l2_sf_buffer.base = l2_token_buffer.get_end_ptr();
            combine_token_buffer.base = l2_sf_buffer.get_end_ptr();
        }
        const auto norm_slots = with_post_expert_norm ? num_topk + has_shared_norm_slot : 0u;
        combine_norm_buffer = Buffer(
            Data(get_num_norm_partial_bytes(hidden), false), norm_slots, num_max_tokens_per_rank,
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
