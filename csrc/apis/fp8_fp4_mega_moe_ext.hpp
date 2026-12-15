#pragma once

#include <format>

#include "mega_moe_inference.hpp"
#include <deep_gemm/layout/mega_moe_ext.cuh>
#include "../jit_kernels/impls/sm100_fp8_fp4_mega_moe_ext.hpp"

namespace deep_gemm::mega_moe::inference::ext {

static SymmBufferLayoutInfo build_fp8_fp4_ext_layout(
    const int num_ranks, const int num_experts, const int num_max_tokens_per_rank,
    const int num_topk, const int hidden, const int intermediate_hidden, const std::string& mma_type,
    const std::string& activation, const int num_shared_experts, const bool shared_bf16,
    const bool with_post_expert_norm, const int shared_hidden_size = 0) {
    DG_HOST_ASSERT(jit->device.get_arch_major() == 10);
    DG_HOST_ASSERT(mma_type == "fp8xfp8" or mma_type == "fp8xfp4");
    const bool gated = activation != "relu2";
    DG_HOST_ASSERT(not gated or activation == "swiglu" or activation == "swiglustep" or activation == "situ");
    DG_HOST_ASSERT(not shared_bf16 or not gated);
    using Signals = layout::inference::MegaMoESignals;
    DG_HOST_ASSERT(num_ranks > 0 and num_ranks <= layout::kNumMaxRanks);
    DG_HOST_ASSERT(num_experts > 0 and num_experts <= Signals::kNumMaxExperts and num_experts % num_ranks == 0);
    const auto local_experts = num_experts / num_ranks;
    DG_HOST_ASSERT(local_experts <= Signals::kNumMaxExpertsPerRank);
    DG_HOST_ASSERT(num_max_tokens_per_rank >= 0 and num_max_tokens_per_rank <=
                   Signals::kNumMaxSharedL2Blocks * layout::inference::kMinCandidateBlockM);
    DG_HOST_ASSERT(num_topk > 0 and num_topk <= num_experts and num_topk <= (num_shared_experts > 0 ? 31 : 32));
    DG_HOST_ASSERT(num_shared_experts >= 0);
    DG_HOST_ASSERT(hidden > 0 and hidden <= std::numeric_limits<int>::max() / 2 and hidden % 256 == 0);
    const auto l1_factor = gated ? 2 : 1;
    DG_HOST_ASSERT(intermediate_hidden > 0 and intermediate_hidden % (gated ? 128 : 256) == 0);
    DG_HOST_ASSERT(intermediate_hidden <= (64 * 128) / l1_factor);
    DG_HOST_ASSERT(num_shared_experts <= std::numeric_limits<int>::max() / 2 / intermediate_hidden);

    // Upstream's capacity helper takes a gated intermediate width; use half the actual L1 width.
    const auto half_l1_width = gated ? intermediate_hidden : intermediate_hidden / 2;
    const auto num_sms = get_num_sms_for_mega_moe_inference();
    const auto max_routed_tokens = num_max_tokens_per_rank * num_ranks * std::min(num_topk, local_experts);
    int num_ring_tokens = 0;
    for (const auto block_m: layout::inference::kCandidateBlockM) {
        const auto pool_blocks = ceil_div(max_routed_tokens, block_m) + local_experts;
        const auto live_blocks = get_num_max_live_pool_blocks(pool_blocks, num_sms, hidden, half_l1_width);
        num_ring_tokens = std::max(num_ring_tokens, live_blocks * block_m);
    }
    num_ring_tokens = math::align(num_ring_tokens, layout::inference::kLCMCandidateBlockM);
    if (std::get<1>(get_pull_config(hidden)) > 1) {
        num_ring_tokens = std::max(num_ring_tokens, layout::inference::get_num_max_pool_tokens(
            num_ranks, num_max_tokens_per_rank, num_topk, local_experts));
    }
    DG_HOST_ASSERT(num_ring_tokens <= Signals::kNumMaxRingBlocks * layout::inference::kMinCandidateBlockM);
    int num_sf_ring_tokens = 0;
    for (const auto block_m: layout::inference::kCandidateBlockM) {
        num_sf_ring_tokens = std::max(num_sf_ring_tokens, layout::inference::get_num_sf_ring_tokens(num_ring_tokens, block_m));
    }
    DG_HOST_ASSERT(num_sf_ring_tokens % 4 == 0);

    const auto buffer = layout::inference::ext::MegaMoEExtBuffer(
        nullptr, hidden, intermediate_hidden, num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        num_ring_tokens, num_sf_ring_tokens, true, num_shared_experts, with_post_expert_norm, shared_bf16,
        num_shared_experts > 0, checked_int(shared_hidden_size));
    SymmBufferLayoutInfo info;
    info.num_bytes = buffer.get_num_bytes();
    info.input_token_base = reinterpret_cast<int64_t>(buffer.input_token_buffer.base);
    info.input_sf_base = reinterpret_cast<int64_t>(buffer.input_sf_buffer.base);
    info.input_topk_idx_base = reinterpret_cast<int64_t>(buffer.input_topk_idx_buffer.base);
    info.input_topk_weights_base = reinterpret_cast<int64_t>(buffer.input_topk_weights_buffer.base);
    info.shared_l1_token_base = reinterpret_cast<int64_t>(buffer.shared_l1_token_buffer.base);
    info.shared_l1_sf_base = reinterpret_cast<int64_t>(buffer.shared_l1_sf_buffer.base);
    info.shared_l2_token_base = reinterpret_cast<int64_t>(buffer.shared_l2_token_buffer.base);
    info.shared_l2_sf_base = reinterpret_cast<int64_t>(buffer.shared_l2_sf_buffer.base);
    info.l1_token_base = reinterpret_cast<int64_t>(buffer.l1_token_buffer.base);
    info.l1_sf_base = reinterpret_cast<int64_t>(buffer.l1_sf_buffer.base);
    info.l2_token_base = reinterpret_cast<int64_t>(buffer.l2_token_buffer.base);
    info.l2_sf_base = reinterpret_cast<int64_t>(buffer.l2_sf_buffer.base);
    info.with_sf = true;
    info.num_max_tokens_per_rank = num_max_tokens_per_rank;
    info.num_topk = num_topk;
    info.hidden = hidden;
    info.intermediate_hidden = intermediate_hidden;
    info.num_shared_experts = num_shared_experts;
    info.shared_intermediate_hidden = intermediate_hidden * num_shared_experts;
    info.num_ring_tokens = num_ring_tokens;
    info.num_sf_ring_tokens = num_sf_ring_tokens;
    info.shared_hidden_size = shared_hidden_size;
    return info;
}

static SymmBufferSlice slice_fp8_fp4_ext_buffer(
    const torch::stable::Tensor& buffer, SymmBufferLayoutInfo info, const bool shared_bf16) {
    if (not shared_bf16 or info.num_shared_experts == 0)
        return slice_symm_buffer_from_layout(buffer, info);
    info.num_shared_experts = 0;
    auto views = slice_symm_buffer_from_layout(buffer, info);
    std::get<4>(views) = torch::stable::Tensor();
    std::get<6>(views) = torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), info.shared_l2_token_base),
        {info.num_max_tokens_per_rank, info.shared_intermediate_hidden},
        buffer.device(), torch::headeronly::ScalarType::BFloat16);
    return views;
}

static void fp8_fp4_mega_moe_ext(
    const torch::stable::Tensor& y,
    const std::tuple<torch::stable::Tensor, torch::stable::Tensor>& l1_weights_tuple,
    const std::tuple<torch::stable::Tensor, torch::stable::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::stable::Tensor, torch::stable::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::stable::Tensor, torch::stable::Tensor>>& shared_l2_weights_tuple_opt,
    // BF16 shared experts (ReLU^2, SM100): plain BF16 shared weights (undefined SF) and the BF16 input tokens
    const std::optional<torch::stable::Tensor>& x_bf16_opt,
    // Latent-MoE (cross-width) shared experts: the shared expert's own input width and its
    // unreduced BF16 output, written beside the routed `y`
    const int64_t& shared_hidden_size,
    const std::optional<torch::stable::Tensor>& shared_y_opt,
    const std::optional<torch::stable::Tensor>& cumulative_local_expert_recv_stats,
    const torch::stable::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const std::tuple<int, int, int>& recipe,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math,
    const float& activation_alpha,
    const float& activation_beta,
    const std::optional<torch::stable::Tensor>& rms_weights,
    const std::optional<float>& rms_eps,
    const std::optional<torch::stable::Tensor>& post_expert_norm_scales_opt,
    const float& post_expert_norm_eps,
    const std::string& weight_layout,
    const std::optional<int64_t>& num_tokens_for_block_m
) {
    const auto [l1_weights, l1_weights_sf] = l1_weights_tuple;
    const auto [l2_weights, l2_weights_sf] = l2_weights_tuple;

    // Config checks
    DG_HOST_ASSERT(jit->device.get_arch_major() == 10);
    DG_HOST_ASSERT(y.dim() == 2 and y.is_cuda() and y.size(0) <= num_max_tokens_per_rank);
    const auto num_tokens = static_cast<int>(y.size(0));
    // One count on all ranks (e.g. the mean tokens per rank) picks the tiles: every rank receives the others' tokens
    const auto block_m_num_tokens = checked_int(num_tokens_for_block_m.value_or(num_tokens));
    DG_HOST_ASSERT(0 <= block_m_num_tokens and block_m_num_tokens <= num_max_tokens_per_rank);
    const auto [rm, rn, rk] = recipe;
    DG_HOST_ASSERT(rm == 1 and rn == 1 and rk == 32);
    DG_HOST_ASSERT(activation == "swiglu" or activation == "swiglustep" or activation == "situ" or activation == "relu2");
    DG_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == shared_l2_weights_tuple_opt.has_value());
    const bool is_gated = activation != "relu2";
    const int l1_n_factor = is_gated ? 2 : 1;
    // TRT-LLM weights: MXFP4 ReLU^2 routed experts as TRT-LLM's weight preparation leaves them
    DG_HOST_ASSERT(weight_layout == "native" or weight_layout == "trtllm");
    const bool use_trtllm_weights = weight_layout == "trtllm";
    DG_HOST_ASSERT(not use_trtllm_weights or not is_gated);

    // Activation checks
    const auto activation_clamp =
        activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DG_HOST_ASSERT(activation_clamp > 0);
    if (activation == "swiglustep") {
        DG_HOST_ASSERT(activation_alpha == 1.0f and activation_beta == 0.0f);
        DG_HOST_ASSERT(not shared_l1_weights_tuple_opt.has_value());
    }
    DG_HOST_ASSERT(std::isfinite(activation_alpha));
    DG_HOST_ASSERT(std::isfinite(activation_beta));
    if (activation == "situ") {
        DG_HOST_ASSERT(activation_alpha > 0);
        // Zero represents FlashInfer's optional, unset situ_linear_beta.
        DG_HOST_ASSERT(activation_beta >= 0);
    }
    if (not is_gated)
        DG_HOST_ASSERT(not activation_clamp_opt.has_value() and activation_alpha == 1.0f and activation_beta == 0.0f);

    // Tensor checks
    const auto [num_experts_per_rank, l1_shape_n, hidden] = check_weights_layout_3d(l1_weights);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] = check_weights_layout_3d(l2_weights);
    DG_HOST_ASSERT(is_localized(l1_weights) == is_localized(l2_weights));
    const auto weight_dtype = l1_weights.scalar_type();
    DG_HOST_ASSERT(weight_dtype == torch::headeronly::ScalarType::Float8_e4m3fn or weight_dtype == kPackedFP4);
    DG_HOST_ASSERT(l2_weights.scalar_type() == weight_dtype);
    DG_HOST_ASSERT(num_experts_per_rank == num_experts_per_rank_);
    DG_HOST_ASSERT(hidden == hidden_);
    DG_HOST_ASSERT(intermediate_hidden > 0 and intermediate_hidden <= (64 * 128) / l1_n_factor);
    DG_HOST_ASSERT(l1_shape_n == l1_n_factor * intermediate_hidden);

    // Output: BF16, or on SM100 the FP32 combine accumulator; optional fused RMSNorm on SM100
    DG_HOST_ASSERT(y.size(1) == hidden);
    DG_HOST_ASSERT((y.scalar_type() == torch::headeronly::ScalarType::BFloat16 or
                    y.scalar_type() == torch::headeronly::ScalarType::Float) and y.is_contiguous());
    DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(y.data_ptr()) % (y.scalar_type() == torch::headeronly::ScalarType::Float ? 32 : 16) == 0);
    if (rms_weights.has_value()) {
        DG_HOST_ASSERT(rms_weights->dim() == 1 and rms_weights->size(0) == hidden);
        DG_HOST_ASSERT(rms_weights->scalar_type() == y.scalar_type() and rms_weights->is_contiguous());
        DG_HOST_ASSERT(rms_weights->device() == y.device());
        DG_HOST_ASSERT(rms_eps.has_value() and std::isfinite(rms_eps.value()) and rms_eps.value() > 0);
    }

    // Check weight SF layout for UE8M0 packing, MN-major, and TMA alignment
    constexpr int kGranMN = 1;
    constexpr int gran_k = 32;
    const auto sf_dtype = torch::headeronly::ScalarType::Int;
    if (use_trtllm_weights) {
        // UE8M0 bytes `[E, N, K / 32]`, rows shuffled and block-swizzled per `[N / 128][K / 128][128 words]`
        DG_HOST_ASSERT(weight_dtype == kPackedFP4 and not is_localized(l1_weights));
        DG_HOST_ASSERT(hidden % 128 == 0 and intermediate_hidden % 128 == 0);
        for (const auto& [sf, n, k]: {std::make_tuple(l1_weights_sf, l1_shape_n, hidden),
                                      std::make_tuple(l2_weights_sf, hidden, intermediate_hidden)}) {
            DG_HOST_ASSERT(sf.is_contiguous() and sf.element_size() == 1 and sf.dim() == 3);
            DG_HOST_ASSERT(sf.size(0) == num_experts_per_rank and sf.size(1) == n and sf.size(2) == k / gran_k);
            DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(sf.data_ptr()) % 16 == 0);
        }
    } else {
        check_sf_layout(l1_weights_sf, l1_shape_n, hidden, kGranMN, gran_k,
                        num_experts_per_rank, true, false, sf_dtype);
        check_sf_layout(l2_weights_sf, hidden, intermediate_hidden, kGranMN, gran_k,
                        num_experts_per_rank, true, false, sf_dtype);
    }

    int num_shared_experts = 0, shared_intermediate_hidden = 0;
    bool shared_bf16 = false;
    torch::stable::Tensor shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf, x_bf16;
    if (shared_l1_weights_tuple_opt.has_value()) {
        std::tie(shared_l1_weights, shared_l1_weights_sf) = shared_l1_weights_tuple_opt.value();
        std::tie(shared_l2_weights, shared_l2_weights_sf) = shared_l2_weights_tuple_opt.value();
        const auto [shared_l1_n, shared_l1_k] = check_weights_layout_2d(shared_l1_weights);
        const auto [shared_l2_n, shared_l2_k] = check_weights_layout_2d(shared_l2_weights);
        DG_HOST_ASSERT(is_localized(shared_l1_weights) == is_localized(l1_weights));
        DG_HOST_ASSERT(is_localized(shared_l2_weights) == is_localized(l2_weights));
        shared_intermediate_hidden = shared_l2_k;
        num_shared_experts = shared_intermediate_hidden / intermediate_hidden;

        DG_HOST_ASSERT(shared_intermediate_hidden % intermediate_hidden == 0);
        DG_HOST_ASSERT(shared_intermediate_hidden <= std::numeric_limits<int>::max() / l1_n_factor);
        DG_HOST_ASSERT(shared_l1_n == shared_intermediate_hidden * l1_n_factor);
        // A latent-MoE (cross-width) shared expert reads its own input width
        const int shared_hidden = static_cast<int>(shared_hidden_size);
        DG_HOST_ASSERT(shared_hidden >= 0 and shared_hidden % 256 == 0);
        DG_HOST_ASSERT((shared_hidden > 0) == shared_y_opt.has_value());
        DG_HOST_ASSERT(shared_hidden == 0 or not shared_bf16);
        DG_HOST_ASSERT(shared_l1_k == (shared_hidden > 0 ? shared_hidden : hidden));
        DG_HOST_ASSERT(shared_l2_n == (shared_hidden > 0 ? shared_hidden : hidden));
        shared_bf16 = shared_l1_weights.scalar_type() == torch::headeronly::ScalarType::BFloat16;
        if (shared_bf16) {
            DG_HOST_ASSERT(not is_gated);
            DG_HOST_ASSERT(shared_l2_weights.scalar_type() == torch::headeronly::ScalarType::BFloat16);
            DG_HOST_ASSERT(not shared_l1_weights_sf.defined() and not shared_l2_weights_sf.defined());

            // Rows past `num_tokens` are not read
            DG_HOST_ASSERT(x_bf16_opt.has_value());
            x_bf16 = x_bf16_opt.value();
            DG_HOST_ASSERT(x_bf16.scalar_type() == torch::headeronly::ScalarType::BFloat16 and x_bf16.is_contiguous());
            DG_HOST_ASSERT(x_bf16.dim() == 2 and x_bf16.size(0) >= num_tokens and x_bf16.size(1) == hidden);
            DG_HOST_ASSERT(x_bf16.is_cuda() and x_bf16.get_device_index() == y.get_device_index());
            DG_HOST_ASSERT(num_tokens == 0 or reinterpret_cast<uintptr_t>(x_bf16.data_ptr()) % 16 == 0);
        } else {
            DG_HOST_ASSERT(shared_l1_weights.scalar_type() == torch::headeronly::ScalarType::Float8_e4m3fn);
            DG_HOST_ASSERT(shared_l2_weights.scalar_type() == torch::headeronly::ScalarType::Float8_e4m3fn);
            check_sf_layout(shared_l1_weights_sf, shared_l1_n, shared_hidden > 0 ? shared_hidden : hidden,
                            kGranMN, gran_k, std::nullopt, true, false, sf_dtype);
            check_sf_layout(shared_l2_weights_sf, shared_hidden > 0 ? shared_hidden : hidden,
                            shared_intermediate_hidden, kGranMN, gran_k, std::nullopt, true, false, sf_dtype);
        }
    }
    DG_HOST_ASSERT(shared_bf16 or not x_bf16_opt.has_value());
    torch::stable::Tensor shared_y;
    if (shared_y_opt.has_value()) {
        // The cross-width shared expert's unreduced per-rank output, beside `y`
        shared_y = shared_y_opt.value();
        DG_HOST_ASSERT(shared_y.scalar_type() == torch::headeronly::ScalarType::BFloat16);
        DG_HOST_ASSERT(shared_y.dim() == 2 and shared_y.is_contiguous());
        DG_HOST_ASSERT(shared_y.size(0) == num_tokens and shared_y.size(1) == shared_hidden_size);
        DG_HOST_ASSERT(shared_y.is_cuda() and shared_y.get_device_index() == y.get_device_index());
        DG_HOST_ASSERT(num_tokens == 0 or reinterpret_cast<uintptr_t>(shared_y.data_ptr()) % 16 == 0);
    }

    // Check stats counter
    if (cumulative_local_expert_recv_stats.has_value()) {
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::headeronly::ScalarType::Int);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
    }

    // Check buffer bytes
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts_ = num_experts_per_rank * num_ranks;
    const auto layout_info = build_fp8_fp4_ext_layout(
        num_ranks, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        weight_dtype == torch::headeronly::ScalarType::Float8_e4m3fn ? "fp8xfp8" : "fp8xfp4",
        activation, num_shared_experts, shared_bf16, post_expert_norm_scales_opt.has_value(),
        static_cast<int>(shared_hidden_size)
    );
    const auto buffer_bytes = torch_compat::nbytes(sym_buffer);
    if (buffer_bytes < static_cast<size_t>(layout_info.num_bytes)) {
        DG_HOST_UNREACHABLE(std::format(
            "FP8/FP4 Mega MoE buffer has {} bytes, but launch requires {} "
            "(activation={}, with_post_expert_norm={}, shared_dtype={})",
            buffer_bytes, layout_info.num_bytes, activation, post_expert_norm_scales_opt.has_value(),
            num_shared_experts == 0 ? "none" : shared_bf16 ? "bf16" : "fp8"));
    }
    DG_HOST_ASSERT(num_experts == num_experts_);

    // Per-expert post-expert RMSNorm: `rms_norm(y) * scales[local_expert]` per routed slot before the weighted top-k sum,
    // and `rms_norm(y_shared) * scales[num_experts_per_rank]` (weight 1) for the fused shared experts (FP8 or BF16)
    // NOTES: rows follow the local expert slots (EPLB moves them with the weights)
    const void* post_expert_norm_scales_ptr = nullptr;
    if (post_expert_norm_scales_opt.has_value()) {
        const auto& scales = post_expert_norm_scales_opt.value();
        DG_HOST_ASSERT(scales.scalar_type() == torch::headeronly::ScalarType::Float and scales.is_contiguous());
        // One row per local expert, plus the shared expert's row when shared experts are fused
        DG_HOST_ASSERT(scales.dim() == 2 and scales.size(1) == hidden and
                       scales.size(0) == num_experts_per_rank + (num_shared_experts > 0 ? 1 : 0));
        DG_HOST_ASSERT(scales.is_cuda() and scales.get_device_index() == y.get_device_index());
        // The kernel loads the scales as `float4`
        DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(scales.data_ptr()) % 16 == 0);
        DG_HOST_ASSERT(std::isfinite(post_expert_norm_eps) and post_expert_norm_eps > 0);
        post_expert_norm_scales_ptr = scales.mutable_data_ptr();
    }

    // Already registered tensors
    const auto [x, x_sf, topk_idx, topk_weights,
                shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                l1_acts, l1_acts_sf, l2_acts, l2_acts_sf] =
        slice_fp8_fp4_ext_buffer(sym_buffer, layout_info, shared_bf16);

    deep_gemm::fp8_fp4_ext::sm100_fp8_fp4_mega_moe_ext(
        y,
        l1_acts, l1_acts_sf,
        l2_acts, l2_acts_sf,
        shared_bf16 ? x_bf16 : shared_l1_acts, shared_l1_acts_sf,
        shared_l2_acts, shared_l2_acts_sf,
        l1_weights, l2_weights,
        l1_weights_sf, l2_weights_sf,
        shared_l1_weights, shared_l2_weights,
        shared_l1_weights_sf, shared_l2_weights_sf,
        shared_y,
        locality_domain::get_balanced_sm_locality_domains(),
        cumulative_local_expert_recv_stats,
        sym_buffer_ptrs,
        rank_idx, num_max_tokens_per_rank,
        num_experts_per_rank,
        num_shared_experts,
        num_tokens, block_m_num_tokens, num_topk,
        hidden, intermediate_hidden, static_cast<int>(shared_hidden_size),
        activation, activation_clamp, activation_alpha, activation_beta,
        fast_math, rms_weights, rms_eps.value_or(0.0f),
        is_gated, post_expert_norm_scales_ptr, post_expert_norm_eps,
        use_trtllm_weights
    );

    // Zero the entire symmetric buffer for debug mode
    // NOTES: caller must re-copy inputs into the buffer before each kernel call
    if (deep_jit::get_env<int>("DG_COMM_KERNEL_DEBUG"))
        torch_compat::zero_(sym_buffer);
}

} // namespace deep_gemm::mega_moe::inference::ext

namespace deep_gemm::torch_registration {

static std::tuple<int64_t, std::vector<int64_t>> get_symm_buffer_size_for_fp8_fp4_mega_moe_ext(
    int64_t num_ranks, int64_t num_experts, int64_t num_max_tokens_per_rank, int64_t num_topk,
    int64_t hidden, int64_t intermediate_hidden, const std::string& mma_type, const std::string& activation,
    int64_t num_shared_experts, bool shared_bf16, bool with_post_expert_norm, int64_t shared_hidden_size) {
    using mega_moe::inference::checked_int;
    const auto layout_info = mega_moe::inference::ext::build_fp8_fp4_ext_layout(
        checked_int(num_ranks), checked_int(num_experts), checked_int(num_max_tokens_per_rank),
        checked_int(num_topk), checked_int(hidden), checked_int(intermediate_hidden),
        mma_type, activation, checked_int(num_shared_experts), shared_bf16, with_post_expert_norm,
        checked_int(shared_hidden_size));
    return {layout_info.num_bytes, layout_info.to_int_list()};
}

static mega_moe::inference::SymmBufferSlice slice_symm_buffer_for_fp8_fp4_mega_moe_ext(
    const torch::stable::Tensor& buffer, const std::vector<int64_t>& layout_info, bool shared_bf16) {
    return mega_moe::inference::ext::slice_fp8_fp4_ext_buffer(
        buffer, mega_moe::inference::SymmBufferLayoutInfo::from_int_list(layout_info), shared_bf16);
}

static std::tuple<int, int, int> checked_recipe(const std::vector<int64_t>& recipe) {
    DG_HOST_ASSERT(recipe.size() == 3);
    return {mega_moe::inference::checked_int(recipe[0]), mega_moe::inference::checked_int(recipe[1]), mega_moe::inference::checked_int(recipe[2])};
}

static std::optional<std::tuple<torch::stable::Tensor, torch::stable::Tensor>> make_optional_shared_weights(
    const std::optional<torch::stable::Tensor>& value,
    const std::optional<torch::stable::Tensor>& scale_factor) {
    if (value.has_value() and not scale_factor.has_value()) {
        DG_HOST_ASSERT(value->scalar_type() == torch::headeronly::ScalarType::BFloat16);
        return std::make_tuple(*value, torch::stable::Tensor());
    }
    return make_optional_tensor_pair(value, scale_factor);
}

static void fp8_fp4_mega_moe_ext(
    const torch::stable::Tensor& y,
    const torch::stable::Tensor& l1_weights_tuple,
    const torch::stable::Tensor& l1_weights_tuple_sf,
    const torch::stable::Tensor& l2_weights_tuple,
    const torch::stable::Tensor& l2_weights_tuple_sf,
    const std::optional<torch::stable::Tensor>& shared_l1_weights_tuple_opt,
    const std::optional<torch::stable::Tensor>& shared_l1_weights_tuple_opt_sf,
    const std::optional<torch::stable::Tensor>& shared_l2_weights_tuple_opt,
    const std::optional<torch::stable::Tensor>& shared_l2_weights_tuple_opt_sf,
    int64_t shared_hidden_size,
    const std::optional<torch::stable::Tensor>& shared_y_opt,
    const std::optional<torch::stable::Tensor>& cumulative_local_expert_recv_stats,
    const torch::stable::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int64_t& rank_idx,
    const int64_t& num_max_tokens_per_rank,
    const int64_t& num_experts,
    const int64_t& num_topk,
    const std::vector<int64_t>& recipe,
    const std::string& activation,
    const std::optional<double>& activation_clamp_opt,
    const bool& fast_math,
    const double& activation_alpha,
    const double& activation_beta,
    const std::optional<torch::stable::Tensor>& rms_weights,
    const std::optional<double>& rms_eps,
    const std::optional<torch::stable::Tensor>& post_expert_norm_scales_opt,
    const double& post_expert_norm_eps,
    const std::optional<torch::stable::Tensor>& x_bf16_opt,
    const std::string& weight_layout,
    const std::optional<int64_t>& num_tokens_for_block_m) {
    mega_moe::inference::ext::fp8_fp4_mega_moe_ext(
        y, {l1_weights_tuple, l1_weights_tuple_sf}, {l2_weights_tuple, l2_weights_tuple_sf},
        make_optional_shared_weights(shared_l1_weights_tuple_opt, shared_l1_weights_tuple_opt_sf),
        make_optional_shared_weights(shared_l2_weights_tuple_opt, shared_l2_weights_tuple_opt_sf),
        x_bf16_opt,
        shared_hidden_size, shared_y_opt,
        cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs,
        mega_moe::inference::checked_int(rank_idx), mega_moe::inference::checked_int(num_max_tokens_per_rank),
        mega_moe::inference::checked_int(num_experts), mega_moe::inference::checked_int(num_topk), checked_recipe(recipe),
        activation, activation_clamp_opt, fast_math,
        static_cast<float>(activation_alpha), static_cast<float>(activation_beta),
        rms_weights, rms_eps.has_value() ? std::optional<float>(static_cast<float>(rms_eps.value())) : std::nullopt,
        post_expert_norm_scales_opt, static_cast<float>(post_expert_norm_eps), weight_layout,
        num_tokens_for_block_m);
}

} // namespace deep_gemm::torch_registration

STABLE_TORCH_LIBRARY_FRAGMENT(deep_gemm, m) {
    m.def("get_symm_buffer_size_for_fp8_fp4_mega_moe_ext(int num_ranks, int num_experts, int num_max_tokens_per_rank, int num_topk, int hidden, int intermediate_hidden, str mma_type, str activation, int num_shared_experts, bool shared_bf16, bool with_post_expert_norm, int shared_hidden_size=0) -> (int, int[])");
    m.def("_slice_symm_buffer_for_fp8_fp4_mega_moe_ext(Tensor(a) buffer, int[] layout_info, bool shared_bf16) -> (Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a))");
    m.def("fp8_fp4_mega_moe_ext(Tensor(a!) y, Tensor l1_weights_tuple, Tensor l1_weights_tuple_sf, Tensor l2_weights_tuple, Tensor l2_weights_tuple_sf, Tensor? shared_l1_weights_tuple_opt, Tensor? shared_l1_weights_tuple_opt_sf, Tensor? shared_l2_weights_tuple_opt, Tensor? shared_l2_weights_tuple_opt_sf, int shared_hidden_size, Tensor? shared_y_opt, Tensor(b!)? cumulative_local_expert_recv_stats, Tensor(c!) sym_buffer, int[] sym_buffer_ptrs, int rank_idx, int num_max_tokens_per_rank, int num_experts, int num_topk, int[3] recipe, str activation, float? activation_clamp_opt, bool fast_math, float activation_alpha, float activation_beta, Tensor? rms_weights, float? rms_eps, Tensor? post_expert_norm_scales_opt=None, float post_expert_norm_eps=0.0, Tensor? x_bf16_opt=None, str weight_layout=\"native\", int? num_tokens_for_block_m=None) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(deep_gemm, CompositeExplicitAutograd, m) {
    m.impl("get_symm_buffer_size_for_fp8_fp4_mega_moe_ext", TORCH_BOX(&deep_gemm::torch_registration::get_symm_buffer_size_for_fp8_fp4_mega_moe_ext));
}

STABLE_TORCH_LIBRARY_IMPL(deep_gemm, CUDA, m) {
    m.impl("_slice_symm_buffer_for_fp8_fp4_mega_moe_ext", TORCH_BOX(&deep_gemm::torch_registration::slice_symm_buffer_for_fp8_fp4_mega_moe_ext));
    m.impl("fp8_fp4_mega_moe_ext", TORCH_BOX(&deep_gemm::torch_registration::fp8_fp4_mega_moe_ext));
}
