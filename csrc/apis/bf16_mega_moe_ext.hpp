#pragma once

// Fork-only BF16 Mega MoE (see `AI/mega-moe-fork.md`): the post-expert norm and TRT-LLM weights on
// `sm100_bf16_mega_moe_ext`, over the upstream symmetric buffer views plus `MegaMoEExtBuffer`'s norm partials

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include "../utils/torch_compat.hpp"
#include "../torch_library_utils.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <tuple>

#include <deep_gemm/layout/mega_moe_ext.cuh>

#include "../runtime/runtime.hpp"
#include "../jit_kernels/impls/sm100_bf16_mega_moe_ext.hpp"
#include "locality_domain.hpp"
#include "mega_moe_inference.hpp"

namespace deep_gemm::mega_moe::inference::ext {

// Bytes `MegaMoEExtBuffer` adds after upstream's BF16 buffer of the same shape
static int64_t get_symm_buffer_ext_bytes_for_bf16_mega_moe(
    const int& num_max_tokens_per_rank, const int& num_topk, const int& hidden) {
    DG_HOST_ASSERT(num_max_tokens_per_rank >= 0 and num_topk >= 0 and hidden > 0 and hidden % 128 == 0);
    return static_cast<int64_t>(num_topk) * num_max_tokens_per_rank *
           layout::inference::ext::MegaMoEExtBuffer::get_num_norm_partial_bytes(hidden);
}

template <bool use_trtllm_weights>
static void bf16_mega_moe_ext(
    const torch::stable::Tensor& y,
    const torch::stable::Tensor& l1_weights,
    const torch::stable::Tensor& l2_weights,
    const std::optional<torch::stable::Tensor>& shared_l1_weights_opt,
    const std::optional<torch::stable::Tensor>& shared_l2_weights_opt,
    const std::optional<torch::stable::Tensor>& cumulative_local_expert_recv_stats,
    const torch::stable::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math,
    const float& activation_alpha,
    const float& activation_beta,
    const std::optional<torch::stable::Tensor>& post_expert_norm_gamma_opt,
    const float& post_expert_norm_eps,
    const std::optional<int64_t>& num_tokens_for_block_m
) {
    // Config checks
    const auto num_tokens = static_cast<int>(y.size(0));
    // One count on all ranks (e.g. the mean tokens per rank) picks the tiles: every rank receives the others' tokens
    const auto block_m_num_tokens = checked_int(num_tokens_for_block_m.value_or(num_tokens));
    DG_HOST_ASSERT(0 <= block_m_num_tokens and block_m_num_tokens <= num_max_tokens_per_rank);
    DG_HOST_ASSERT(activation == "swiglu" or activation == "swiglustep");
    DG_HOST_ASSERT(shared_l1_weights_opt.has_value() == shared_l2_weights_opt.has_value());

    // Activation checks
    const auto activation_clamp =
        activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DG_HOST_ASSERT(activation_clamp > 0);
    if (activation == "swiglustep") {
        DG_HOST_ASSERT(activation_alpha == 1.0f and activation_beta == 0.0f);
        DG_HOST_ASSERT(not shared_l1_weights_opt.has_value());
    }
    DG_HOST_ASSERT(std::isfinite(activation_alpha));
    DG_HOST_ASSERT(std::isfinite(activation_beta));

    // Tensor checks
    const auto arch_major = jit->device.get_arch_major();
    // TRT-LLM weights: [num_experts, K / 64, N, 64]
    const auto get_shape = [](const torch::stable::Tensor& t) {
        if constexpr (use_trtllm_weights) {
            DG_HOST_ASSERT(t.dim() == 4 and t.size(3) == 64 and t.is_contiguous() and
                           "TRT-LLM BF16 weights must be contiguous [num_experts, K / 64, N, 64]");
            return std::make_tuple(static_cast<int>(t.size(0)), static_cast<int>(t.size(2)),
                                   static_cast<int>(t.size(1) * 64));
        } else {
            return check_weights_layout_3d(t);
        }
    };
    const auto [num_experts_per_rank, intermediate_hidden_2, hidden] = get_shape(l1_weights);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] = get_shape(l2_weights);
    if constexpr (use_trtllm_weights) {
        DG_HOST_ASSERT(not shared_l1_weights_opt.has_value() and
                       "TRT-LLM BF16 weight layout does not support fused shared experts");
        DG_HOST_ASSERT(hidden % 64 == 0 and intermediate_hidden % 64 == 0 and hidden % 32 == 0);
    } else {
        DG_HOST_ASSERT(is_localized(l1_weights) == is_localized(l2_weights));
    }
    DG_HOST_ASSERT(l1_weights.scalar_type() == torch::headeronly::ScalarType::BFloat16);
    DG_HOST_ASSERT(l2_weights.scalar_type() == torch::headeronly::ScalarType::BFloat16);
    DG_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);
    DG_HOST_ASSERT(num_experts_per_rank == num_experts_per_rank_);
    DG_HOST_ASSERT(hidden == hidden_);
    DG_HOST_ASSERT(intermediate_hidden_2 == 2 * intermediate_hidden);

    int num_shared_experts = 0, shared_intermediate_hidden = 0;
    torch::stable::Tensor shared_l1_weights, shared_l2_weights;
    if (shared_l1_weights_opt.has_value()) {
        shared_l1_weights = shared_l1_weights_opt.value();
        shared_l2_weights = shared_l2_weights_opt.value();
        const auto [shared_l1_n, shared_l1_k] = check_weights_layout_2d(shared_l1_weights);
        const auto [shared_l2_n, shared_l2_k] = check_weights_layout_2d(shared_l2_weights);
        DG_HOST_ASSERT(is_localized(shared_l1_weights) == is_localized(l1_weights));
        DG_HOST_ASSERT(is_localized(shared_l2_weights) == is_localized(l2_weights));
        shared_intermediate_hidden = shared_l2_k;
        num_shared_experts = shared_intermediate_hidden / intermediate_hidden;

        DG_HOST_ASSERT(shared_intermediate_hidden % intermediate_hidden == 0);
        DG_HOST_ASSERT(shared_l1_n == shared_intermediate_hidden * 2);
        DG_HOST_ASSERT(shared_l1_k == hidden);
        DG_HOST_ASSERT(shared_l2_n == hidden);
        DG_HOST_ASSERT(shared_l1_weights.scalar_type() == torch::headeronly::ScalarType::BFloat16);
        DG_HOST_ASSERT(shared_l2_weights.scalar_type() == torch::headeronly::ScalarType::BFloat16);
    }

    // Check stats counter
    if (cumulative_local_expert_recv_stats.has_value()) {
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::headeronly::ScalarType::Int);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
    }

    // Check buffer bytes: upstream's views, then the norm partials of `MegaMoEExtBuffer`
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts_ = num_experts_per_rank * num_ranks;
    const auto layout_info = build_symm_buffer_layout(
        num_ranks, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        "bf16xbf16", activation, num_shared_experts
    );
    const auto ext_buffer = layout::inference::ext::MegaMoEExtBuffer(
        nullptr, hidden, intermediate_hidden,
        num_ranks, num_experts, num_max_tokens_per_rank,
        num_topk, layout_info.num_ring_tokens, 0, false,
        num_shared_experts);
    DG_HOST_ASSERT(torch_compat::nbytes(sym_buffer) >= static_cast<size_t>(ext_buffer.get_num_bytes()));
    DG_HOST_ASSERT(num_experts == num_experts_);

    const void* post_expert_norm_gamma_ptr = nullptr;
    if (post_expert_norm_gamma_opt.has_value()) {
        const auto& gamma = post_expert_norm_gamma_opt.value();
        DG_HOST_ASSERT(gamma.scalar_type() == torch::headeronly::ScalarType::Float and gamma.is_contiguous());
        DG_HOST_ASSERT(gamma.dim() == 1 and gamma.size(0) == hidden);
        DG_HOST_ASSERT(gamma.is_cuda() and gamma.get_device_index() == y.get_device_index());
        DG_HOST_ASSERT(num_shared_experts == 0);
        DG_HOST_ASSERT(post_expert_norm_eps > 0);
        post_expert_norm_gamma_ptr = gamma.mutable_data_ptr();
    }

    // Already registered tensors
    const auto [x, _x_sf, topk_idx, topk_weights,
                shared_l1_acts, _shared_l1_acts_sf, shared_l2_acts, _shared_l2_acts_sf,
                l1_acts, _l1_acts_sf, l2_acts, _l2_acts_sf] =
        slice_symm_buffer_from_layout(sym_buffer, layout_info);

    // Dispatch into different architectures
    if (arch_major == 10) {
        sm100_bf16_mega_moe_ext<use_trtllm_weights>(y,
                            l1_acts, l2_acts,
                            shared_l1_acts, shared_l2_acts,
                            l1_weights, l2_weights,
                            shared_l1_weights, shared_l2_weights,
                            locality_domain::get_balanced_sm_locality_domains(),
                            cumulative_local_expert_recv_stats,
                            sym_buffer_ptrs,
                            rank_idx, num_max_tokens_per_rank,
                            num_experts_per_rank,
                            num_shared_experts,
                            num_tokens, block_m_num_tokens, num_topk,
                            hidden, intermediate_hidden,
                            activation_clamp, activation == "swiglustep", activation_alpha, activation_beta,
                            fast_math,
                            post_expert_norm_gamma_ptr, post_expert_norm_eps);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }

    // Zero the entire symmetric buffer for debug mode
    // NOTES: caller must re-copy inputs into the buffer before each kernel call
    if (deep_jit::get_env<int>("DG_COMM_KERNEL_DEBUG"))
        torch_compat::zero_(sym_buffer);
}

} // namespace deep_gemm::mega_moe::inference::ext

namespace deep_gemm::torch_registration {

static int64_t get_symm_buffer_ext_bytes_for_bf16_mega_moe(
    const int64_t& num_max_tokens_per_rank, const int64_t& num_topk, const int64_t& hidden) {
    return mega_moe::inference::ext::get_symm_buffer_ext_bytes_for_bf16_mega_moe(
        mega_moe::inference::checked_int(num_max_tokens_per_rank), mega_moe::inference::checked_int(num_topk),
        mega_moe::inference::checked_int(hidden));
}

static void bf16_mega_moe_ext(
    const torch::stable::Tensor& y,
    const torch::stable::Tensor& l1_weights,
    const torch::stable::Tensor& l2_weights,
    const std::optional<torch::stable::Tensor>& shared_l1_weights_opt,
    const std::optional<torch::stable::Tensor>& shared_l2_weights_opt,
    const std::optional<torch::stable::Tensor>& cumulative_local_expert_recv_stats,
    const torch::stable::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int64_t& rank_idx,
    const int64_t& num_max_tokens_per_rank,
    const int64_t& num_experts,
    const int64_t& num_topk,
    const std::string& activation,
    const std::optional<double>& activation_clamp_opt,
    const bool& fast_math,
    const double& activation_alpha,
    const double& activation_beta,
    const std::optional<torch::stable::Tensor>& post_expert_norm_gamma_opt,
    const double& post_expert_norm_eps,
    const std::string& weight_layout,
    const std::optional<int64_t>& num_tokens_for_block_m) {
    DG_HOST_ASSERT(weight_layout == "native" or weight_layout == "trtllm");
    const auto launch = weight_layout == "trtllm" ?
        &mega_moe::inference::ext::bf16_mega_moe_ext<true> : &mega_moe::inference::ext::bf16_mega_moe_ext<false>;
    launch(
        y, l1_weights, l2_weights, shared_l1_weights_opt, shared_l2_weights_opt,
        cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs,
        mega_moe::inference::checked_int(rank_idx), mega_moe::inference::checked_int(num_max_tokens_per_rank),
        mega_moe::inference::checked_int(num_experts), mega_moe::inference::checked_int(num_topk), activation,
        activation_clamp_opt.has_value() ? std::optional<float>(static_cast<float>(activation_clamp_opt.value())) : std::nullopt,
        fast_math,
        static_cast<float>(activation_alpha), static_cast<float>(activation_beta),
        post_expert_norm_gamma_opt, static_cast<float>(post_expert_norm_eps), num_tokens_for_block_m);
}

} // namespace deep_gemm::torch_registration

STABLE_TORCH_LIBRARY_FRAGMENT(deep_gemm, m) {
    m.def("get_symm_buffer_ext_bytes_for_bf16_mega_moe(int num_max_tokens_per_rank, int num_topk, int hidden) -> int");
    m.def("bf16_mega_moe_ext(Tensor(a!) y, Tensor l1_weights, Tensor l2_weights, Tensor? shared_l1_weights_opt, Tensor? shared_l2_weights_opt, Tensor(b!)? cumulative_local_expert_recv_stats, Tensor(c!) sym_buffer, int[] sym_buffer_ptrs, int rank_idx, int num_max_tokens_per_rank, int num_experts, int num_topk, str activation, float? activation_clamp_opt, bool fast_math, float activation_alpha, float activation_beta, Tensor? post_expert_norm_gamma_opt, float post_expert_norm_eps, str weight_layout, int? num_tokens_for_block_m=None) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(deep_gemm, CompositeExplicitAutograd, m) {
    m.impl("get_symm_buffer_ext_bytes_for_bf16_mega_moe", TORCH_BOX(&deep_gemm::torch_registration::get_symm_buffer_ext_bytes_for_bf16_mega_moe));
}

STABLE_TORCH_LIBRARY_IMPL(deep_gemm, CUDA, m) {
    m.impl("bf16_mega_moe_ext", TORCH_BOX(&deep_gemm::torch_registration::bf16_mega_moe_ext));
}
