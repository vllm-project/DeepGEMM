#pragma once

// SM90 uses the pre-inference layout and scheduler (see `AI/mega-moe-fork.md`).

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include "../utils/torch_compat.hpp"
#include "../torch_library_utils.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <tuple>

#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/scheduler/mega_moe.cuh>

#include "../runtime/runtime.hpp"
// The launcher needs the SM90 heuristics but only includes the generic header.
#include "../jit_kernels/heuristics/mega_moe_sm90.hpp"
#include "../jit_kernels/impls/sm90_fp8_fp4_mega_moe.hpp"
#include "mega_moe_inference.hpp"

namespace deep_gemm::mega_moe::sm90 {

using inference::checked_int;
using inference::SymmBufferLayoutInfo;
using inference::SymmBufferSlice;

static int get_token_alignment_for_sm90_mega_moe() {
    return layout::kLCMCandidateBlockM;
}

static int get_block_m_for_sm90_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const std::string& mma_type) {
    DG_HOST_ASSERT(num_tokens >= 0);
    const auto mma_kind = mma_type == "bf16xnvfp4" ? MmaKind::BF16 : parse_mma_kind(mma_type);
    const auto [cluster_size, block_m, store_block_m_l1, store_block_m_l2, block_k, num_epilogue_threads] =
        get_block_config_for_mega_moe(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens, mma_kind,
                                      mma_type == "fp8xfp8", mma_type == "bf16xnvfp4");
    return block_m;
}

static SymmBufferLayoutInfo build_sm90_symm_buffer_layout(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    const int& num_shared_experts = 0, const bool& with_post_expert_norm = false) {
    DG_HOST_ASSERT(num_ranks > 0 and num_ranks <= layout::kNumMaxRanks);
    DG_HOST_ASSERT(num_experts % num_ranks == 0);
    DG_HOST_ASSERT(activation == "swiglu" or activation == "swiglustep" or activation == "situ" or activation == "relu2");
    DG_HOST_ASSERT(num_shared_experts >= 0);

    const bool gated = activation != "relu2";
    DG_HOST_ASSERT((gated and not with_post_expert_norm) or (mma_type == "fp8xfp4" and num_shared_experts == 0));
    DG_HOST_ASSERT(mma_type != "bf16xnvfp4" or (num_shared_experts == 0 and (activation == "swiglu" or activation == "situ")));
    DG_HOST_ASSERT(gated or intermediate_hidden % 256 == 0);

    // Parse MMA type
    const auto mma_kind = mma_type == "bf16xnvfp4" ? MmaKind::BF16 : parse_mma_kind(mma_type);
    const auto with_sf = is_mma_with_sf(mma_kind);
    const auto num_mma_elem_bits = get_element_bits(mma_kind);
    const auto sf_gran_k = get_mma_sf_gran_k(mma_kind);

    const auto num_experts_per_rank = num_experts / num_ranks;
    const auto num_active_topk = std::min(num_topk, num_experts_per_rank);
    const auto num_max_routed_tokens = num_max_tokens_per_rank * num_ranks * num_active_topk;

    // Shared
    const int shared_intermediate_hidden = intermediate_hidden * num_shared_experts;

    // Ring capacity: worst-case live pool blocks over all candidate BLOCK_M; mirrors the kernel assert.
    // TODO: we temporarily assume the SM count is consistent with the runtime value
    int num_ring_tokens = 0, num_sf_ring_tokens = 0;
    const auto num_sms = get_num_sms_for_mega_moe();
    for (const auto& block_m: layout::kCandidateBlockM) {
        const auto num_pool_blocks = ceil_div(num_max_routed_tokens, block_m) + num_experts_per_rank;
        // FP8 routed weights at BLOCK_M 128 run tokens on M with task groups on SM90
        // The capacity helper takes a gated intermediate width, i.e. half the L1 width
        const auto num_live_pool_blocks = sched::get_num_max_live_pool_blocks(
            num_pool_blocks, num_sms, hidden, gated ? intermediate_hidden : intermediate_hidden / 2,
            mma_type == "fp8xfp8" and block_m == 128 ? sched::kNumSM90TaskGroupMBlocks : 1,
            get_block_n_for_mega_moe(mma_type == "bf16xnvfp4", block_m, intermediate_hidden));
        num_ring_tokens = std::max(num_ring_tokens, num_live_pool_blocks * block_m);
    }
    num_ring_tokens = math::align(num_ring_tokens, layout::kLCMCandidateBlockM);
    if (with_sf) {
        for (auto block_m: layout::kCandidateBlockM)
            num_sf_ring_tokens = std::max(num_sf_ring_tokens, layout::get_num_sf_ring_tokens(num_ring_tokens, block_m));
    }

    // All buffers
    const auto mega_buffer = layout::MegaMoEBuffer(
        nullptr, hidden, intermediate_hidden,
        num_ranks, num_experts, num_max_tokens_per_rank,
        num_topk, num_ring_tokens, num_sf_ring_tokens, with_sf,
        num_shared_experts, with_post_expert_norm, num_mma_elem_bits, sf_gran_k, 0
    );

    // Check SF buffer requirements
    if (with_sf) {
        DG_HOST_ASSERT(hidden % 128 == 0 and intermediate_hidden % 128 == 0);
        DG_HOST_ASSERT(shared_intermediate_hidden % 128 == 0);
        DG_HOST_ASSERT(num_sf_ring_tokens % 4 == 0);
    }

    SymmBufferLayoutInfo layout_info;
    layout_info.num_bytes = mega_buffer.get_num_bytes();
    layout_info.input_token_base = reinterpret_cast<int64_t>(mega_buffer.input_token_buffer.base);
    layout_info.input_sf_base = reinterpret_cast<int64_t>(mega_buffer.input_sf_buffer.base);
    layout_info.input_topk_idx_base = reinterpret_cast<int64_t>(mega_buffer.input_topk_idx_buffer.base);
    layout_info.input_topk_weights_base = reinterpret_cast<int64_t>(mega_buffer.input_topk_weights_buffer.base);
    layout_info.shared_l1_sf_base = reinterpret_cast<int64_t>(mega_buffer.shared_l1_sf_buffer.base);
    layout_info.shared_l2_token_base = reinterpret_cast<int64_t>(mega_buffer.shared_l2_token_buffer.base);
    layout_info.shared_l2_sf_base = reinterpret_cast<int64_t>(mega_buffer.shared_l2_sf_buffer.base);
    layout_info.l1_token_base = reinterpret_cast<int64_t>(mega_buffer.l1_token_buffer.base);
    layout_info.l1_sf_base = reinterpret_cast<int64_t>(mega_buffer.l1_sf_buffer.base);
    layout_info.l2_token_base = reinterpret_cast<int64_t>(mega_buffer.l2_token_buffer.base);
    layout_info.l2_sf_base = reinterpret_cast<int64_t>(mega_buffer.l2_sf_buffer.base);
    layout_info.with_sf = with_sf;
    layout_info.num_max_tokens_per_rank = num_max_tokens_per_rank;
    layout_info.num_topk = num_topk;
    layout_info.hidden = hidden;
    layout_info.intermediate_hidden = intermediate_hidden;
    layout_info.num_shared_experts = num_shared_experts;
    layout_info.shared_intermediate_hidden = shared_intermediate_hidden;
    layout_info.num_ring_tokens = num_ring_tokens;
    layout_info.num_sf_ring_tokens = num_sf_ring_tokens;
    return layout_info;
}

// NOTES: SM90 activation SF are FP32 scales per 128 K; `x_sf` is K-major, while `l1_acts_sf` and `l2_acts_sf` are M-major
static SymmBufferSlice slice_sm90_symm_buffer(
    const torch::stable::Tensor& buffer, const SymmBufferLayoutInfo& layout_info) {
    const auto with_sf = layout_info.with_sf;
    const auto token_dtype = with_sf ? torch::headeronly::ScalarType::Float8_e4m3fn : torch::headeronly::ScalarType::BFloat16;
    const auto act_sf_dtype = torch::headeronly::ScalarType::Float;
    const int64_t hidden_sf_cols = layout_info.hidden / 128;
    const int64_t intermediate_sf_cols = layout_info.intermediate_hidden / 128;
    const int64_t num_max_shared_sf_tokens = layout::get_num_max_shared_sf_tokens(layout_info.num_max_tokens_per_rank);

    auto x = torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.input_token_base),
        {layout_info.num_max_tokens_per_rank, layout_info.hidden},
        buffer.device(), token_dtype);
    auto x_sf = with_sf ? torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.input_sf_base),
        {layout_info.num_max_tokens_per_rank, hidden_sf_cols},
        buffer.device(), act_sf_dtype) : torch::stable::Tensor();
    auto topk_idx = torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.input_topk_idx_base),
        {layout_info.num_max_tokens_per_rank, layout_info.num_topk},
        buffer.device(), torch::headeronly::ScalarType::Long);
    auto topk_weights = torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.input_topk_weights_base),
        {layout_info.num_max_tokens_per_rank, layout_info.num_topk},
        buffer.device(), torch::headeronly::ScalarType::Float);

    auto shared_l1_acts = x;
    auto shared_l1_acts_sf = (with_sf and layout_info.num_shared_experts > 0) ? torch::stable::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.shared_l1_sf_base),
        {num_max_shared_sf_tokens, layout_info.hidden / 128},
        {1, num_max_shared_sf_tokens},
        buffer.device(), act_sf_dtype) : torch::stable::Tensor();
    auto shared_l2_acts = layout_info.num_shared_experts > 0 ? torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.shared_l2_token_base),
        {layout_info.num_max_tokens_per_rank, layout_info.shared_intermediate_hidden},
        buffer.device(), token_dtype) : torch::stable::Tensor();
    auto shared_l2_acts_sf = (with_sf and layout_info.num_shared_experts > 0) ? torch::stable::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.shared_l2_sf_base),
        {num_max_shared_sf_tokens, layout_info.shared_intermediate_hidden / 128},
        {1, num_max_shared_sf_tokens},
        buffer.device(), act_sf_dtype) : torch::stable::Tensor();

    auto l1_acts = torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.l1_token_base),
        {layout_info.num_ring_tokens, layout_info.hidden},
        buffer.device(), token_dtype);
    auto l1_acts_sf = with_sf ? torch::stable::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.l1_sf_base),
        {layout_info.num_sf_ring_tokens, hidden_sf_cols},
        {1, layout_info.num_sf_ring_tokens},
        buffer.device(), act_sf_dtype) : torch::stable::Tensor();
    auto l2_acts = torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.l2_token_base),
        {layout_info.num_ring_tokens, layout_info.intermediate_hidden},
        buffer.device(), token_dtype);
    auto l2_acts_sf = with_sf ? torch::stable::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.l2_sf_base),
        {layout_info.num_sf_ring_tokens, intermediate_sf_cols},
        {1, layout_info.num_sf_ring_tokens},
        buffer.device(), act_sf_dtype) : torch::stable::Tensor();
    return std::make_tuple(x, x_sf, topk_idx, topk_weights,
                           shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                           l1_acts, l1_acts_sf, l2_acts, l2_acts_sf);
}

static void sm90_fp8_fp4_mega_moe_api(
    const torch::stable::Tensor& y,
    const std::tuple<torch::stable::Tensor, torch::stable::Tensor>& l1_weights_tuple,
    const std::tuple<torch::stable::Tensor, torch::stable::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::stable::Tensor, torch::stable::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::stable::Tensor, torch::stable::Tensor>>& shared_l2_weights_tuple_opt,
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
    const std::optional<int64_t>& num_tokens_for_block_m,
    const std::optional<torch::stable::Tensor>& post_expert_norm_scales_opt,
    const float& post_expert_norm_eps
) {
    const auto [l1_weights, l1_weights_sf] = l1_weights_tuple;
    const auto [l2_weights, l2_weights_sf] = l2_weights_tuple;

    // Config checks
    // NOTES: the recipe sets the activation SF granularity only, weight SF words are checked below
    const auto arch_major = jit->device.get_arch_major();
    DG_HOST_ASSERT(arch_major == 9);
    const auto num_tokens = static_cast<int>(y.size(0));
    const auto [rm, rn, rk] = recipe;
    DG_HOST_ASSERT(rm == 1 and rn == 1 and rk == 128);
    const bool situ = activation == "situ";
    DG_HOST_ASSERT(activation == "swiglu" or activation == "swiglustep" or situ or activation == "relu2");
    DG_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == shared_l2_weights_tuple_opt.has_value());
    const bool gated = activation != "relu2";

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
    if (not gated)
        DG_HOST_ASSERT(not activation_clamp_opt.has_value() and activation_alpha == 1.0f and activation_beta == 0.0f);

    // Tensor checks
    const auto [num_experts_per_rank, l1_shape_n, hidden] = check_weights_layout_3d(l1_weights);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] = check_weights_layout_3d(l2_weights);
    DG_HOST_ASSERT(is_localized(l1_weights) == is_localized(l2_weights));
    const auto weight_dtype = l1_weights.scalar_type();
    DG_HOST_ASSERT(weight_dtype == torch::headeronly::ScalarType::Float8_e4m3fn or weight_dtype == kPackedFP4);
    if (situ) {
        DG_HOST_ASSERT(weight_dtype == kPackedFP4);
        DG_HOST_ASSERT(activation_alpha > 0 and activation_beta >= 0);
    }
    DG_HOST_ASSERT(l2_weights.scalar_type() == weight_dtype);
    DG_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);
    DG_HOST_ASSERT(num_experts_per_rank == num_experts_per_rank_);
    DG_HOST_ASSERT(hidden == hidden_);
    DG_HOST_ASSERT(l1_shape_n == (gated ? 2 : 1) * intermediate_hidden);

    // Output: BF16
    DG_HOST_ASSERT(y.scalar_type() == torch::headeronly::ScalarType::BFloat16 and y.is_contiguous());
    DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(y.data_ptr()) % 16 == 0);

    // FP8 routed weights take FP32 128x128 block scales `[E, N / 128, K / 128]` for all FP8 weights of the call
    const bool routed_fp8 = weight_dtype == torch::headeronly::ScalarType::Float8_e4m3fn;

    // Check weight SF layout for UE8M0 packing (or block scales), MN-major, and TMA alignment
    constexpr int kGranMN = 1;
    const int gran_k = routed_fp8 ? 128 : 32, sf_mn_div = routed_fp8 ? 128 : 1;
    const auto sf_dtype = routed_fp8 ? torch::headeronly::ScalarType::Float : torch::headeronly::ScalarType::Int;
    check_sf_layout(l1_weights_sf, l1_shape_n / sf_mn_div, hidden, kGranMN, gran_k,
                    num_experts_per_rank, true, false, sf_dtype);
    check_sf_layout(l2_weights_sf, hidden / sf_mn_div, intermediate_hidden, kGranMN, gran_k,
                    num_experts_per_rank, true, false, sf_dtype);

    int num_shared_experts = 0, shared_intermediate_hidden = 0;
    torch::stable::Tensor shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf;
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
        DG_HOST_ASSERT(shared_l1_n == shared_intermediate_hidden * 2);
        DG_HOST_ASSERT(shared_l1_k == hidden);
        DG_HOST_ASSERT(shared_l2_n == hidden);
        DG_HOST_ASSERT(shared_l1_weights.scalar_type() == torch::headeronly::ScalarType::Float8_e4m3fn);
        DG_HOST_ASSERT(shared_l2_weights.scalar_type() == torch::headeronly::ScalarType::Float8_e4m3fn);
        check_sf_layout(shared_l1_weights_sf, shared_intermediate_hidden * 2 / sf_mn_div, hidden, kGranMN, gran_k,
                        std::nullopt, true, false, sf_dtype);
        check_sf_layout(shared_l2_weights_sf, hidden / sf_mn_div, shared_intermediate_hidden, kGranMN, gran_k,
                        std::nullopt, true, false, sf_dtype);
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
    const auto layout_info = build_sm90_symm_buffer_layout(
        num_ranks, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        weight_dtype == torch::headeronly::ScalarType::Float8_e4m3fn ? "fp8xfp8" : "fp8xfp4",
        activation, num_shared_experts, post_expert_norm_scales_opt.has_value()
    );
    DG_HOST_ASSERT(torch_compat::nbytes(sym_buffer) >= static_cast<size_t>(layout_info.num_bytes));
    DG_HOST_ASSERT(num_experts == num_experts_);

    const float* post_expert_norm_scales_ptr = nullptr;
    if (post_expert_norm_scales_opt.has_value()) {
        const auto& scales = post_expert_norm_scales_opt.value();
        DG_HOST_ASSERT(scales.scalar_type() == torch::headeronly::ScalarType::Float and scales.is_contiguous());
        DG_HOST_ASSERT(scales.dim() == 2 and scales.size(0) == num_experts_per_rank and scales.size(1) == hidden);
        DG_HOST_ASSERT(scales.is_cuda() and scales.get_device_index() == y.get_device_index());
        // The kernel loads the scales as `float4`
        DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(scales.data_ptr()) % 16 == 0);
        DG_HOST_ASSERT(std::isfinite(post_expert_norm_eps) and post_expert_norm_eps > 0);
        post_expert_norm_scales_ptr = scales.const_data_ptr<float>();
    }

    // Already registered tensors
    const auto [x, x_sf, topk_idx, topk_weights,
                shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                l1_acts, l1_acts_sf, l2_acts, l2_acts_sf] =
        slice_sm90_symm_buffer(sym_buffer, layout_info);

    const auto kernel_activation = not gated ? MegaMoEActivation::kReLU2 :
                                   situ ? MegaMoEActivation::kSiTU : MegaMoEActivation::kSwiGLU;
    // FP8 shared weights of FP4 kernels need one exponent per SF word, see `requantize_fp8_weights_for_sm90_mega_moe`
    sm90_fp8_fp4_mega_moe(y,
                          l1_acts, l1_acts_sf,
                          l2_acts, l2_acts_sf,
                          shared_l1_acts, shared_l1_acts_sf,
                          shared_l2_acts, shared_l2_acts_sf,
                          l1_weights, l2_weights,
                          l1_weights_sf, l2_weights_sf,
                          shared_l1_weights, shared_l2_weights,
                          shared_l1_weights_sf, shared_l2_weights_sf,
                          cumulative_local_expert_recv_stats,
                          sym_buffer_ptrs,
                          rank_idx, num_max_tokens_per_rank,
                          num_experts_per_rank,
                          num_shared_experts,
                          num_tokens, checked_int(num_tokens_for_block_m.value_or(num_tokens)), num_topk,
                          hidden, intermediate_hidden,
                          situ ? std::numeric_limits<float>::infinity() : activation_clamp,
                          activation == "swiglustep", activation_alpha, activation_beta, fast_math,
                          routed_fp8, kernel_activation,
                          std::nullopt, post_expert_norm_scales_ptr, post_expert_norm_eps);

    // Zero the entire symmetric buffer for debug mode
    // NOTES: caller must re-copy inputs into the buffer before each kernel call
    if (deep_jit::get_env<int>("DG_COMM_KERNEL_DEBUG"))
        torch_compat::zero_(sym_buffer);
}

static void bf16_nvfp4_mega_moe(
    const torch::stable::Tensor& y,
    const std::tuple<torch::stable::Tensor, torch::stable::Tensor>& l1_weights_tuple,
    const std::tuple<torch::stable::Tensor, torch::stable::Tensor>& l2_weights_tuple,
    const torch::stable::Tensor& l1_global_scales,
    const torch::stable::Tensor& l2_global_scales,
    const std::optional<torch::stable::Tensor>& cumulative_local_expert_recv_stats,
    const torch::stable::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const std::string& activation,
    const float& activation_alpha,
    const float& activation_beta,
    const std::optional<int64_t>& num_tokens_for_block_m
) {
    const auto [l1_weights, l1_weights_sf] = l1_weights_tuple;
    const auto [l2_weights, l2_weights_sf] = l2_weights_tuple;
    const auto num_tokens = static_cast<int>(y.size(0));
    const auto block_m_num_tokens = checked_int(num_tokens_for_block_m.value_or(num_tokens));
    DG_HOST_ASSERT(jit->device.get_arch_major() == 9);
    DG_HOST_ASSERT(activation == "swiglu" or activation == "situ");
    DG_HOST_ASSERT(std::isfinite(activation_alpha) and std::isfinite(activation_beta));
    if (activation == "situ")
        DG_HOST_ASSERT(activation_alpha > 0 and activation_beta >= 0);

    // Tensor checks
    const auto [num_experts_per_rank, intermediate_hidden_2, hidden] = check_weights_layout_3d(l1_weights);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] = check_weights_layout_3d(l2_weights);
    DG_HOST_ASSERT(l1_weights.scalar_type() == kPackedFP4 and l2_weights.scalar_type() == kPackedFP4);
    DG_HOST_ASSERT(not is_localized(l1_weights) and not is_localized(l2_weights));
    DG_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);
    DG_HOST_ASSERT(0 <= block_m_num_tokens and block_m_num_tokens <= num_max_tokens_per_rank);
    DG_HOST_ASSERT(num_experts_per_rank == num_experts_per_rank_);
    DG_HOST_ASSERT(hidden == hidden_);
    DG_HOST_ASSERT(intermediate_hidden_2 == 2 * intermediate_hidden);
    DG_HOST_ASSERT(y.scalar_type() == torch::headeronly::ScalarType::BFloat16 and y.is_contiguous());
    DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(y.data_ptr()) % 16 == 0);
    const auto check_sf = [&](const torch::stable::Tensor& sf, const int& shape_n, const int& shape_k) {
        DG_HOST_ASSERT(sf.scalar_type() == torch::headeronly::ScalarType::Int and sf.is_contiguous());
        DG_HOST_ASSERT(sf.numel() == static_cast<int64_t>(num_experts_per_rank) * (shape_k / 128) * shape_n * 2);
    };
    check_sf(l1_weights_sf, intermediate_hidden * 2, hidden);
    check_sf(l2_weights_sf, hidden, intermediate_hidden);
    for (const auto& global_scales: {l1_global_scales, l2_global_scales}) {
        DG_HOST_ASSERT(global_scales.scalar_type() == torch::headeronly::ScalarType::Float and global_scales.is_contiguous());
        DG_HOST_ASSERT(global_scales.dim() == 1 and global_scales.size(0) == num_experts_per_rank);
    }
    if (cumulative_local_expert_recv_stats.has_value()) {
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::headeronly::ScalarType::Int);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
    }

    // Check buffer bytes
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto layout_info = build_sm90_symm_buffer_layout(
        num_ranks, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        "bf16xnvfp4", activation);
    DG_HOST_ASSERT(torch_compat::nbytes(sym_buffer) >= static_cast<size_t>(layout_info.num_bytes));
    DG_HOST_ASSERT(num_experts == num_experts_per_rank * num_ranks);

    // Already registered tensors
    const auto [x, x_sf, topk_idx, topk_weights,
                shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                l1_acts, l1_acts_sf, l2_acts, l2_acts_sf] =
        slice_sm90_symm_buffer(sym_buffer, layout_info);

    const auto none = torch::stable::Tensor();
    sm90_fp8_fp4_mega_moe(y,
                          l1_acts, l1_acts_sf,
                          l2_acts, l2_acts_sf,
                          none, none, none, none,
                          l1_weights, l2_weights,
                          l1_weights_sf, l2_weights_sf,
                          none, none, none, none,
                          cumulative_local_expert_recv_stats,
                          sym_buffer_ptrs,
                          rank_idx, num_max_tokens_per_rank,
                          num_experts_per_rank,
                          0,
                          num_tokens, block_m_num_tokens, num_topk,
                          hidden, intermediate_hidden,
                          std::numeric_limits<float>::infinity(), false, activation_alpha, activation_beta, false,
                          false,
                          activation == "situ" ? MegaMoEActivation::kSiTU : MegaMoEActivation::kSwiGLU,
                          std::make_pair(l1_global_scales, l2_global_scales));

    // Zero the entire symmetric buffer for debug mode
    // NOTES: caller must re-copy inputs into the buffer before each kernel call
    if (deep_jit::get_env<int>("DG_COMM_KERNEL_DEBUG"))
        torch_compat::zero_(sym_buffer);
}

} // namespace deep_gemm::mega_moe::sm90

namespace deep_gemm::torch_registration {

static int64_t get_token_alignment_for_sm90_mega_moe() {
    return mega_moe::sm90::get_token_alignment_for_sm90_mega_moe();
}

static int64_t get_block_m_for_sm90_mega_moe(
    const int64_t& num_ranks, const int64_t& num_experts,
    const int64_t& num_max_tokens_per_rank, const int64_t& num_tokens, const int64_t& num_topk,
    const std::string& mma_type) {
    return mega_moe::sm90::get_block_m_for_sm90_mega_moe(
        mega_moe::sm90::checked_int(num_ranks), mega_moe::sm90::checked_int(num_experts),
        mega_moe::sm90::checked_int(num_max_tokens_per_rank), mega_moe::sm90::checked_int(num_tokens),
        mega_moe::sm90::checked_int(num_topk), mma_type);
}

static std::tuple<int64_t, std::vector<int64_t>> get_symm_buffer_size_for_sm90_mega_moe(
    int64_t num_ranks, int64_t num_experts, int64_t num_max_tokens_per_rank,
    int64_t num_topk, int64_t hidden, int64_t intermediate_hidden,
    const std::string& mma_type, const std::string& activation, int64_t num_shared_experts, bool with_post_expert_norm) {
    const auto layout_info = mega_moe::sm90::build_sm90_symm_buffer_layout(
        mega_moe::sm90::checked_int(num_ranks), mega_moe::sm90::checked_int(num_experts),
        mega_moe::sm90::checked_int(num_max_tokens_per_rank), mega_moe::sm90::checked_int(num_topk),
        mega_moe::sm90::checked_int(hidden), mega_moe::sm90::checked_int(intermediate_hidden),
        mma_type, activation, mega_moe::sm90::checked_int(num_shared_experts), with_post_expert_norm);
    return std::make_tuple(layout_info.num_bytes, layout_info.to_int_list());
}

static mega_moe::sm90::SymmBufferSlice _slice_symm_buffer_for_sm90_mega_moe(
    const torch::stable::Tensor& buffer, const std::vector<int64_t>& layout_info) {
    return mega_moe::sm90::slice_sm90_symm_buffer(
        buffer, mega_moe::sm90::SymmBufferLayoutInfo::from_int_list(layout_info));
}

static void sm90_fp8_fp4_mega_moe(
    const torch::stable::Tensor& y,
    const torch::stable::Tensor& l1_weights, const torch::stable::Tensor& l1_weights_sf,
    const torch::stable::Tensor& l2_weights, const torch::stable::Tensor& l2_weights_sf,
    const std::optional<torch::stable::Tensor>& shared_l1_weights, const std::optional<torch::stable::Tensor>& shared_l1_weights_sf,
    const std::optional<torch::stable::Tensor>& shared_l2_weights, const std::optional<torch::stable::Tensor>& shared_l2_weights_sf,
    const std::optional<torch::stable::Tensor>& cumulative_local_expert_recv_stats,
    const torch::stable::Tensor& sym_buffer, const std::vector<int64_t>& sym_buffer_ptrs, const int64_t& rank_idx,
    const int64_t& num_max_tokens_per_rank,
    const int64_t& num_experts, const int64_t& num_topk,
    const std::vector<int64_t>& recipe,
    const std::string& activation,
    const std::optional<double>& activation_clamp_opt,
    const bool& fast_math,
    const double& activation_alpha,
    const double& activation_beta,
    const std::optional<int64_t>& num_tokens_for_block_m,
    const std::optional<torch::stable::Tensor>& post_expert_norm_scales,
    const double& post_expert_norm_eps) {
    DG_HOST_ASSERT(recipe.size() == 3);
    mega_moe::sm90::sm90_fp8_fp4_mega_moe_api(
        y, {l1_weights, l1_weights_sf}, {l2_weights, l2_weights_sf},
        make_optional_tensor_pair(shared_l1_weights, shared_l1_weights_sf),
        make_optional_tensor_pair(shared_l2_weights, shared_l2_weights_sf),
        cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs,
        mega_moe::sm90::checked_int(rank_idx), mega_moe::sm90::checked_int(num_max_tokens_per_rank),
        mega_moe::sm90::checked_int(num_experts), mega_moe::sm90::checked_int(num_topk),
        {mega_moe::sm90::checked_int(recipe[0]), mega_moe::sm90::checked_int(recipe[1]),
         mega_moe::sm90::checked_int(recipe[2])},
        activation, to_optional_float(activation_clamp_opt), fast_math,
        static_cast<float>(activation_alpha), static_cast<float>(activation_beta), num_tokens_for_block_m,
        post_expert_norm_scales, static_cast<float>(post_expert_norm_eps));
}

static void bf16_nvfp4_mega_moe(
    const torch::stable::Tensor& y,
    const torch::stable::Tensor& l1_weights,
    const torch::stable::Tensor& l1_weights_sf,
    const torch::stable::Tensor& l2_weights,
    const torch::stable::Tensor& l2_weights_sf,
    const torch::stable::Tensor& l1_global_scales,
    const torch::stable::Tensor& l2_global_scales,
    const std::optional<torch::stable::Tensor>& cumulative_local_expert_recv_stats,
    const torch::stable::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int64_t& rank_idx,
    const int64_t& num_max_tokens_per_rank,
    const int64_t& num_experts,
    const int64_t& num_topk,
    const std::string& activation,
    const double& activation_alpha,
    const double& activation_beta,
    const std::optional<int64_t>& num_tokens_for_block_m) {
    mega_moe::sm90::bf16_nvfp4_mega_moe(
        y, {l1_weights, l1_weights_sf}, {l2_weights, l2_weights_sf}, l1_global_scales, l2_global_scales,
        cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs,
        mega_moe::sm90::checked_int(rank_idx), mega_moe::sm90::checked_int(num_max_tokens_per_rank),
        mega_moe::sm90::checked_int(num_experts), mega_moe::sm90::checked_int(num_topk), activation,
        static_cast<float>(activation_alpha), static_cast<float>(activation_beta), num_tokens_for_block_m);
}

} // namespace deep_gemm::torch_registration

STABLE_TORCH_LIBRARY_FRAGMENT(deep_gemm, m) {
    m.def("get_token_alignment_for_sm90_mega_moe() -> int");
    m.def("get_block_m_for_sm90_mega_moe(int num_ranks, int num_experts, int num_max_tokens_per_rank, int num_tokens, int num_topk, str mma_type) -> int");
    m.def("get_symm_buffer_size_for_sm90_mega_moe(int num_ranks, int num_experts, int num_max_tokens_per_rank, int num_topk, int hidden, int intermediate_hidden, str mma_type, str activation, int num_shared_experts, bool with_post_expert_norm=False) -> (int, int[])");
    m.def("_slice_symm_buffer_for_sm90_mega_moe(Tensor(a) buffer, int[] layout_info) -> (Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a))");
    m.def("bf16_nvfp4_mega_moe(Tensor(a!) y, Tensor l1_weights, Tensor l1_weights_sf, Tensor l2_weights, Tensor l2_weights_sf, Tensor l1_global_scales, Tensor l2_global_scales, Tensor(b!)? cumulative_local_expert_recv_stats, Tensor(c!) sym_buffer, int[] sym_buffer_ptrs, int rank_idx, int num_max_tokens_per_rank, int num_experts, int num_topk, str activation, float activation_alpha, float activation_beta, int? num_tokens_for_block_m) -> ()");
    m.def("sm90_fp8_fp4_mega_moe(Tensor(a!) y, Tensor l1_weights, Tensor l1_weights_sf, Tensor l2_weights, Tensor l2_weights_sf, Tensor? shared_l1_weights, Tensor? shared_l1_weights_sf, Tensor? shared_l2_weights, Tensor? shared_l2_weights_sf, Tensor(b!)? cumulative_local_expert_recv_stats, Tensor(c!) sym_buffer, int[] sym_buffer_ptrs, int rank_idx, int num_max_tokens_per_rank, int num_experts, int num_topk, int[3] recipe, str activation, float? activation_clamp_opt, bool fast_math, float activation_alpha, float activation_beta, int? num_tokens_for_block_m, Tensor? post_expert_norm_scales=None, float post_expert_norm_eps=0.0) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(deep_gemm, CompositeExplicitAutograd, m) {
    m.impl("get_token_alignment_for_sm90_mega_moe", TORCH_BOX(&deep_gemm::torch_registration::get_token_alignment_for_sm90_mega_moe));
    m.impl("get_block_m_for_sm90_mega_moe", TORCH_BOX(&deep_gemm::torch_registration::get_block_m_for_sm90_mega_moe));
    m.impl("get_symm_buffer_size_for_sm90_mega_moe", TORCH_BOX(&deep_gemm::torch_registration::get_symm_buffer_size_for_sm90_mega_moe));
}

STABLE_TORCH_LIBRARY_IMPL(deep_gemm, CUDA, m) {
    m.impl("_slice_symm_buffer_for_sm90_mega_moe", TORCH_BOX(&deep_gemm::torch_registration::_slice_symm_buffer_for_sm90_mega_moe));
    m.impl("bf16_nvfp4_mega_moe", TORCH_BOX(&deep_gemm::torch_registration::bf16_nvfp4_mega_moe));
    m.impl("sm90_fp8_fp4_mega_moe", TORCH_BOX(&deep_gemm::torch_registration::sm90_fp8_fp4_mega_moe));
}
