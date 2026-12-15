#pragma once

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include "../utils/torch_compat.hpp"
#include "../torch_library_utils.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <tuple>

#include <deep_gemm/common/types.cuh>
#include <deep_gemm/scheduler/mega_moe/inference.cuh>

#include "../runtime/runtime.hpp"
#include "../jit_kernels/impls/sm100_bf16_mega_moe_inference.hpp"
#include "../jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp"
#include "locality_domain.hpp"

namespace deep_gemm::mega_moe::inference {

static int checked_int(const int64_t value) {
    // Preserve pybind behavior by rejecting values that do not fit exactly in a C++ int.
    DG_HOST_ASSERT(value >= std::numeric_limits<int>::min());
    DG_HOST_ASSERT(value <= std::numeric_limits<int>::max());
    return static_cast<int>(value);
}

static int get_token_alignment_for_mega_moe_inference() {
    return layout::inference::kLCMCandidateBlockM;
}

static int get_block_m_for_mega_moe_inference(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const std::string& mma_type) {
    DG_HOST_ASSERT(num_tokens >= 0);
    const auto mma_kind = parse_mma_kind(mma_type);
    const auto [cluster_size, block_m, store_block_m, block_k, num_epilogue_threads] =
        get_block_config_for_mega_moe_inference(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens, mma_kind);
    return block_m;
}

// NOTES: the stable ABI cannot return a slicing closure, so the buffer views' offsets and shapes are flattened into
// an `int[]` that `_slice_symm_buffer_for_mega_moe_inference` turns into the views
struct SymmBufferLayoutInfo {
    int64_t num_bytes = 0;
    int64_t input_token_base = 0;
    int64_t shared_l1_token_base = 0;
    int64_t input_sf_base = 0;
    int64_t input_topk_idx_base = 0;
    int64_t input_topk_weights_base = 0;
    int64_t shared_l1_sf_base = 0;
    int64_t shared_l2_token_base = 0;
    int64_t shared_l2_sf_base = 0;
    int64_t l1_token_base = 0;
    int64_t l1_sf_base = 0;
    int64_t l2_token_base = 0;
    int64_t l2_sf_base = 0;
    bool with_sf = false;
    int num_max_tokens_per_rank = 0;
    int num_topk = 0;
    int hidden = 0;
    int intermediate_hidden = 0;
    int num_shared_experts = 0;
    int shared_intermediate_hidden = 0;
    int num_ring_tokens = 0;
    int num_sf_ring_tokens = 0;
    // Latent-MoE (cross-width) shared experts read their own input width.
    int shared_hidden_size = 0;

    std::vector<int64_t> to_int_list() const {
        return {
            num_bytes, input_token_base, shared_l1_token_base, input_sf_base,
            input_topk_idx_base, input_topk_weights_base,
            shared_l1_sf_base, shared_l2_token_base, shared_l2_sf_base,
            l1_token_base, l1_sf_base, l2_token_base, l2_sf_base,
            static_cast<int64_t>(with_sf),
            num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden, num_shared_experts, shared_intermediate_hidden,
            num_ring_tokens, num_sf_ring_tokens, shared_hidden_size,
        };
    }

    static SymmBufferLayoutInfo from_int_list(const std::vector<int64_t>& values) {
        DG_HOST_ASSERT(static_cast<int64_t>(values.size()) == 23);
        SymmBufferLayoutInfo info;
        info.num_bytes = values[0];
        info.input_token_base = values[1];
        info.shared_l1_token_base = values[2];
        info.input_sf_base = values[3];
        info.input_topk_idx_base = values[4];
        info.input_topk_weights_base = values[5];
        info.shared_l1_sf_base = values[6];
        info.shared_l2_token_base = values[7];
        info.shared_l2_sf_base = values[8];
        info.l1_token_base = values[9];
        info.l1_sf_base = values[10];
        info.l2_token_base = values[11];
        info.l2_sf_base = values[12];
        info.with_sf = values[13] != 0;
        info.num_max_tokens_per_rank = checked_int(values[14]);
        info.num_topk = checked_int(values[15]);
        info.hidden = checked_int(values[16]);
        info.intermediate_hidden = checked_int(values[17]);
        info.num_shared_experts = checked_int(values[18]);
        info.shared_intermediate_hidden = checked_int(values[19]);
        info.num_ring_tokens = checked_int(values[20]);
        info.num_sf_ring_tokens = checked_int(values[21]);
        info.shared_hidden_size = checked_int(values[22]);
        return info;
    }
};

using SymmBufferSlice = std::tuple<torch::stable::Tensor, torch::stable::Tensor, torch::stable::Tensor, torch::stable::Tensor,
                                   torch::stable::Tensor, torch::stable::Tensor, torch::stable::Tensor, torch::stable::Tensor,
                                   torch::stable::Tensor, torch::stable::Tensor, torch::stable::Tensor, torch::stable::Tensor>;

static SymmBufferLayoutInfo build_symm_buffer_layout(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    const int& num_shared_experts = 0,
    const int& shared_hidden_size = 0) {
    DG_HOST_ASSERT(num_ranks > 0 and num_ranks <= layout::kNumMaxRanks);
    DG_HOST_ASSERT(num_experts > 0 and num_experts <= layout::inference::MegaMoESignals::kNumMaxExperts);
    DG_HOST_ASSERT(num_experts % num_ranks == 0);
    DG_HOST_ASSERT(num_experts / num_ranks <= layout::inference::MegaMoESignals::kNumMaxExpertsPerRank);
    DG_HOST_ASSERT(num_max_tokens_per_rank >= 0 and num_max_tokens_per_rank <=
                   layout::inference::MegaMoESignals::kNumMaxSharedL2Blocks * layout::inference::kMinCandidateBlockM);
    DG_HOST_ASSERT(num_topk >= 0 and num_topk <= num_experts);
    DG_HOST_ASSERT(activation == "swiglu" or activation == "swiglustep" or activation == "situ");
    DG_HOST_ASSERT(num_shared_experts >= 0);
    DG_HOST_ASSERT(intermediate_hidden > 0 and
                   num_shared_experts <= std::numeric_limits<int>::max() / intermediate_hidden);
    DG_HOST_ASSERT(hidden > 0 and hidden <= std::numeric_limits<int>::max() / 2);
    DG_HOST_ASSERT(shared_hidden_size >= 0 and shared_hidden_size % 256 == 0);

    // Ring capacity: worst-case live pool blocks over all candidate BLOCK_M; mirrors the kernel assert.
    // TODO: we temporarily assume the SM count is consistent with the runtime value
    const auto num_sms = get_num_sms_for_mega_moe_inference();
    const auto num_experts_per_rank = num_experts / num_ranks;
    const auto num_active_topk = std::min(num_topk, num_experts_per_rank);
    const auto num_max_routed_tokens = num_max_tokens_per_rank * num_ranks * num_active_topk;

    // Shared
    const int shared_intermediate_hidden = intermediate_hidden * num_shared_experts;

    // Iterate all block candidates to get the maximum ring size
    int num_ring_tokens = 0;
    for (const auto& block_m: layout::inference::kCandidateBlockM) {
        const auto num_pool_blocks = ceil_div(num_max_routed_tokens, block_m) + num_experts_per_rank;
        const auto num_live_pool_blocks = mega_moe::inference::get_num_max_live_pool_blocks(
            num_pool_blocks, num_sms, hidden, intermediate_hidden);
        num_ring_tokens = std::max(num_ring_tokens, num_live_pool_blocks * block_m);
    }
    num_ring_tokens = math::align(num_ring_tokens, layout::inference::kLCMCandidateBlockM);

    // Parse MMA type
    const auto mma_kind = parse_mma_kind(mma_type);
    const auto with_sf = is_mma_with_sf(mma_kind);

    // A batch must not wait on its own unpublished tokens; cover the complete pool when batching.
    if (std::get<1>(get_pull_config(hidden * get_num_mma_elem_bytes(mma_kind))) > 1) {
        num_ring_tokens = std::max(num_ring_tokens, layout::inference::get_num_max_pool_tokens(
            num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank));
    }

    // Reject unsupported capacity before the SF expansion multiplies the ring size.
    DG_HOST_ASSERT(num_ring_tokens <=
                   layout::inference::MegaMoESignals::kNumMaxRingBlocks * layout::inference::kMinCandidateBlockM);

    // Compute num_sf_ring_tokens (max across all candidate block sizes)
    int num_sf_ring_tokens = 0;
    if (with_sf) {
        for (auto block_m: layout::inference::kCandidateBlockM) {
            num_sf_ring_tokens = std::max(
                num_sf_ring_tokens,
                layout::inference::get_num_sf_ring_tokens(num_ring_tokens, block_m));
        }
    }

    // All buffers
    const auto mega_buffer = layout::inference::MegaMoEBuffer(
        nullptr, hidden, intermediate_hidden,
        num_ranks, num_experts, num_max_tokens_per_rank,
        num_topk, num_ring_tokens, num_sf_ring_tokens, with_sf,
        num_shared_experts, shared_hidden_size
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
    layout_info.shared_l1_token_base = reinterpret_cast<int64_t>(mega_buffer.shared_l1_token_buffer.base);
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
    layout_info.shared_hidden_size = shared_hidden_size;
    return layout_info;
}

static std::tuple<int64_t, std::vector<int64_t>> get_symm_buffer_size_for_mega_moe_inference(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    const int& num_shared_experts = 0,
    const int& shared_hidden_size = 0) {
    const auto layout_info = build_symm_buffer_layout(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, mma_type, activation, num_shared_experts, shared_hidden_size);
    return std::make_tuple(layout_info.num_bytes, layout_info.to_int_list());
}

// Slice function: creates tensor views from the raw buffer.
// NOTES: `x_sf` is K-major, while `l1_acts_sf` and `l2_acts_sf` are M-major
static SymmBufferSlice slice_symm_buffer_from_layout(
    const torch::stable::Tensor& buffer, const SymmBufferLayoutInfo& layout_info) {
    const auto with_sf = layout_info.with_sf;
    const auto token_dtype = with_sf ? torch::headeronly::ScalarType::Float8_e4m3fn : torch::headeronly::ScalarType::BFloat16;
    const auto num_max_tokens_per_rank = static_cast<int64_t>(layout_info.num_max_tokens_per_rank);
    const auto hidden = static_cast<int64_t>(layout_info.hidden);
    const auto intermediate_hidden = static_cast<int64_t>(layout_info.intermediate_hidden);
    const auto shared_intermediate_hidden = static_cast<int64_t>(layout_info.shared_intermediate_hidden);
    const auto num_shared_experts = layout_info.num_shared_experts;
    const auto num_ring_tokens = static_cast<int64_t>(layout_info.num_ring_tokens);
    const auto num_sf_ring_tokens = static_cast<int64_t>(layout_info.num_sf_ring_tokens);
    const auto num_max_shared_sf_tokens = static_cast<int64_t>(
        layout::inference::get_num_max_shared_sf_tokens(layout_info.num_max_tokens_per_rank));

    auto x = torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.input_token_base),
        {num_max_tokens_per_rank, hidden},
        buffer.device(), token_dtype);
    auto x_sf = with_sf ? torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.input_sf_base),
        {num_max_tokens_per_rank, hidden / 128},
        buffer.device(), torch::headeronly::ScalarType::Int) : torch::stable::Tensor();
    auto topk_idx = torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.input_topk_idx_base),
        {num_max_tokens_per_rank, layout_info.num_topk},
        buffer.device(), torch::headeronly::ScalarType::Long);
    auto topk_weights = torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.input_topk_weights_base),
        {num_max_tokens_per_rank, layout_info.num_topk},
        buffer.device(), torch::headeronly::ScalarType::Float);

    // NOTES: a cross-width shared expert stages its own (wider) activations in
    // `shared_l1_token_buffer`, so its view does not alias `x`
    const auto shared_hidden = static_cast<int64_t>(
        layout_info.shared_hidden_size > 0 ? layout_info.shared_hidden_size : layout_info.hidden);
    auto shared_l1_acts = (num_shared_experts > 0 and layout_info.shared_hidden_size > 0) ? torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.shared_l1_token_base),
        {num_max_tokens_per_rank, shared_hidden},
        buffer.device(), token_dtype) : x;
    auto shared_l1_acts_sf = (with_sf and num_shared_experts > 0) ? torch::stable::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.shared_l1_sf_base),
        {num_max_shared_sf_tokens, shared_hidden / 128},
        {1, num_max_shared_sf_tokens},
        buffer.device(), torch::headeronly::ScalarType::Int) : torch::stable::Tensor();
    auto shared_l2_acts = num_shared_experts > 0 ? torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.shared_l2_token_base),
        {num_max_tokens_per_rank, shared_intermediate_hidden},
        buffer.device(), token_dtype) : torch::stable::Tensor();
    auto shared_l2_acts_sf = (with_sf and num_shared_experts > 0) ? torch::stable::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.shared_l2_sf_base),
        {num_max_shared_sf_tokens, shared_intermediate_hidden / 128},
        {1, num_max_shared_sf_tokens},
        buffer.device(), torch::headeronly::ScalarType::Int) : torch::stable::Tensor();

    auto l1_acts = torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.l1_token_base),
        {num_ring_tokens, hidden},
        buffer.device(), token_dtype);
    auto l1_acts_sf = with_sf ? torch::stable::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.l1_sf_base),
        {num_sf_ring_tokens, hidden / 128},
        {1, num_sf_ring_tokens},
        buffer.device(), torch::headeronly::ScalarType::Int) : torch::stable::Tensor();
    auto l2_acts = torch_compat::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.l2_token_base),
        {num_ring_tokens, intermediate_hidden},
        buffer.device(), token_dtype);
    auto l2_acts_sf = with_sf ? torch::stable::from_blob(
        math::advance_ptr(buffer.mutable_data_ptr(), layout_info.l2_sf_base),
        {num_sf_ring_tokens, intermediate_hidden / 128},
        {1, num_sf_ring_tokens},
        buffer.device(), torch::headeronly::ScalarType::Int) : torch::stable::Tensor();
    return std::make_tuple(x, x_sf, topk_idx, topk_weights,
                           shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                           l1_acts, l1_acts_sf, l2_acts, l2_acts_sf);
}

static void fp8_fp4_mega_moe_inference(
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
    const std::optional<torch::stable::Tensor>& rms_weights,
    const std::optional<float>& rms_eps,
    const float& activation_alpha,
    const float& activation_beta,
    const std::optional<int>& num_tokens_for_block_m
) {
    const auto [l1_weights, l1_weights_sf] = l1_weights_tuple;
    const auto [l2_weights, l2_weights_sf] = l2_weights_tuple;

    // Config checks
    const auto num_tokens = static_cast<int>(y.size(0));
    // One count on all ranks (e.g. the mean tokens per rank) picks the tiles: every rank receives the others' tokens
    const auto block_m_num_tokens = num_tokens_for_block_m.value_or(num_tokens);
    DG_HOST_ASSERT(0 <= block_m_num_tokens and block_m_num_tokens <= num_max_tokens_per_rank);
    const auto [rm, rn, rk] = recipe;
    DG_HOST_ASSERT(rm == 1 and rn == 1 and rk == 32);
    DG_HOST_ASSERT(activation == "swiglu" or activation == "swiglustep" or activation == "situ");
    DG_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == shared_l2_weights_tuple_opt.has_value());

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

    // Tensor checks
    const auto arch_major = jit->device.get_arch_major();
    const auto [num_experts_per_rank, intermediate_hidden_2, hidden] = check_weights_layout_3d(l1_weights);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] = check_weights_layout_3d(l2_weights);
    DG_HOST_ASSERT(is_localized(l1_weights) == is_localized(l2_weights));
    const auto weight_dtype = l1_weights.scalar_type();
    DG_HOST_ASSERT(weight_dtype == torch::headeronly::ScalarType::Float8_e4m3fn or weight_dtype == kPackedFP4);
    DG_HOST_ASSERT(l2_weights.scalar_type() == weight_dtype);
    DG_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);
    DG_HOST_ASSERT(num_experts_per_rank == num_experts_per_rank_);
    DG_HOST_ASSERT(hidden == hidden_);
    DG_HOST_ASSERT(intermediate_hidden_2 == 2 * intermediate_hidden);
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
    constexpr int kGranMN = 1, kGranK = 32;
    check_sf_layout(l1_weights_sf, intermediate_hidden * 2, hidden, kGranMN, kGranK,
                    num_experts_per_rank, true, false, torch::headeronly::ScalarType::Int);
    check_sf_layout(l2_weights_sf, hidden, intermediate_hidden, kGranMN, kGranK,
                    num_experts_per_rank, true, false, torch::headeronly::ScalarType::Int);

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
        check_sf_layout(shared_l1_weights_sf, shared_intermediate_hidden * 2, hidden, kGranMN, kGranK,
                        std::nullopt, true, false, torch::headeronly::ScalarType::Int);
        check_sf_layout(shared_l2_weights_sf, hidden, shared_intermediate_hidden, kGranMN, kGranK,
                        std::nullopt, true, false, torch::headeronly::ScalarType::Int);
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
    const auto layout_info = build_symm_buffer_layout(
        num_ranks, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        weight_dtype == torch::headeronly::ScalarType::Float8_e4m3fn ? "fp8xfp8" : "fp8xfp4",
        activation, num_shared_experts
    );
    DG_HOST_ASSERT(torch_compat::nbytes(sym_buffer) >= static_cast<size_t>(layout_info.num_bytes));
    DG_HOST_ASSERT(num_experts == num_experts_);

    // Already registered tensors
    const auto [x, x_sf, topk_idx, topk_weights,
                shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                l1_acts, l1_acts_sf, l2_acts, l2_acts_sf] =
        slice_symm_buffer_from_layout(sym_buffer, layout_info);

    // Dispatch into different architectures
    if (arch_major == 10) {
        sm100_fp8_fp4_mega_moe_inference(
            y,
            l1_acts, l1_acts_sf,
            l2_acts, l2_acts_sf,
            shared_l1_acts, shared_l1_acts_sf,
            shared_l2_acts, shared_l2_acts_sf,
            l1_weights, l2_weights,
            l1_weights_sf, l2_weights_sf,
            shared_l1_weights, shared_l2_weights,
            shared_l1_weights_sf, shared_l2_weights_sf,
            locality_domain::get_balanced_sm_locality_domains(),
            cumulative_local_expert_recv_stats,
            sym_buffer_ptrs,
            rank_idx, num_max_tokens_per_rank,
            num_experts_per_rank,
            num_shared_experts,
            num_tokens, block_m_num_tokens, num_topk,
            hidden, intermediate_hidden,
            activation, activation_clamp, activation_alpha, activation_beta,
            fast_math, rms_weights, rms_eps.value_or(0.0f)
        );
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }

    // Zero the entire symmetric buffer for debug mode
    // NOTES: caller must re-copy inputs into the buffer before each kernel call
    if (deep_jit::get_env<int>("DG_COMM_KERNEL_DEBUG"))
        torch_compat::zero_(sym_buffer);
}

static void bf16_mega_moe_inference(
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
    const std::optional<int>& num_tokens_for_block_m
) {
    // Config checks
    const auto num_tokens = static_cast<int>(y.size(0));
    // One count on all ranks (e.g. the mean tokens per rank) picks the tiles: every rank receives the others' tokens
    const auto block_m_num_tokens = num_tokens_for_block_m.value_or(num_tokens);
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
    const auto [num_experts_per_rank, intermediate_hidden_2, hidden] = check_weights_layout_3d(l1_weights);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] = check_weights_layout_3d(l2_weights);
    DG_HOST_ASSERT(is_localized(l1_weights) == is_localized(l2_weights));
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

    // Check buffer bytes
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts_ = num_experts_per_rank * num_ranks;
    const auto layout_info = build_symm_buffer_layout(
        num_ranks, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        "bf16xbf16", activation, num_shared_experts
    );
    DG_HOST_ASSERT(torch_compat::nbytes(sym_buffer) >= static_cast<size_t>(layout_info.num_bytes));
    DG_HOST_ASSERT(num_experts == num_experts_);

    // Already registered tensors
    const auto [x, _x_sf, topk_idx, topk_weights,
                shared_l1_acts, _shared_l1_acts_sf, shared_l2_acts, _shared_l2_acts_sf,
                l1_acts, _l1_acts_sf, l2_acts, _l2_acts_sf] =
        slice_symm_buffer_from_layout(sym_buffer, layout_info);

    // Dispatch into different architectures
    if (arch_major == 10) {
        sm100_bf16_mega_moe_inference(
            y,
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
            fast_math
        );
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }

    // Zero the entire symmetric buffer for debug mode
    // NOTES: caller must re-copy inputs into the buffer before each kernel call
    if (deep_jit::get_env<int>("DG_COMM_KERNEL_DEBUG"))
        torch_compat::zero_(sym_buffer);
}

} // namespace deep_gemm::mega_moe::inference

// Stable-ABI registration: `int` arguments arrive as `int64_t`, floats as `double`, and tuple arguments as tensors
namespace deep_gemm::torch_registration {

static std::optional<std::tuple<torch::stable::Tensor, torch::stable::Tensor>> make_optional_tensor_pair(
    const std::optional<torch::stable::Tensor>& value,
    const std::optional<torch::stable::Tensor>& scale_factor) {
    // Preserve pybind behavior: an optional tensor tuple must contain both tensors or neither.
    DG_HOST_ASSERT(value.has_value() == scale_factor.has_value());
    if (not value.has_value())
        return std::nullopt;
    return std::make_tuple(*value, *scale_factor);
}

static std::optional<float> to_optional_float(const std::optional<double>& value) {
    return value.has_value() ? std::optional<float>(static_cast<float>(value.value())) : std::nullopt;
}

static std::optional<int> to_optional_int(const std::optional<int64_t>& value) {
    return value.has_value() ? std::optional<int>(mega_moe::inference::checked_int(value.value())) : std::nullopt;
}

static int64_t get_token_alignment_for_mega_moe_inference() {
    return mega_moe::inference::get_token_alignment_for_mega_moe_inference();
}

static int64_t get_block_m_for_mega_moe_inference(
    const int64_t& num_ranks, const int64_t& num_experts,
    const int64_t& num_max_tokens_per_rank, const int64_t& num_tokens, const int64_t& num_topk,
    const std::string& mma_type) {
    return mega_moe::inference::get_block_m_for_mega_moe_inference(
        mega_moe::inference::checked_int(num_ranks), mega_moe::inference::checked_int(num_experts),
        mega_moe::inference::checked_int(num_max_tokens_per_rank), mega_moe::inference::checked_int(num_tokens),
        mega_moe::inference::checked_int(num_topk), mma_type);
}

static std::tuple<int64_t, std::vector<int64_t>> get_symm_buffer_size_for_mega_moe_inference(
    int64_t num_ranks, int64_t num_experts, int64_t num_max_tokens_per_rank,
    int64_t num_topk, int64_t hidden, int64_t intermediate_hidden,
    const std::string& mma_type, const std::string& activation, int64_t num_shared_experts,
    int64_t shared_hidden_size) {
    return mega_moe::inference::get_symm_buffer_size_for_mega_moe_inference(
        mega_moe::inference::checked_int(num_ranks), mega_moe::inference::checked_int(num_experts),
        mega_moe::inference::checked_int(num_max_tokens_per_rank), mega_moe::inference::checked_int(num_topk),
        mega_moe::inference::checked_int(hidden), mega_moe::inference::checked_int(intermediate_hidden),
        mma_type, activation, mega_moe::inference::checked_int(num_shared_experts),
        mega_moe::inference::checked_int(shared_hidden_size));
}

static mega_moe::inference::SymmBufferSlice _slice_symm_buffer_for_mega_moe_inference(
    const torch::stable::Tensor& buffer, const std::vector<int64_t>& layout_info) {
    return mega_moe::inference::slice_symm_buffer_from_layout(
        buffer, mega_moe::inference::SymmBufferLayoutInfo::from_int_list(layout_info));
}

static void fp8_fp4_mega_moe_inference(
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
    const std::optional<torch::stable::Tensor>& rms_weights,
    const std::optional<double>& rms_eps,
    const double& activation_alpha,
    const double& activation_beta,
    const std::optional<int64_t>& num_tokens_for_block_m) {
    DG_HOST_ASSERT(recipe.size() == 3);
    mega_moe::inference::fp8_fp4_mega_moe_inference(
        y, {l1_weights, l1_weights_sf}, {l2_weights, l2_weights_sf},
        make_optional_tensor_pair(shared_l1_weights, shared_l1_weights_sf),
        make_optional_tensor_pair(shared_l2_weights, shared_l2_weights_sf),
        cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs,
        mega_moe::inference::checked_int(rank_idx), mega_moe::inference::checked_int(num_max_tokens_per_rank),
        mega_moe::inference::checked_int(num_experts), mega_moe::inference::checked_int(num_topk),
        {mega_moe::inference::checked_int(recipe[0]), mega_moe::inference::checked_int(recipe[1]),
         mega_moe::inference::checked_int(recipe[2])},
        activation, to_optional_float(activation_clamp_opt), fast_math,
        rms_weights, to_optional_float(rms_eps),
        static_cast<float>(activation_alpha), static_cast<float>(activation_beta),
        to_optional_int(num_tokens_for_block_m));
}

static void bf16_mega_moe_inference(
    const torch::stable::Tensor& y,
    const torch::stable::Tensor& l1_weights,
    const torch::stable::Tensor& l2_weights,
    const std::optional<torch::stable::Tensor>& shared_l1_weights_opt,
    const std::optional<torch::stable::Tensor>& shared_l2_weights_opt,
    const std::optional<torch::stable::Tensor>& cumulative_local_expert_recv_stats,
    const torch::stable::Tensor& sym_buffer, const std::vector<int64_t>& sym_buffer_ptrs, const int64_t& rank_idx,
    const int64_t& num_max_tokens_per_rank,
    const int64_t& num_experts, const int64_t& num_topk,
    const std::string& activation,
    const std::optional<double>& activation_clamp_opt,
    const bool& fast_math,
    const double& activation_alpha,
    const double& activation_beta,
    const std::optional<int64_t>& num_tokens_for_block_m) {
    mega_moe::inference::bf16_mega_moe_inference(
        y, l1_weights, l2_weights, shared_l1_weights_opt, shared_l2_weights_opt,
        cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs,
        mega_moe::inference::checked_int(rank_idx), mega_moe::inference::checked_int(num_max_tokens_per_rank),
        mega_moe::inference::checked_int(num_experts), mega_moe::inference::checked_int(num_topk),
        activation, to_optional_float(activation_clamp_opt), fast_math,
        static_cast<float>(activation_alpha), static_cast<float>(activation_beta),
        to_optional_int(num_tokens_for_block_m));
}

} // namespace deep_gemm::torch_registration

STABLE_TORCH_LIBRARY_FRAGMENT(deep_gemm, m) {
    m.def("get_token_alignment_for_mega_moe_inference() -> int");
    m.def("get_block_m_for_mega_moe_inference(int num_ranks, int num_experts, int num_max_tokens_per_rank, int num_tokens, int num_topk, str mma_type) -> int");
    m.def("get_symm_buffer_size_for_mega_moe_inference(int num_ranks, int num_experts, int num_max_tokens_per_rank, int num_topk, int hidden, int intermediate_hidden, str mma_type, str activation, int num_shared_experts=0, int shared_hidden_size=0) -> (int, int[])");
    m.def("_slice_symm_buffer_for_mega_moe_inference(Tensor(a) buffer, int[] layout_info) -> (Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a), Tensor(a))");
    m.def("fp8_fp4_mega_moe_inference(Tensor(a!) y, Tensor l1_weights, Tensor l1_weights_sf, Tensor l2_weights, Tensor l2_weights_sf, Tensor? shared_l1_weights, Tensor? shared_l1_weights_sf, Tensor? shared_l2_weights, Tensor? shared_l2_weights_sf, Tensor(b!)? cumulative_local_expert_recv_stats, Tensor(c!) sym_buffer, int[] sym_buffer_ptrs, int rank_idx, int num_max_tokens_per_rank, int num_experts, int num_topk, int[3] recipe, str activation, float? activation_clamp_opt, bool fast_math, Tensor? rms_weights, float? rms_eps, float activation_alpha, float activation_beta, int? num_tokens_for_block_m=None) -> ()");
    m.def("bf16_mega_moe_inference(Tensor(a!) y, Tensor l1_weights, Tensor l2_weights, Tensor? shared_l1_weights_opt, Tensor? shared_l2_weights_opt, Tensor(b!)? cumulative_local_expert_recv_stats, Tensor(c!) sym_buffer, int[] sym_buffer_ptrs, int rank_idx, int num_max_tokens_per_rank, int num_experts, int num_topk, str activation, float? activation_clamp_opt, bool fast_math, float activation_alpha, float activation_beta, int? num_tokens_for_block_m=None) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(deep_gemm, CompositeExplicitAutograd, m) {
    m.impl("get_token_alignment_for_mega_moe_inference", TORCH_BOX(&deep_gemm::torch_registration::get_token_alignment_for_mega_moe_inference));
    m.impl("get_block_m_for_mega_moe_inference", TORCH_BOX(&deep_gemm::torch_registration::get_block_m_for_mega_moe_inference));
    m.impl("get_symm_buffer_size_for_mega_moe_inference", TORCH_BOX(&deep_gemm::torch_registration::get_symm_buffer_size_for_mega_moe_inference));
}

STABLE_TORCH_LIBRARY_IMPL(deep_gemm, CUDA, m) {
    m.impl("_slice_symm_buffer_for_mega_moe_inference", TORCH_BOX(&deep_gemm::torch_registration::_slice_symm_buffer_for_mega_moe_inference));
    m.impl("fp8_fp4_mega_moe_inference", TORCH_BOX(&deep_gemm::torch_registration::fp8_fp4_mega_moe_inference));
    m.impl("bf16_mega_moe_inference", TORCH_BOX(&deep_gemm::torch_registration::bf16_mega_moe_inference));
}
