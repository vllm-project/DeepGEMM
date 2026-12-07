#pragma once

#include <algorithm>
#include <cmath>
#include <format>
#include <iostream>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>

#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/scheduler/mega_moe/inference.cuh>
#include <deep_jit/utils/env.hpp>

#include "../../utils/exception.hpp"
#include "../../utils/math.hpp"
#include "sm100.hpp"

namespace deep_gemm {

struct NVFP4MegaMoEConfig {
    // Block tiling
    int block_m, block_n, block_k;
    int load_block_m, load_block_n;
    int store_block_m;

    // SF block sizes (UTCCP 128-aligned)
    int sf_block_m, sf_block_n;

    // Ring capacity and SF ring token count
    int num_ring_tokens;
    int num_sf_ring_tokens;

    // Swizzle modes for TMA descriptors
    int swizzle_acts_mode, swizzle_weights_mode;

    // Pipeline stages and shared memory
    int num_stages, smem_size;

    // Thread layout
    int num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads;

    // Dispatch pull config
    int num_bytes_per_pull;

    // Launch variants: compact dispatch count exchange, batched scale-factor pulls, decode-shaped weight loads and claims
    bool compact_dispatch, batched_sf_pulls, decode_shaped;

    friend std::ostream& operator << (std::ostream& os, const NVFP4MegaMoEConfig& config) {
        os << "NVFP4MegaMoEConfig("
           << "block_m=" << config.block_m << ", block_n=" << config.block_n << ", block_k=" << config.block_k
           << ", load_block_m=" << config.load_block_m << ", load_block_n=" << config.load_block_n
           << ", store_block_m=" << config.store_block_m
           << ", sf_block_m=" << config.sf_block_m << ", sf_block_n=" << config.sf_block_n
           << ", num_ring_tokens=" << config.num_ring_tokens
           << ", num_sf_ring_tokens=" << config.num_sf_ring_tokens
           << ", swizzle_acts_mode=" << config.swizzle_acts_mode << ", swizzle_weights_mode=" << config.swizzle_weights_mode
           << ", num_stages=" << config.num_stages << ", smem_size=" << config.smem_size
           << ", num_dispatch_threads=" << config.num_dispatch_threads
           << ", num_non_epilogue_threads=" << config.num_non_epilogue_threads
           << ", num_epilogue_threads=" << config.num_epilogue_threads
           << ", num_bytes_per_pull=" << config.num_bytes_per_pull
           << ", compact_dispatch=" << config.compact_dispatch
           << ", batched_sf_pulls=" << config.batched_sf_pulls
           << ", decode_shaped=" << config.decode_shaped << ")";
        return os;
    }
};

static std::tuple<int, int, int, int, int> get_block_config_for_nvfp4_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& num_tokens, const bool& is_fp4_fp4_api = false) {
    // Expected tokens per expert, plus a one-sigma routing margin for the tile choice
    const float num_expected_tokens = static_cast<float>(num_tokens) * num_ranks * num_topk / num_experts;
    const float num_covered_tokens = num_expected_tokens + std::sqrt(num_expected_tokens);

    // Every M block costs roughly 128 extra rows (its tasks reload the weight tiles), so use the fewest blocks per
    // expert. One block takes the smallest tile covering the expert: up to 240 rows with many local experts (about
    // 14 or more blocks per rank), else up to 192 rows. With several blocks, 240-row tiles are slower than 192-row
    // ones, so use the fewest blocks of at most 192 rows, with 128 rows when as many 128-row blocks cover the expert
    // (measured on GB300 from 128 to 448 expected tokens per expert)
    int block_m = num_expected_tokens <= 10 ? 16 : 32;
    if (num_expected_tokens > 24) {
        const float max_single_block_m = num_experts / num_ranks >= 14 ? 240 : 192;
        if (num_covered_tokens <= max_single_block_m) {
            for (const int& candidate: {64, 128, 192, 240}) {
                block_m = candidate;
                if (candidate >= num_covered_tokens)
                    break;
            }
        } else {
            const int num_blocks = static_cast<int>(std::ceil(num_covered_tokens / 192));
            block_m = num_blocks * 128 >= num_covered_tokens ? 128 : 192;
        }
    }
    // `fp4_fp4_mega_moe` on B300, EP4 decode: a wider tile tolerates skewed routing without splitting a hot expert into
    // additional weight-loading tasks (tuned for its kernel before the merge into this one)
    if (is_fp4_fp4_api and num_ranks == 4 and num_experts == 256 and num_topk == 8 and
        num_tokens >= 32 and num_tokens <= 64 and
        jit->device.get_arch_major() == 10 and jit->device.get_arch_minor() == 3 and
        runtime->get_num_sms() == 148)
        block_m = 64;
    {
        const auto override_m = deep_jit::get_env<int>("DG_NVFP4_MOE_BLOCK_M");
        if (override_m > 0) {
            DG_HOST_ASSERT(override_m == 16 or override_m == 32 or override_m == 64 or
                           override_m == 128 or override_m == 192 or override_m == 240);
            block_m = override_m;
        }
    }
    const int store_block_m = block_m <= 16 ? 8 : block_m <= 64 ? 16 : block_m <= 192 ? 32 : 40;
    int block_k = 128;
    {
        const auto override_k = deep_jit::get_env<int>("DG_NVFP4_MOE_BLOCK_K");
        if (override_k > 0) {
            DG_HOST_ASSERT(override_k == 128 or override_k == 256);
            block_k = override_k;
        }
    }

    // Check whether our `block_m` lies in `kCandidateBlockM`
    DG_HOST_ASSERT(std::any_of(
        layout::inference::kCandidateBlockM, layout::inference::kCandidateBlockM + layout::inference::kNumCandidateBlockMs,
        [=](const auto& candidate) { return candidate == block_m; })
    );

    // Return configs: 2-CTA clusters and 2 epilogue warpgroups
    return {2, block_m, store_block_m, block_k, 2 * 128};
}

static std::tuple<bool, bool, bool> get_launch_variants_for_nvfp4_mega_moe(
    const int& num_ranks, const int& num_experts, const int& num_tokens, const int& num_topk,
    const int& intermediate_hidden, const int& block_m) {
    // Decode-shaped launches use the routing statistics of the tile choice (expected tokens per expert plus a
    // one-sigma margin): when one M block covers an expert, each routed weight tile is read once per launch, so
    // evict-first weight loads protect the reused data in L2. With more M blocks, the blocks of an expert reuse the
    // weight tiles from L2, and evict-first loads would re-read them from memory.
    const float num_expected_tokens = static_cast<float>(num_tokens) * num_ranks * num_topk / num_experts;
    const float num_covered_tokens = num_expected_tokens + std::sqrt(num_expected_tokens);
    bool decode_shaped = num_covered_tokens <= block_m;

    // The compact count exchange only lets the SMs that own input tokens issue the per-expert count atomics. It never
    // adds dispatch work (once every SM owns tokens, it is the full exchange), so it is used at every token count.
    bool compact_dispatch = true;

    // Batched scale-factor pulls shorten each token pull: they help small launches, and large launches whose L1 GEMM
    // per M block is short enough (`intermediate_hidden` up to 2048 measured on GB300) to keep the pulls on the
    // critical path; with longer L1 GEMMs the pulls are hidden, and the burstier remote loads cost about 1%.
    bool batched_sf_pulls = decode_shaped or intermediate_hidden <= 2048;

    // Overrides for tuning: unset or negative values keep the heuristics
    const auto override_compact_dispatch = deep_jit::get_env<int>("DG_NVFP4_MOE_COMPACT_DISPATCH", -1);
    if (override_compact_dispatch >= 0)
        compact_dispatch = override_compact_dispatch != 0;
    const auto override_batched_sf_pulls = deep_jit::get_env<int>("DG_NVFP4_MOE_BATCHED_SF_PULLS", -1);
    if (override_batched_sf_pulls >= 0)
        batched_sf_pulls = override_batched_sf_pulls != 0;
    const auto override_decode_shaped = deep_jit::get_env<int>("DG_NVFP4_MOE_DECODE_SHAPED", -1);
    if (override_decode_shaped >= 0)
        decode_shaped = override_decode_shaped != 0;
    return {compact_dispatch, batched_sf_pulls, decode_shaped};
}

static std::pair<int, int> get_pipeline_config_for_nvfp4_mega_moe(
    const int& smem_capacity,
    const int& num_experts, const int& hidden,
    const int& block_m, const int& block_n, const int& block_k,
    const int& num_bytes_per_pull, const int& store_block_m,
    const int& sf_block_m, const int& sf_block_n, const int& gran_k,
    const int& num_dispatch_warps, const int& num_epilogue_warps,
    const bool shared_bf16 = false) {
    constexpr int kSmemAlignment = 1024;
    constexpr int kNumEpilogueStages = 2;
    constexpr int kNumTMAStoreStages = 2;
    const int num_mma_elem_bytes = shared_bf16 ? 2 : 1;

    // Always multicast on A
    const int load_block_m = block_m / 2;

    // Dispatch region
    const int smem_expert_count_size = align(
        num_experts * static_cast<int>(sizeof(uint32_t)), kSmemAlignment);
    const int smem_send_buffers_size = align(
        static_cast<int>(layout::inference::Buffer(layout::inference::Data(num_bytes_per_pull), num_dispatch_warps, 1).get_num_bytes()),
        kSmemAlignment);
    const int smem_dispatch_size = smem_expert_count_size + smem_send_buffers_size;

    // C/D output region: max of L1 output staging and L2 BF16 staging.
    const auto num_epilogue_warpgroups = num_epilogue_warps / 4;
    const int smem_cd_l1 = num_epilogue_warpgroups * store_block_m * (block_n / 2) * kNumTMAStoreStages * num_mma_elem_bytes;
    const int smem_cd_l2 = num_epilogue_warpgroups * store_block_m * block_n * static_cast<int>(sizeof(nv_bfloat16));
    const int smem_cd = align(std::max(smem_cd_l1, smem_cd_l2), kSmemAlignment);

    // Schedule task payloads
    constexpr int kNumScheduleStages = 2;
    const int smem_task_info = kNumScheduleStages * static_cast<int>(sizeof(mega_moe::inference::TaskInfo<true>));

    // Barriers (stage-independent): dispatch + tensor memory full/empty + combine (2 per epilogue warp)
    // + schedule task publish full/empty barriers.
    const int smem_barriers = (num_dispatch_warps + kNumEpilogueStages * 2 + num_epilogue_warps * 2 + kNumScheduleStages * 2) * 8;

    // Amax warp-pair reduction buffer for SwiGLU's cross-warp amax exchange.
    const int smem_amax_reduction =
        store_block_m * num_epilogue_warps * static_cast<int>(sizeof(float));

    // Tensor memory pointer
    const int smem_tmem_ptr = 4;

    // SF is aligned to UTCCP 128-element granularity
    const int smem_sfa_per_stage = sf_block_m * (block_k / gran_k);
    const int smem_sfb_per_stage = sf_block_n * (block_k / gran_k);

    // Per-stage: A tile + B tile + optional SF tiles + full/empty barriers.
    const int smem_a_size_per_stage = load_block_m * block_k * num_mma_elem_bytes;
    const int smem_b_size_per_stage = block_n * block_k * num_mma_elem_bytes;
    DG_HOST_ASSERT(smem_a_size_per_stage % kSmemAlignment == 0);
    DG_HOST_ASSERT(smem_b_size_per_stage % kSmemAlignment == 0);
    const int smem_stage_barriers = 2 * 8;
    const int smem_size_per_stage = smem_a_size_per_stage + smem_b_size_per_stage + smem_sfa_per_stage + smem_sfb_per_stage + smem_stage_barriers;

    // Fixed total
    const int smem_fixed = smem_dispatch_size + smem_cd + smem_amax_reduction + smem_barriers +
        smem_task_info + smem_tmem_ptr;

    // Select maximum number of stages
    const int num_stages = (smem_capacity - smem_fixed) / smem_size_per_stage;
    DG_HOST_ASSERT(num_stages >= 2);

    return {num_stages, smem_fixed + num_stages * smem_size_per_stage};
}

static NVFP4MegaMoEConfig get_nvfp4_mega_moe_config(
    const int& num_ranks, const int& num_experts, const int& num_experts_per_rank,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_ring_tokens,
    const int& num_sf_ring_tokens,
    const bool shared_bf16 = false,
    const bool is_fp4_fp4_api = false) {

    // Block config
    const auto [cluster_size, block_m, store_block_m, block_k, num_epilogue_threads] =
        get_block_config_for_nvfp4_mega_moe(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens,
                                            is_fp4_fp4_api);
    DG_HOST_ASSERT(num_ring_tokens % block_m == 0);
    const int block_n = 128;
    const int load_block_m = block_m / 2;
    const int load_block_n = block_n;
    const auto [sf_block_m, sf_block_n] = SM100ArchSpec::get_sf_uttcp_aligned_block_sizes(block_m, block_n, MmaKind::MXFP8FP4);
    // Shared MXFP8 uses 128B swizzles. The NVFP4 launcher selects BLOCK_K/2
    // for packed routed operands while retaining this shared-expert layout.
    const int swizzle_acts_mode = 128;
    const int swizzle_weights_mode = 128;
    const int gran_k = 16;

    // Thread layout
    const int num_dispatch_threads = 128;
    const int num_non_epilogue_threads = 128;

    // Pull: divide token bytes by 2 until <= num_max_pull_bytes
    const int num_max_pull_bytes = 8192;
    int num_bytes_per_pull = hidden / 2;
    while (num_bytes_per_pull > num_max_pull_bytes) {
        DG_HOST_ASSERT(num_bytes_per_pull % 2 == 0);
        num_bytes_per_pull /= 2;
    }

    // Pipeline
    const auto [num_stages, smem_size] = get_pipeline_config_for_nvfp4_mega_moe(
        SM100ArchSpec::smem_capacity,
        num_experts, hidden,
        block_m, block_n, block_k, num_bytes_per_pull, store_block_m,
        sf_block_m, sf_block_n, gran_k,
        num_dispatch_threads / 32, num_epilogue_threads / 32,
        shared_bf16);

    // Launch variants
    const auto [compact_dispatch, batched_sf_pulls, decode_shaped] = get_launch_variants_for_nvfp4_mega_moe(
        num_ranks, num_experts, num_tokens, num_topk, intermediate_hidden, block_m);

    const auto config = NVFP4MegaMoEConfig {
        block_m, block_n, block_k,
        load_block_m, load_block_n, store_block_m,
        sf_block_m, sf_block_n,
        num_ring_tokens, num_sf_ring_tokens,
        swizzle_acts_mode, swizzle_weights_mode,
        num_stages, smem_size,
        num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads,
        num_bytes_per_pull,
        compact_dispatch, batched_sf_pulls, decode_shaped
    };

    // Print configs for the first time
    if (deep_jit::get_env<int>("DG_PRINT_CONFIGS")) {
        const auto key = std::format(
            "NVFP4MegaMoEConfig(num_ranks={}, num_experts={}, hidden={}, intermediate_hidden={}, num_max_tokens_per_rank={}, num_tokens={}, num_topk={})",
            num_ranks, num_experts, hidden, intermediate_hidden, num_max_tokens_per_rank, num_tokens, num_topk);
        static std::unordered_set<std::string> printed;
        if (printed.count(key) == 0) {
            std::cout << key << ": " << config << std::endl;
            printed.insert(key);
        }
    }
    return config;
}

} // namespace deep_gemm
