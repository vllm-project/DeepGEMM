#pragma once

// Fork variant of sm100_fp8_fp4_mega_moe_inference.cuh. Preserve the
// upstream dispatch/combine protocol when resyncing this kernel.

#include <cstdint>
#include <cutlass/fast_math.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/mega_moe_ext.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/epilogue/post_expert_norm.cuh>
#include <deep_gemm/scheduler/mega_moe/inference.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/math.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm::fp8_fp4_ext {

template <bool kFastMath>
CUTLASS_DEVICE float2 situ_sigmoid_f32x2(const float2& values) {
    const auto exponentials = make_float2(
        kFastMath ? __expf(-values.x) : expf(-values.x),
        kFastMath ? __expf(-values.y) : expf(-values.y));
    const auto denominators = __fadd2_rn({1.0f, 1.0f}, exponentials);
    if constexpr (kFastMath) {
        return {math::fast_rcp(denominators.x), math::fast_rcp(denominators.y)};
    } else {
        return {1.0f / denominators.x, 1.0f / denominators.y};
    }
}

template <bool kFastMath>
CUTLASS_DEVICE float2 situ_tanh_f32x2(const float2& values) {
    // Match FlashInfer: tanh(x) = 2 * sigmoid(2 * x) - 1.
    const auto sigmoid = situ_sigmoid_f32x2<kFastMath>(
        __fmul2_rn(values, {2.0f, 2.0f}));
    return __fadd2_rn(__fmul2_rn(sigmoid, {2.0f, 2.0f}), {-1.0f, -1.0f});
}

template <float kClamp, bool kFastMath>
CUTLASS_DEVICE nv_bfloat162 relu2(const float2& acc) {
    const auto x = __float22bfloat162_rn(acc);
    if constexpr (kClamp == cute::numeric_limits<float>::infinity()) {
        const auto rounded = __bfloat1622float2(x);
        const float2 relu = {fmaxf(rounded.x, 0.0f), fmaxf(rounded.y, 0.0f)};
        return __float22bfloat162_rn(__fmul2_rn(relu, relu));
    } else {
        const auto clamp = [](float v) {
            return kClamp * (kFastMath ? cutlass::fast_tanh(v / kClamp) : tanhf(v / kClamp));
        };
        const auto clamped = __float22bfloat162_rn({clamp(x.x), clamp(x.y)});
        const auto relu = __hmax2(clamped, __float2bfloat162_rn(0.0f));
        return __hmul2(relu, relu);
    }
}

// L1 activations, over the interleaved `gate` and `up` halves of the L1 output:
//  - SwiGLU: `gate * sigmoid(alpha * gate) * (up + beta)`, clamping `gate` from above before SiLU and `up` on both sides
//  - SwiGLU-step (`kClampAfterSilu`): SwiGLU with the `gate` clamp moved after SiLU
//  - SiTU (`kUseSiTU`): `alpha * tanh(gate / alpha) * sigmoid(gate) * up`, with `up` replaced by
//    `beta * tanh(up / beta)` when beta is positive, and no clamp
template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts, uint32_t kNumSharedExperts,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M,
    uint32_t SF_BLOCK_M, uint32_t SF_BLOCK_N,
    uint32_t kNumRingTokens,
    uint32_t kNumSFRingTokens,
    uint32_t kNumStages,
    uint32_t kNumBytesPerPull, uint32_t kNumPullSlots,
    uint32_t kNumDispatchThreads, uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs, uint32_t kNumRanks,
    float kActivationClamp,
    bool kClampAfterSilu,
    float kActivationAlpha,
    float kActivationBeta,
    bool kUseSiTU,
    bool kFastMath, bool kWithRMSNorm,
    bool kGatedActivation,
    // Per-expert post-expert RMSNorm: `rms_norm(y) * scale[expert]` per routed slot (the routing weight moves to
    // combine), and `rms_norm(y_shared) * shared_scale` over the whole fused shared expert row (weight 1)
    bool kWithPostExpertNorm,
    typename weight_dtype_t, typename output_dtype_t,
    // FP8 (e4m3) shared experts read the dispatched FP8 tokens, BF16 ones (ReLU^2 only) the caller's BF16 tokens
    typename shared_dtype_t,
    // TRT-LLM MXFP4 ReLU^2 routed weights: both linears 32-row shuffled, block-swizzled SFs; shared ones stay native
    bool kUseTrtllmWeights,
#ifdef DG_CLAMPED_RELU2
    bool kLocalDispatch, bool kReducedGrid,
#endif
    bool kHasShared = (kNumSharedExperts > 0),
    uint32_t L1_SHAPE_N = kIntermediateHidden * (kGatedActivation ? 2 : 1),
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumPullTokensPerWarp = 32 / kNumTopk,
    uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks,
    uint32_t kNumRingBlocks = kNumRingTokens / BLOCK_M,
    uint32_t kNumSharedSFTokens = layout::inference::get_num_max_shared_sf_tokens(kNumMaxTokensPerRank),
    typename task_info_t = mega_moe::inference::TaskInfo<kHasShared>
>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
sm100_fp8_fp4_mega_moe_ext_impl(
    void* y,
    int* cumulative_local_expert_recv_stats,
    const uint32_t num_tokens,
    // FP32 `[kNumExpertsPerRank (+1 shared), kHidden]` norm scales of the local expert slots
    const float* post_expert_norm_scales,
    const float post_expert_norm_eps,
    const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_output,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights_sf,
    const __grid_constant__ layout::inference::MegaMoEPartialActMaps partial_act_maps,
    const uint8_t* sm_locality_domains,
    const output_dtype_t* rms_weights,
    const float rms_eps
) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;
    constexpr bool kIsOutputFP32 = cute::is_same_v<output_dtype_t, float>;
    DG_STATIC_ASSERT(kIsOutputFP32 or cute::is_same_v<output_dtype_t, nv_bfloat16>, "Invalid output dtype");

#ifdef DG_CLAMPED_RELU2
    constexpr bool kClampedReLU2 = true;
#else
    constexpr bool kClampedReLU2 = false;
    constexpr bool kLocalDispatch = false, kReducedGrid = false;
#endif

    // A reduced grid need not give both locality domains the same number of cluster leaders.
    constexpr uint32_t kNumLocalityDomains = not kReducedGrid and
        L1_SHAPE_N % (BLOCK_N * 2 * kNumDeviceLocalityDomains) == 0 and
        L2_SHAPE_N % (BLOCK_N * 2 * kNumDeviceLocalityDomains) == 0 ? kNumDeviceLocalityDomains : 1;

    // Template checks
    DG_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid number of dispatch threads");
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of MMA epilogue and combine threads");
    DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");
    constexpr bool kSharedBF16 = cute::is_same_v<shared_dtype_t, cutlass::bfloat16_t>;
    DG_STATIC_ASSERT(kSharedBF16 or cute::is_same_v<shared_dtype_t, cutlass::float_e4m3_t>, "Invalid shared expert type");
    DG_STATIC_ASSERT(not kSharedBF16 or not kGatedActivation,
                     "BF16 shared experts run with ReLU^2 only");
    DG_STATIC_ASSERT(not kUseTrtllmWeights or not kGatedActivation, "TRT-LLM weights run with ReLU^2");

    // Activation checks
    DG_STATIC_ASSERT(not kUseSiTU or (kActivationClamp == cute::numeric_limits<float>::infinity() and not kClampAfterSilu),
                     "SiTU has no activation clamp");
    DG_STATIC_ASSERT(not kUseSiTU or kActivationAlpha > 0.0f, "SiTU activation alpha must be positive");
    DG_STATIC_ASSERT(not kUseSiTU or kActivationBeta >= 0.0f, "SiTU activation beta must be non-negative");
    DG_STATIC_ASSERT(kClampedReLU2 == (not kGatedActivation and kActivationClamp != cute::numeric_limits<float>::infinity()),
                     "Inconsistent ReLU^2 activation clamp");
    constexpr bool kDistributedClampedReLU2 = kClampedReLU2 and kNumRanks > 1;
    // Apply routing weights after GEMM2 to keep them out of MXFP8 requantization.
    constexpr bool kWeightInCombine = kWithPostExpertNorm or kClampedReLU2;

    // Clamped ReLU^2 skips slot waits when the ring holds the entire pool.
    constexpr bool kFitsInRing =
        kNumRingTokens >= layout::inference::get_num_max_pool_tokens(
            kNumRanks, kNumMaxTokensPerRank, kNumTopk, kNumExpertsPerRank);
    constexpr bool kCheckRing = not kClampedReLU2 or (not kLocalDispatch and not kFitsInRing);

    // Thread indices
    const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t sm_idx = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == 0) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights_sf);
    }

    // Workspaces and Buffer
    const auto buffer = layout::inference::ext::MegaMoEExtBuffer(
        sym_buffer.get_base_ptr(),
        kHidden, kIntermediateHidden,
        kNumRanks, kNumExperts,
        kNumMaxTokensPerRank, kNumTopk,
        kNumRingTokens, kNumSFRingTokens,
        /*with_sf=*/ true,
        kNumSharedExperts, kWithPostExpertNorm, kSharedBF16, kHasShared
    );
    const auto workspace = buffer.workspace;

    // L1 output features per N block: gated activations halve the interleaved gate/up rows, ReLU^2 keeps them
    constexpr uint32_t L1_OUT_BLOCK_N = kGatedActivation ? BLOCK_N / 2 : BLOCK_N;
    // The upstream dependency halves BLOCK_N. Scale both N dimensions to keep the block count
    // and give it the actual output width per block after the activation.
    constexpr uint32_t kDependencyNScale = kGatedActivation ? 1 : 2;
    using L2KBlockDependency = mega_moe::inference::L2KBlockDependency<
        L1_SHAPE_N * kDependencyNScale, BLOCK_N * kDependencyNScale, BLOCK_K>;

    // SF and its buffer configs
    constexpr uint32_t kGranK = 32;
    constexpr uint32_t kNumUTCCPAlignedElems = 128;
    DG_STATIC_ASSERT(SF_BLOCK_M == math::constexpr_align(BLOCK_M, kNumUTCCPAlignedElems), "Invalid SF_BLOCK_M");
    DG_STATIC_ASSERT(SF_BLOCK_N == BLOCK_N, "No padding is needed for SFB");

    // Map a token index within a block to the UTCCP 4x32 SF layout
    const auto transform_sf_token_idx_in_block = [](const uint32_t& token_idx_in_block) {
        return (token_idx_in_block & ~127u) + (token_idx_in_block & 31u) * 4 + ((token_idx_in_block >> 5) & 3u);
    };

    // Data types
    // NOTES: activations and shared weights are FP8 (e4m3); routed weights may be FP8 or FP4 (e2m1)
    using a_dtype_t = cutlass::float_e4m3_t;
    using shared_b_dtype_t = cutlass::float_e4m3_t;
    constexpr bool kIsWeightFP8 = cute::is_same_v<weight_dtype_t, cutlass::float_e4m3_t>;
    DG_STATIC_ASSERT(kIsWeightFP8 or cute::is_same_v<weight_dtype_t, cutlass::detail::float_e2m1_unpacksmem_t>, "Invalid routed weight type");

    // MMA configs
    // NOTES: always swap A/B, 2-CTA MMA, and matrices are K-major
    constexpr uint32_t LAYOUT_AD_M = 128;
    constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    constexpr uint32_t UMMA_N = BLOCK_M;  // Swap AB
    constexpr uint32_t UMMA_BLOCK_K = 128;
    constexpr uint32_t UMMA_K = 32;
    constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;  // Multicast on A
    constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0, "Invalid block M");
    DG_STATIC_ASSERT(BLOCK_N == LAYOUT_AD_M, "Invalid block N");

    // BF16 shared experts: `kind::f16` MMA without SF, the same 128B swizzle atoms (and stage bytes) hold `BLOCK_K / 2`
    // elements on K
    using shared_bf16_t = cutlass::bfloat16_t;
    constexpr uint32_t SHARED_BLOCK_K = BLOCK_K / 2;
    constexpr uint32_t SHARED_UMMA_K = 16;
    DG_STATIC_ASSERT(not kSharedBF16 or BLOCK_K == UMMA_BLOCK_K, "Invalid BF16 shared block K");
    // Shared tasks of BF16 shared experts run `SHARED_BLOCK_K` per stage
    const auto get_block_k = [](const task_info_t& task_info) -> uint32_t {
        return (kSharedBF16 and task_info.is_shared()) ? SHARED_BLOCK_K : BLOCK_K;
    };

    // Swizzle configs
    constexpr uint32_t kSwizzleAMode = 128;
    constexpr uint32_t kSwizzleBMode = 128;
    constexpr uint32_t kSwizzleCDMode = 128;
    DG_STATIC_ASSERT(BLOCK_N % kSwizzleCDMode == 0, "Invalid block N");

    // Epilogue configs
    constexpr bool kReplicateCounts = kLocalDispatch and BLOCK_M == 16;
    constexpr uint32_t kNumEpilogueStages = kReplicateCounts ? 8 : 2;
    constexpr uint32_t kNumTMAStoreStages = 2;
    // Prefetch so the TMEM stage is released earlier, keeping the epilogue off the critical path
    constexpr uint32_t ATOM_M = 8;

    // Shared memory
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Scheduler configs
    constexpr uint32_t kNumScheduleStages = 2;
    constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumEpilogueThreads;

    // Shared memory sizes
    // NOTES: FP8 CD output for L1 (2 TMA stages, `L1_OUT_BLOCK_N` wide), BF16 output for L2 (no TMA, a single stage)
    using packed_sf_t = cute::conditional_t<kGatedActivation, uint16_t, uint32_t>;
    // Non-gated tiles can use the warp-pair reduction storage for extra accumulator barriers.
    constexpr uint32_t AMAX_REDUCTION_WARP_BUFFER_SIZE = kReplicateCounts ? 1 : STORE_BLOCK_M / 2;
    DG_STATIC_ASSERT(not kReplicateCounts or kNumEpilogueWarps * (STORE_BLOCK_M / 2 - 1) >=
                     2 * (kNumEpilogueStages - 2), "Insufficient barrier storage");

    struct SharedStorage {
        alignas(kSharedMemoryAlignment) uint32_t expert_token_count[kNumExperts];
        alignas(kSharedMemoryAlignment) uint8_t dispatch_send_buffer[kNumDispatchWarps][kNumPullSlots][kNumBytesPerPull];
        union {
            struct {
                alignas(kSharedMemoryAlignment) cutlass::float_e4m3_t data[kNumEpilogueWarpgroups][kNumTMAStoreStages][STORE_BLOCK_M * L1_OUT_BLOCK_N];
                packed_sf_t packed_sf[kNumEpilogueWarpgroups][STORE_BLOCK_M];
            } l1;
            alignas(kSharedMemoryAlignment) nv_bfloat16 l2[kNumEpilogueWarpgroups][STORE_BLOCK_M * BLOCK_N];
        } smem_d;
        alignas(kSharedMemoryAlignment) a_dtype_t smem_a[kNumStages][LOAD_BLOCK_M * BLOCK_K];
        alignas(kSharedMemoryAlignment) weight_dtype_t smem_b[kNumStages][LOAD_BLOCK_N * BLOCK_K];
        uint32_t smem_sfa[kNumStages][SF_BLOCK_M * (BLOCK_K / 128)];
        uint32_t smem_sfb[kNumStages][SF_BLOCK_N * (BLOCK_K / 128)];
        union {
            float2 amax[kNumEpilogueWarps][AMAX_REDUCTION_WARP_BUFFER_SIZE];
            float sum_sq[2][kNumEpilogueWarps];
        } reduction;
        task_info_t task_infos[kNumScheduleStages];
        Barrier dispatch_barriers[kNumDispatchWarps];
        Barrier full_barriers[kNumStages];
        Barrier empty_barriers[kNumStages];
        Barrier tmem_full_barriers[kNumEpilogueStages];
        Barrier tmem_empty_barriers[kNumEpilogueStages];
        Barrier combine_barriers[kNumEpilogueWarps * 2];
        Barrier task_info_full_barriers[kNumScheduleStages];
        Barrier task_info_empty_barriers[kNumScheduleStages];
        uint32_t tmem_ptr_in_smem;
    };
    constexpr uint32_t kNumReusableSmemBytes = offsetof(SharedStorage, reduction);
    SharedStorage &shared_storage = *reinterpret_cast<SharedStorage*>(smem_buffer);

    // Local warps leave space in the send buffers for the block table.
    constexpr uint32_t kNumPullTokens = kClampedReLU2 and BLOCK_M == 16 ? 1 : kLocalDispatch ? 2 : kNumPullSlots;
    constexpr auto pull_layout = layout::inference::Data(kNumBytesPerPull);
    const auto smem_send_buffers = layout::inference::Buffer(
        pull_layout, kNumDispatchWarps, kNumPullTokens,
        static_cast<void*>(shared_storage.dispatch_send_buffer));

    // Tensor memory size
    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
    constexpr uint32_t kNumSFATmemCols = SF_BLOCK_M / 32;
    constexpr uint32_t kNumSFBTmemCols = SF_BLOCK_N / 32;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();
    constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFB = kNumAccumTmemCols + kNumSFATmemCols;
    DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    // A cluster sync is essential for 2CTA tensor memory allocation
    comm::cluster_sync_with_relaxed_arrive();

    // Initialization
    if (warp_idx == 0) {
        // Clean shared memory
        if (cute::elect_one_sync()) {
            // The bytes must be 8 bytes aligned
            ptx::st_shared_bulk(
                shared_storage.expert_token_count,
                math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment)
            );
        }
    } else if (warp_idx == 1) {
        // Init m-barriers for dispatch
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            shared_storage.dispatch_barriers[i].init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        // Init GEMM barriers
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++ i) {
                // Arrive at 2 CTAs, A + B
                shared_storage.full_barriers[i].init(2 * 2);
                shared_storage.empty_barriers[i].init(1);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++ i) {
                // Arrive at all CTAs
                shared_storage.tmem_full_barriers[i].init(1);
                // Arrive only at the leader CTA
                shared_storage.tmem_empty_barriers[i].init(2 * kNumEpilogueThreads);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++ i)
                shared_storage.combine_barriers[i].init(1);
            #pragma unroll
            for (uint32_t i = 0; i < kNumScheduleStages; ++ i) {
                shared_storage.task_info_full_barriers[i].init(1);
                shared_storage.task_info_empty_barriers[i].init(kNumScheduleConsumerThreads);
            }
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 3) {
        // Allocate tensor memory
        Allocator().allocate(kNumTmemCols, &shared_storage.tmem_ptr_in_smem);
    }
    cute::cluster_sync();

    // Wait for primary kernel completion
    cudaGridDependencySynchronize();

    // Task scheduler
    auto scheduler = mega_moe::inference::MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank,
        kNumSMs, kNumRanks,
        kNumRingBlocks, kNumLocalityDomains,
        kNumSharedExperts>(
            workspace,
            shared_storage.task_info_full_barriers,
            shared_storage.task_info_empty_barriers,
            shared_storage.task_infos
    );

    // MMA pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // The local block table and packed scales need a compiler memory barrier too.
    const auto sync_threads = [](const uint32_t num_threads, const uint32_t barrier_idx) {
        if constexpr (kClampedReLU2)
            asm volatile("barrier.sync %0, %1;" :: "r"(barrier_idx), "r"(num_threads) : "memory");
        else
            ptx::sync_aligned(num_threads, barrier_idx);
    };

    // Intra-SM Barrier indices
    constexpr uint32_t kDispatchBarrierIdx = kClampedReLU2 ? 1 : 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx = 3;
    constexpr uint32_t kRMSNormBarrierStartIdx = kEpilogueWGBarrierStartIdx + kNumEpilogueWarpgroups;
    DG_STATIC_ASSERT(kRMSNormBarrierStartIdx + kNumEpilogueWarps / 2 <= 16, "Too many RMSNorm barriers");

    DG_STATIC_ASSERT(not kLocalDispatch or kNumExperts == 4 * kNumDispatchThreads, "Invalid expert scan width");
    constexpr uint32_t kBlockTableBarrierIdx = kRMSNormBarrierStartIdx;
    constexpr uint32_t kPullBytes = kNumDispatchWarps * kNumPullTokens * kNumBytesPerPull;
    const auto offsets = reinterpret_cast<uint32_t*>(smem_buffer + offsetof(SharedStorage, dispatch_send_buffer) + kPullBytes);
    const auto warp_counts = offsets + kNumExperts;
    const auto block_count = warp_counts + kNumDispatchWarps;
    const auto blocks = reinterpret_cast<ushort2*>(block_count + 1);

    // NVLink barrier tags
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 1;

    // Adjust registers
    // NOTES: more experts per rank will cost more schedulers' registers
    constexpr bool kUseMoreEpilogueRegisters = kNumExpertsPerRank <= 64;
    constexpr uint32_t kNumDispatchRegisters = kUseMoreEpilogueRegisters ? 48 : 96;
    constexpr uint32_t kNumNonEpilogueRegisters = kUseMoreEpilogueRegisters ? 40 : 88;
    constexpr uint32_t kNumEpilogueRegisters = kUseMoreEpilogueRegisters ? 208 : 160;
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= 64512,
                     "Too many registers");

    // Workspace cleanup and combine use separate grid barriers.
    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;

    // Clamped ReLU^2 rejoins all warps before cleanup. Otherwise dispatch overlaps combine.
    const auto finish_l2 = [&]() {
        if constexpr (not kLocalDispatch)
            cutlass::arch::fence_view_async_shared();
        // L2 stores must be visible to combine before dispatch resets the workspace.
        comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(
            workspace, sm_idx, thread_idx, []() { __syncthreads(); });

        // Both CTAs must finish reading tensor memory before the allocating warps free it.
        if (warp_idx == 3)
            Allocator().free(0, kNumTmemCols);

        if constexpr (not kLocalDispatch) {
            if (sm_idx == 0 and thread_idx < kNumRanks) {
                // Peers may map the combine buffer at a different virtual address.
                if constexpr (kDistributedClampedReLU2)
                    asm volatile("fence.proxy.alias;" ::: "memory");
                ptx::red_add_rel_sys(sym_buffer.map(workspace.get_combine_ready_count_ptr(sym_buffer.rank_idx), thread_idx), uint64_t(1));
            }
            __syncthreads();
        }
    };

    const auto clean_workspace = [&]() {
        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if (sm_idx == 0) {
            // SM 0: clear expert send count and schedule task counters
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                *workspace.get_expert_send_count_ptr(i) = 0;
            if (warp_idx == 0 and cute::elect_one_sync()) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumDeviceLocalityDomains; ++ i) {
                    workspace.get_l1_task_count_ptr()[i] = workspace.get_l2_task_count_ptr()[i] = 0;
                    workspace.get_shared_l1_task_count_ptr()[i] = workspace.get_shared_l2_task_count_ptr()[i] = 0;
                }
            }
            __syncwarp();
            for (uint32_t i = thread_idx; i < workspace.num_shared_l2_pool_blocks; i += kNumDispatchThreads)
                *workspace.get_shared_l2_full_count_ptr(i) = 0;
            __syncwarp();
        } else if constexpr (kLocalDispatch) {
            const uint32_t num_blocks = *block_count;
            for (uint32_t i = (sm_idx - 1) * kNumDispatchThreads + thread_idx; i < num_blocks;
                 i += (kNumSMs - 1) * kNumDispatchThreads) {
                *workspace.get_l1_full_count_ptr(i) = 0;
                *workspace.get_l2_full_mask_ptr(i) = 0;
            }
        } else {
            // Other SMs: clean blocks
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                // Expert token count (cached at fetch time) before clearing
                const auto num_recv_tokens = scheduler.get_num_tokens(i);
                const auto num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

                // Compute expert pool block offset
                const auto expert_pool_block_offset = scheduler.get_pool_block_offset(i);

                // Wait read count ready
                sync_threads(kNumDispatchThreads, kDispatchBarrierIdx);

                // Clean expert token count, and add cumulative results
                DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                if (kClampedReLU2 ? thread_idx == 0 : warp_idx == 0) {
                    *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                } else if (warp_idx == 1) {
                    if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
                        ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                    __syncwarp();
                }

                // In the clamped path only the first logical block clears a reused slot.
                for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                    if (kClampedReLU2 and not kFitsInRing and expert_pool_block_offset + j >= kNumRingBlocks)
                        break;
                    *workspace.get_l1_full_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l1_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_full_mask_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                }
                __syncwarp();
            }
            // Clear used source slots and counts across dispatch warps
            for (uint32_t pair_idx = (sm_idx - 1) * kNumDispatchWarps + warp_idx;
                 pair_idx < kNumExperts; pair_idx += (kNumSMs - 1) * kNumDispatchWarps) {
                const auto count_ptr = workspace.get_expert_recv_count_ptr(pair_idx % kNumRanks, pair_idx / kNumRanks);
                // Empty experts skip the pull-side arrival wait
                uint64_t count;
                while (((count = ptx::ld_volatile(count_ptr)) >> 32) != 1);
                const uint32_t num_source_tokens = static_cast<uint32_t>(count);
                for (uint32_t source_idx = lane_idx; source_idx < num_source_tokens; source_idx += 32)
                    *workspace.get_src_token_topk_idx_ptr(pair_idx / kNumRanks, pair_idx % kNumRanks, source_idx) = 0;
                __syncwarp();
                if (not kClampedReLU2 or cute::elect_one_sync())
                    *count_ptr = 0;
            }
        }

        if constexpr (not kLocalDispatch) {
            // Wait for all ranks to finish cleaning
            comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                                 kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag>(
                workspace, sym_buffer, sm_idx, thread_idx,
                [=]() { sync_threads(kNumDispatchThreads, kDispatchBarrierIdx); },
                /* Before the NVLink barrier, there is a grid sync */ true,
                /* At the end of kernel does not need to sync */ false
            );
        }
    };

    if (kClampedReLU2 and warp_idx >= kNumDispatchWarps and warp_idx < kNumDispatchWarps + kNumMMANonEpilogueWarps)
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

    if (kLocalDispatch and warp_idx >= kNumDispatchWarps)
        sync_threads(kNumThreads, kBlockTableBarrierIdx);

    const auto release_slot = [](uint32_t* ptr) {
        if constexpr (kClampedReLU2)
            ptx::red_add_rel(ptr, 1u);
        else
            ptx::red_add(ptr, 1u);
    };
    const auto wait_l1_empty = [&](const uint32_t pool_token_idx) {
        const uint32_t pool_block_idx = pool_token_idx / BLOCK_M;
        const uint32_t target = (pool_block_idx / kNumRingBlocks) * (L1_SHAPE_N / BLOCK_N);
        if (kCheckRing and target > 0) {
            const auto empty_ptr = workspace.get_l1_empty_count_ptr(pool_block_idx % kNumRingBlocks);
            while (ptx::ld_acq(empty_ptr) < target);
            if constexpr (kClampedReLU2)
                ptx::fence_async_global();
        }
    };

    uint32_t local_task_idx = sm_idx / 2;
    const auto next_task = [&](task_info_t& info) {
        if constexpr (not kLocalDispatch) {
            return scheduler.get_next_task(info);
        } else {
            using Phase = mega_moe::inference::BlockPhase;
            constexpr uint32_t kL1 = L1_SHAPE_N / (2 * BLOCK_N);
            constexpr uint32_t kL2 = L2_SHAPE_N / (2 * BLOCK_N);
            const uint32_t n = *block_count;
            const uint32_t t = local_task_idx;
            if (t >= n * (kL1 + kL2))
                return false;
            local_task_idx += kNumSMs / 2;

            // Feed one L2 wave, then interleave its consumers with new L1 tiles.
            const uint32_t lead = cute::min(n, math::ceil_div(kNumSMs / 2, kL2));
            const uint32_t head = lead * kL1;
            const uint32_t tail = n * (kL1 + kL2) - lead * kL2;
            bool l1;
            uint32_t block, cluster;
            if (t < head) {
                l1 = true;
                block = t / kL1;
                cluster = t % kL1;
            } else if (t >= tail) {
                l1 = false;
                block = n - lead + (t - tail) / kL2;
                cluster = (t - tail) % kL2;
            } else {
                const uint32_t col = (t - head) % (kL1 + kL2);
                l1 = col >= kL2;
                block = (t - head) / (kL1 + kL2) + (l1 ? lead : 0);
                cluster = l1 ? col - kL2 : col;
            }
            const auto [expert, rows] = blocks[block];
            if (l1 and cluster == 0 and thread_idx == kNumDispatchThreads and is_leader_cta and
                cumulative_local_expert_recv_stats != nullptr)
                ptx::red_add(cumulative_local_expert_recv_stats + expert, static_cast<int>(rows));
            info = task_info_t(l1 ? Phase::Linear1 : Phase::Linear2, expert, 0,
                               cluster, block, rows, l1 ? L1_SHAPE_N : L2_SHAPE_N, l1 ? L1_SHAPE_K : L2_SHAPE_K);
            return true;
        }
    };

    // Different warp roles
    if (warp_idx < kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();

        // Dispatch warps
        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kNumActivateLanes = kNumPullTokensPerWarp * kNumTopk;
        const auto read_topk_idx = [&](const auto& process) {
            // TODO: figure out better unrolling
            // Now, `unroll` is better than `unroll 8`
            #pragma unroll
            for (uint32_t i = ((kReplicateCounts ? 0 : sm_idx) * kNumDispatchWarps + warp_idx) * kNumPullTokensPerWarp;
                 i < num_tokens;
                 i += (kReplicateCounts ? 1 : kNumSMs) * kNumDispatchWarps * kNumPullTokensPerWarp) {
                // Allocate slots for each token-topk
                int expert_idx = -1;
                if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
                    expert_idx = static_cast<int>(
                        buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[i * kNumTopk + lane_idx]);
                    if (expert_idx >= 0)
                        process(i * kNumTopk + lane_idx, expert_idx);
                }
                __syncwarp();
            }
        };

        const uint32_t num_routes = num_tokens * kNumTopk;
        const bool single_warp = kReplicateCounts and num_routes <= 32;
        const uint32_t count_sms = cute::min(kNumSMs, math::ceil_div(num_tokens, kNumDispatchWarps * kNumPullTokensPerWarp));
        // Even an empty rank must publish its zero counts.
        const uint32_t active_sms = kLocalDispatch ? count_sms :
            kDistributedClampedReLU2 ? cute::max(count_sms, 1u) : kNumSMs;
        const bool active = not kClampedReLU2 or sm_idx < active_sms;
        if (not single_warp and (kReplicateCounts or active)) {
            // Count experts' tokens
            read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
               atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
            });
            sync_threads(kNumDispatchThreads, kDispatchBarrierIdx);
        }
        if (not kReplicateCounts and active) {
            // Publish all input rows before any peer sees the count for its experts.
            if constexpr (kDistributedClampedReLU2)
                asm volatile("fence.acq_rel.sys;" ::: "memory");
            // Get SM offsets; the last SM publishes the expert's total count to its owner rank
            #pragma unroll
            for (uint32_t expert_idx = thread_idx; expert_idx < kNumExperts; expert_idx += kNumDispatchThreads) {
                const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(shared_storage.expert_token_count[expert_idx]);
                const auto old_status = kDistributedClampedReLU2 and active_sms == 1 ? 0ull :
                    ptx::atomic_add(workspace.get_expert_send_count_ptr(expert_idx), send_value);
                shared_storage.expert_token_count[expert_idx] = static_cast<uint32_t>(old_status);
                if (not kLocalDispatch and static_cast<uint32_t>(old_status >> 32) == active_sms - 1) {
                    const auto dst_rank_idx = expert_idx / kNumExpertsPerRank, dst_local_expert_idx = expert_idx % kNumExpertsPerRank;
                    const auto expert_status = (1ull << 32) | static_cast<uint32_t>(old_status + send_value);
                    ptx::st_relaxed_sys(
                        sym_buffer.map(workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx), dst_rank_idx),
                        expert_status);
                    ptx::red_add_relaxed_sys(
                        sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                        expert_status);
                }
            }
            sync_threads(kNumDispatchThreads, kDispatchBarrierIdx);

            // Write source indices (~2 us with 512 tokens)
            read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
                const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
                const auto dst_slot_idx = atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
                const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                    expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
                ptx::st_relaxed_sys(sym_buffer.map(dst_ptr, dst_rank_idx), token_topk_idx + 1);
            });
        }

        if constexpr (kLocalDispatch) {
            if (single_warp) {
                // Compact masked routes without publishing a histogram or waiting for other SMs.
                if (warp_idx == 0) {
                    const int expert = lane_idx < num_routes ?
                        static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[lane_idx]) : -1;
                    const uint32_t mask = __ballot_sync(0xffffffff, expert >= 0);
                    if (expert >= 0) {
                        const uint32_t block = __popc(mask & ((1u << lane_idx) - 1));
                        blocks[block] = make_ushort2(expert, 1);
                        offsets[block] = lane_idx;
                    }
                    if (lane_idx == 0)
                        *block_count = __popc(mask);
                }
            } else {
                // Each lane owns four consecutive experts, with one warp scan across their block totals.
                uint64_t counts[4];
                #pragma unroll
                for (uint32_t i = 0; i < 4; ++ i)
                    counts[i] = kReplicateCounts ? shared_storage.expert_token_count[thread_idx * 4 + i] :
                        ptx::ld_volatile(workspace.get_expert_send_count_ptr(thread_idx * 4 + i));
                uint32_t total = 0;
                #pragma unroll
                for (uint32_t i = 0; i < 4; ++ i) {
                    while (not kReplicateCounts and (counts[i] >> 32) != active_sms)
                        counts[i] = ptx::ld_volatile(workspace.get_expert_send_count_ptr(thread_idx * 4 + i));
                    total += math::ceil_div(static_cast<uint32_t>(counts[i]), BLOCK_M);
                }
                const uint32_t prefix = math::warp_inclusive_sum(total, lane_idx);
                if (lane_idx == 31)
                    warp_counts[warp_idx] = prefix;
                sync_threads(kNumDispatchThreads, kDispatchBarrierIdx);
                uint32_t offset = prefix - total;
                #pragma unroll
                for (uint32_t i = 0; i < kNumDispatchWarps; ++ i)
                    if (i < warp_idx)
                        offset += warp_counts[i];
                #pragma unroll
                for (uint32_t i = 0; i < 4; ++ i) {
                    const uint32_t expert = thread_idx * 4 + i;
                    offsets[expert] = offset;
                    const uint32_t rows = static_cast<uint32_t>(counts[i]);
                    for (uint32_t j = 0; j < rows; j += BLOCK_M)
                        blocks[offset ++] = make_ushort2(expert, cute::min(rows - j, BLOCK_M));
                }
                if (thread_idx == kNumDispatchThreads - 1)
                    *block_count = offset;
            }
            sync_threads(kNumThreads, kBlockTableBarrierIdx);
        } else {
            scheduler.fetch_expert_recv_count();
            if constexpr (kDistributedClampedReLU2)
                ptx::fence_async_global();
            if constexpr (not kClampedReLU2)
                ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        }
        const uint32_t num_blocks = kLocalDispatch ? *block_count : 0;

        // Pull token data and SF from the remote ranks into the local ring buffer
        uint32_t pull_mbarrier_phase = 0, num_pull_tokens = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx);
        const auto pull_mbarrier = &shared_storage.dispatch_barriers[warp_idx];
        const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();

        // Per-rank counts for current expert (re-loaded when expert changes)
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int current_expert_idx = -1;
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;
        uint32_t expert_block_m = 0;

        // A batch pulls one whole token per lane, unless a token is wider than one pull: then a batch is one token
        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
        constexpr uint32_t kNumChunks = kHidden / kNumBytesPerPull;
        constexpr uint32_t kNumSFUint32 = kHidden / 128;
        constexpr uint32_t kNumSFIters = math::constexpr_ceil_div(kNumPullTokens * kNumSFUint32, 32u);
        DG_STATIC_ASSERT(0 < kNumPullTokens and kNumPullTokens <= 32, "Invalid pull tokens");
        DG_STATIC_ASSERT(kNumChunks * kNumBytesPerPull == kHidden, "kNumBytesPerPull must divide hidden");
        DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % 128 == 0, "Invalid SF");
        DG_STATIC_ASSERT(kNumChunks == 1 or kNumPullTokens == 1, "A multi-token batch requires one chunk");

        // One batched lane owns one token: remote rank, saved source index, pool token and M-block tail flag
        uint32_t stored_rank_idx = 0, stored_pool_token_idx = 0;
        uint32_t stored_src_token_topk_idx = 0;
        bool stored_is_last_token_in_block = false;

        // Single-token values are uniform; wider batches broadcast from their owner lanes.
        const auto get_stored_value = [&](const auto& value, const uint32_t pull_token_idx) {
            return kNumPullTokens == 1 ? value : ptx::exchange(value, pull_token_idx);
        };
        const auto batched_pull = [&]() {
            const uint32_t num_current_pull_tokens = kNumPullTokens == 1 ? 1u : num_pull_tokens;
            const uint32_t src_token_topk_idx = stored_src_token_topk_idx;
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;
            const auto src_base_ptr = sym_buffer.map(
                buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), stored_rank_idx);

            // Match the original single-token ring wait before issuing its chunks.
            if constexpr (kNumPullTokens == 1)
                wait_l1_empty(stored_pool_token_idx);
            const auto issue_pull = [&](const uint32_t chunk_idx, const uint32_t pull_token_idx, void* src_ptr) {
                ptx::tma_load_1d(
                    pull_buffer.get_data_buffer(pull_token_idx).get_base_ptr(),
                    math::advance_ptr(src_ptr, chunk_idx * kNumBytesPerPull), pull_mbarrier, kNumBytesPerPull);
            };
            const auto issue_pull_store = [&](const uint32_t chunk_idx, const uint32_t pull_token_idx) {
                const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).get_base_ptr();
                uint32_t chunk_phase = pull_mbarrier_phase ^ (chunk_idx & 1u);
                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, chunk_phase);
                ptx::tma_store_1d(
                    math::advance_ptr(dst_base_ptr, chunk_idx * kNumBytesPerPull),
                    pull_buffer.get_data_buffer(pull_token_idx).get_base_ptr(), kNumBytesPerPull);
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
            };

            if constexpr (kNumPullTokens == 1) {
                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t chunk_idx = 0; chunk_idx < kNumChunks; ++ chunk_idx) {
                        issue_pull(chunk_idx, 0, src_base_ptr);
                        ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
                        if (chunk_idx + 1 < kNumChunks)
                            issue_pull_store(chunk_idx, 0);
                    }
                }
            } else {
                // Broadcast one address, then issue TMA from the elected thread.
                #pragma unroll
                for (uint32_t pull_token_idx = 0; pull_token_idx < kNumPullTokens; ++ pull_token_idx) {
                    const auto src_ptr = ptx::exchange(src_base_ptr, pull_token_idx);
                    if (cute::elect_one_sync()) {
                        if (pull_token_idx < num_current_pull_tokens)
                            issue_pull(0, pull_token_idx, src_ptr);
                    }
                    __syncwarp();
                }
                if (cute::elect_one_sync())
                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, num_current_pull_tokens * kNumBytesPerPull);
            }
            __syncwarp();

            if constexpr (kNumPullTokens > 1) {
                if (lane_idx < num_current_pull_tokens)
                    wait_l1_empty(stored_pool_token_idx);
                __syncwarp();
            }

            // Read weights early and consume them after the independent data/SF work.
            const float weight = kWeightInCombine ? 1.0f : (
                (kNumPullTokens == 1 or lane_idx < num_current_pull_tokens) ? *sym_buffer.map(
                    buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx, stored_rank_idx) : 0.0f);

            // Copy packed SFs cooperatively; a single token already has a column index.
            #pragma unroll
            for (uint32_t sf_batch_idx = 0; sf_batch_idx < kNumSFIters; ++ sf_batch_idx) {
                const uint32_t sf_idx = sf_batch_idx * 32 + lane_idx;
                const uint32_t pull_token_idx = sf_idx / kNumSFUint32;
                const uint32_t sf_col_idx = kNumPullTokens == 1 ? sf_idx : sf_idx % kNumSFUint32;
                const uint32_t rank_idx = get_stored_value(stored_rank_idx, pull_token_idx);
                const uint32_t token_idx = get_stored_value(src_token_idx, pull_token_idx);
                const uint32_t pool_token_idx = get_stored_value(stored_pool_token_idx, pull_token_idx);
                if (sf_idx < num_current_pull_tokens * kNumSFUint32) {
                    const auto remote_sf_ptr = sym_buffer.map(
                        buffer.input_sf_buffer.get_data_buffer(token_idx).get_base_ptr<uint32_t>(), rank_idx);
                    const uint32_t ring_block_idx = (pool_token_idx / BLOCK_M) % kNumRingBlocks;
                    const uint32_t sf_ring_token_idx = ring_block_idx * SF_BLOCK_M + transform_sf_token_idx_in_block(pool_token_idx % BLOCK_M);
                    local_sf_ptr[static_cast<uint64_t>(sf_col_idx) * kNumSFRingTokens + sf_ring_token_idx] = remote_sf_ptr[sf_col_idx];
                }
            }
            __syncwarp();

            // Keep single-token metadata and its last store in the same elected block.
            if constexpr (kNumPullTokens == 1) {
                if (cute::elect_one_sync()) {
                    if constexpr (not kWeightInCombine)
                        *buffer.l1_topk_weights_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = weight;
                    *workspace.get_token_src_metadata_ptr(stored_pool_token_idx) =
                        layout::inference::TokenSrcMetadata(stored_rank_idx, src_token_idx, src_topk_idx);
                    issue_pull_store(kNumChunks - 1, 0);
                }
            } else {
                if (lane_idx < num_current_pull_tokens) {
                    if constexpr (not kWeightInCombine)
                        *buffer.l1_topk_weights_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = weight;
                    *workspace.get_token_src_metadata_ptr(stored_pool_token_idx) =
                        layout::inference::TokenSrcMetadata(stored_rank_idx, src_token_idx, src_topk_idx);
                }
                __syncwarp();
                const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).get_base_ptr();
                #pragma unroll
                for (uint32_t pull_token_idx = 0; pull_token_idx < kNumPullTokens; ++ pull_token_idx) {
                    const auto dst_ptr = ptx::exchange(dst_base_ptr, pull_token_idx);
                    if (cute::elect_one_sync()) {
                        uint32_t batch_phase = pull_mbarrier_phase;
                        ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, batch_phase);
                        if (pull_token_idx < num_current_pull_tokens) {
                            ptx::tma_store_1d(dst_ptr,
                                pull_buffer.get_data_buffer(pull_token_idx).get_base_ptr(), kNumBytesPerPull);
                        }
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }
            }
            // Drain every elected issuer before publishing readiness.
            ptx::tma_store_wait<0>();
            __syncwarp();
            if (kNumPullTokens == 1 ? cute::elect_one_sync() : lane_idx < num_current_pull_tokens) {
                // The last valid token also accounts for the block's padding
                ptx::red_add_rel(workspace.get_l1_full_count_ptr((stored_pool_token_idx / BLOCK_M) % kNumRingBlocks),
                    stored_is_last_token_in_block ? BLOCK_M - (stored_pool_token_idx % BLOCK_M) : 1u);
            }
            __syncwarp();
            pull_mbarrier_phase ^= kNumChunks & 1u;
            num_pull_tokens = 0;
        };

        for (uint32_t token_idx = sm_idx * kNumDispatchWarps + warp_idx; ; token_idx += kNumGlobalWarps) {
            if constexpr (kReplicateCounts) {
                if (single_warp) {
                    if (token_idx >= num_blocks)
                        break;
                    stored_pool_token_idx = token_idx * BLOCK_M;
                    stored_src_token_topk_idx = offsets[token_idx];
                    stored_is_last_token_in_block = true;
                } else {
                    if (token_idx >= num_routes)
                        break;
                    const int expert = static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx]);
                    if (expert < 0)
                        continue;
                    uint32_t row = 0;
                    if (lane_idx == 0)
                        row = static_cast<uint32_t>(ptx::atomic_add(workspace.get_expert_send_count_ptr(expert), 1ull));
                    row = ptx::exchange(row, 0);
                    stored_pool_token_idx = offsets[expert] * BLOCK_M + row;
                    stored_src_token_topk_idx = token_idx;
                    stored_is_last_token_in_block = row + 1 == shared_storage.expert_token_count[expert];
                }
                batched_pull();
                continue;
            } else if constexpr (kLocalDispatch) {
                constexpr uint32_t kWarpsPerBlock = BLOCK_M / kNumPullTokens;
                const uint32_t block = token_idx / kWarpsPerBlock;
                if (block >= num_blocks)
                    break;
                const auto [expert, valid_m] = blocks[block];
                const uint32_t begin = token_idx % kWarpsPerBlock * kNumPullTokens;
                if (begin >= valid_m)
                    continue;
                num_pull_tokens = cute::min(kNumPullTokens, valid_m - begin);
                if (lane_idx < num_pull_tokens) {
                    stored_pool_token_idx = block * BLOCK_M + begin + lane_idx;
                    stored_is_last_token_in_block = begin + lane_idx + 1 == valid_m;
                    const uint32_t idx = stored_pool_token_idx - offsets[expert] * BLOCK_M;
                    auto ptr = workspace.get_src_token_topk_idx_ptr(expert, 0, idx);
                    while ((stored_src_token_topk_idx = ptx::ld_volatile(ptr)) == 0);
                    *ptr = 0;
                    -- stored_src_token_topk_idx;
                }
                __syncwarp();
                batched_pull();
                continue;
            }

            // Advance expert until within the range
            int old_expert_idx = current_expert_idx;
            while (token_idx >= expert_end_idx) {
                if (++ current_expert_idx >= kNumExpertsPerRank)
                    break;

                // Update pool block offset for the new expert
                expert_pool_block_offset += math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);

                // Move start and end to the next expert
                expert_start_idx = expert_end_idx;
                expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
            }

            // Finish all tokens
            if (current_expert_idx >= kNumExpertsPerRank) {
                if (num_pull_tokens > 0)
                    batched_pull();
                break;
            }

            // Load per-rank counts when expert changes
            if (old_expert_idx != current_expert_idx) {
                old_expert_idx = current_expert_idx;
                expert_block_m = scheduler.get_expert_block_m(current_expert_idx);
                // A rank's slot may land after its contribution to the sum; wait for its arrival word
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    uint64_t value = 0;
                    while (j < kNumRanks and ((value = ptx::ld_volatile(workspace.get_expert_recv_count_ptr(j, current_expert_idx))) >> 32) != 1);
                    stored_rank_count[i] = static_cast<uint32_t>(value);
                }
                __syncwarp();
            }

            // Round-robin rank selection via iterative min-peeling
            uint32_t current_rank_in_expert_idx;
            uint32_t remaining[kNumRanksPerLane];
            #pragma unroll
            for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                remaining[i] = stored_rank_count[i];
            uint32_t offset = 0;
            uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            uint32_t slot_idx = token_idx_in_expert;
            uint32_t token_idx_in_rank;
            while (true) {
                // Compute active count and min across all ranks
                // NOTES: reduce within each lane first, then warp-reduce once
                uint32_t num_actives_in_lane = 0;
                uint32_t min_in_lane = 0xffffffff;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    num_actives_in_lane += remaining[i] > 0;
                    if (remaining[i] > 0)
                        min_in_lane = cute::min(min_in_lane, remaining[i]);
                }
                const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);

                // Hit in the current round
                const uint32_t num_round_tokens = length * num_active_ranks;
                if (slot_idx < num_round_tokens) {
                    const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                    uint32_t num_seen_ranks = 0;
                    current_rank_in_expert_idx = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                        const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                        const uint32_t num_active_lanes = __popc(mask);
                        if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                            current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                        num_seen_ranks += num_active_lanes;
                    }
                    token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                    break;
                }

                // Move into the next round
                slot_idx -= num_round_tokens;
                offset += length;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                    remaining[i] -= cute::min(remaining[i], length);
            }

            // Keep one token descriptor per lane; flush the batch once every stage slot is claimed
            if (kNumPullTokens == 1 or lane_idx == num_pull_tokens) {
                stored_rank_idx = current_rank_in_expert_idx;
                // Source slots are published independently of the counts.
                uint32_t source;
                while ((source = ptx::ld_volatile(workspace.get_src_token_topk_idx_ptr(
                    current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank))) == 0);
                stored_src_token_topk_idx = source - 1;
                const uint32_t expert_m_block_idx = token_idx_in_expert / expert_block_m;
                const uint32_t token_idx_in_block = token_idx_in_expert % expert_block_m;
                stored_pool_token_idx = (expert_pool_block_offset + expert_m_block_idx) * BLOCK_M + token_idx_in_block;
                // The expert may end before the block is full
                stored_is_last_token_in_block = token_idx_in_block + 1 == expert_block_m or
                                                token_idx + 1 == expert_end_idx;
            }
            if constexpr (kNumPullTokens == 1) {
                batched_pull();
            } else {
                __syncwarp();
                if (++ num_pull_tokens == kNumPullTokens)
                    batched_pull();
            }
        }

        if constexpr (not kClampedReLU2) {
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
            clean_workspace();
        }
    } else if (warp_idx == kNumDispatchWarps) {
        if constexpr (not kClampedReLU2)
            cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for tokens with SFA
        task_info_t task_info;
        while (next_task(task_info)) {
            const auto num_tma_rows = task_info.get_umma_aligned_valid_m() / 2;
            auto tensor_map_a_ptr = task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 ? &tensor_map_l1_acts :
                                    task_info.block_phase == mega_moe::inference::BlockPhase::Linear2 ? &tensor_map_l2_acts :
                                    task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts :
                                  /*task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts;
            if (num_tma_rows < LOAD_BLOCK_M)
                tensor_map_a_ptr = &partial_act_maps.maps[static_cast<uint32_t>(task_info.block_phase) - 1]
                    [num_tma_rows / layout::inference::MegaMoEPartialActMaps::kRowStep - 1];
            const auto tensor_map_sfa_ptr = task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 ? &tensor_map_l1_acts_sf :
                                            task_info.block_phase == mega_moe::inference::BlockPhase::Linear2 ? &tensor_map_l2_acts_sf :
                                            task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts_sf :
                                          /*task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts_sf;
            const auto num_k_blocks = math::ceil_div(task_info.shape_k, get_block_k(task_info));

            // Compute pool block offset for this expert
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;

            // Wait the entire token arrival
            if (task_info.block_phase == mega_moe::inference::BlockPhase::Linear1) {
                const auto ptr = workspace.get_l1_full_count_ptr(block_idx);
                const auto num_expected_tokens = BLOCK_M * (pool_block_idx / kNumRingBlocks + 1);
                while (ptx::ld_acq(ptr) != num_expected_tokens);
                ptx::fence_async_global();
            } else if (kClampedReLU2 and task_info.block_phase == mega_moe::inference::BlockPhase::Linear2) {
                // All previous L1 producers must flip their mask bits before L2 tests the next parity.
                wait_l1_empty(pool_block_idx * BLOCK_M);
            } else if (task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2) {
                const auto ptr = workspace.get_shared_l2_full_count_ptr(block_idx);
                const auto num_expected_blocks = SHARED_L2_SHAPE_K / L1_OUT_BLOCK_N;
                while (ptx::ld_acq(ptr) != num_expected_blocks);
                ptx::fence_async_global();
            }

            L2KBlockDependency l2_k_block_dependency(workspace.get_l2_full_mask_ptr(ring_block_idx), pool_block_idx / kNumRingBlocks);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                if (task_info.block_phase == mega_moe::inference::BlockPhase::Linear2)
                    l2_k_block_dependency.wait(k_block_idx);

                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute token offsets from block index
                uint32_t m_idx = block_idx * BLOCK_M;
                uint32_t k_idx = k_block_idx * BLOCK_K;
                const uint32_t sfa_m_idx = block_idx * SF_BLOCK_M;
                uint32_t sfa_k_idx = k_block_idx * (BLOCK_K / 128);

                // Add 2 CTA offsets for non-leader CTA
                if (not is_leader_cta)
                    m_idx += num_tma_rows;

                // TMA copy tokens and SFA, then arrive at full barrier
                if (cute::elect_one_sync()) {
                    if (kSharedBF16 and task_info.is_shared()) {
                        // BF16 shared tokens: the same tile bytes, no SFA
                        tma::copy<SHARED_BLOCK_K, LOAD_BLOCK_M, kSwizzleAMode, shared_bf16_t>(
                            tensor_map_a_ptr, &shared_storage.full_barriers[stage_idx],
                            reinterpret_cast<shared_bf16_t*>(shared_storage.smem_a[stage_idx]), k_block_idx * SHARED_BLOCK_K, m_idx, 2);
                        if (is_leader_cta) {
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                                2 * (num_tma_rows * SHARED_BLOCK_K * sizeof(shared_bf16_t)));
                        } else {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    } else {
                        tma::copy<BLOCK_K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(
                            tensor_map_a_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_a[stage_idx], k_idx, m_idx, 2);
                        tma::copy<SF_BLOCK_M, 1, 0>(
                            tensor_map_sfa_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfa[stage_idx], sfa_m_idx, sfa_k_idx, 2);
                        if (is_leader_cta) {
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                                2 * (num_tma_rows * BLOCK_K * sizeof(a_dtype_t) + sizeof(SharedStorage::smem_sfa[0])));
                        } else {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    }
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 1) {
        if constexpr (not kClampedReLU2)
            cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for weights with SF
        task_info_t task_info;
        while (next_task(task_info)) {
            const auto tensor_map_b_ptr = task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 ? &tensor_map_l1_weights :
                                          task_info.block_phase == mega_moe::inference::BlockPhase::Linear2 ? &tensor_map_l2_weights :
                                          task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights :
                                        /*task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights;
            const auto tensor_map_sfb_ptr = task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 ? &tensor_map_l1_weights_sf :
                                            task_info.block_phase == mega_moe::inference::BlockPhase::Linear2 ? &tensor_map_l2_weights_sf :
                                            task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights_sf :
                                          /*task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights_sf;

            const auto shape_k = task_info.shape_k;
            const auto shape_n = task_info.shape_n;
            const auto shape_sfb_k = math::ceil_div(shape_k, kGranK * 4u);
            const auto n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const auto num_k_blocks = math::ceil_div(shape_k, get_block_k(task_info));

            const uint32_t half_n = shape_n / 2, n_idx = n_block_idx * BLOCK_N, half_idx = n_idx >= half_n;
            const uint32_t half_n_idx = n_idx - half_idx * half_n, expert_idx = task_info.is_shared() ? 0 : task_info.local_expert_idx;

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute weight offset
                uint32_t k_idx = k_block_idx * BLOCK_K;
                uint32_t sfb_n_idx = n_block_idx * BLOCK_N;
                uint32_t sfb_k_idx = task_info.is_shared() ? k_block_idx * (BLOCK_K / 128) : task_info.local_expert_idx * shape_sfb_k + k_block_idx * (BLOCK_K / 128);

                // TMA copy weights with SF
                if (cute::elect_one_sync()) {
                    if (kSharedBF16 and task_info.is_shared()) {
                        // BF16 shared weights: the same tile bytes, no SFB
                        tma::copy_nd<SHARED_BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, shared_bf16_t, 4>(
                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx],
                            reinterpret_cast<shared_bf16_t*>(shared_storage.smem_b[stage_idx]),
                            2, k_block_idx * SHARED_BLOCK_K, half_n_idx, half_idx, expert_idx);
                        if (is_leader_cta) {
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(sizeof(SharedStorage::smem_b[0]) * 2);
                        } else {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    } else if (task_info.is_shared()) {
                        tma::copy_nd<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, shared_b_dtype_t, 4>(
                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], reinterpret_cast<shared_b_dtype_t*>(shared_storage.smem_b[stage_idx]), 2, k_idx, half_n_idx, half_idx, expert_idx);
                        tma::copy<BLOCK_N, 1, 0>(
                            tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                        if (is_leader_cta) {
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(sizeof(SharedStorage::smem_b[0]) * 2 + sizeof(SharedStorage::smem_sfb[0]) * 2);
                        } else {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    } else {
                        if constexpr (kUseTrtllmWeights) {
                            // Maps `(K, 4, 8, N / 32, E)` and `(4, 4, 8, K / 128, E * N / 128)` undo TRT's 32-row shuffle
                            tma::copy_nd<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t, 5>(
                                tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], 2,
                                k_idx, 0u, 0u, n_idx / 32, expert_idx);
                            cute::SM100_TMA_2SM_LOAD_5D::copy(
                                tensor_map_sfb_ptr, reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]),
                                static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL), shared_storage.smem_sfb[stage_idx],
                                0u, 0u, 0u, k_block_idx * (BLOCK_K / 128), (expert_idx * shape_n + n_idx) / 128);
                        } else {
                            constexpr auto kWeightHint = static_cast<uint64_t>(kClampedReLU2 and BLOCK_M == 16 ?
                                cute::TMA::CacheHintSm100::EVICT_FIRST : cute::TMA::CacheHintSm100::EVICT_NORMAL);
                            tma::copy_nd<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t, 4, kWeightHint>(
                                tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], 2, k_idx, half_n_idx, half_idx, expert_idx);
                            tma::copy<BLOCK_N, 1, 0, uint32_t, false, kWeightHint>(
                                tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                        }
                        if (is_leader_cta) {
                            constexpr uint32_t kNumWeightBytes = sizeof(SharedStorage::smem_b[0]) * 2 /
                                (kIsWeightFP8 ? 1 : 2);
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(kNumWeightBytes + sizeof(SharedStorage::smem_sfb[0]) * 2);
                        } else {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    }
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 2) {
        if constexpr (not kClampedReLU2)
            cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM MMA issue warp (only the leader CTA will run)
        if (is_leader_cta) {
            // Make instruction descriptor with block scaling
            // NOTES: always swap A/B
            auto routed_instr_desc = cute::UMMA::make_instr_desc_block_scaled<
                    weight_dtype_t, a_dtype_t, float, cutlass::float_ue8m0_t,
                    UMMA_M, UMMA_N,
                    cute::UMMA::Major::K, cute::UMMA::Major::K
                >();
            auto shared_instr_desc = cute::UMMA::make_instr_desc_block_scaled<
                shared_b_dtype_t, a_dtype_t, float, cutlass::float_ue8m0_t,
                UMMA_M, UMMA_N,
                cute::UMMA::Major::K, cute::UMMA::Major::K
            >();
            auto sf_desc = mma::sm100::make_sf_desc(nullptr);

            DG_STATIC_ASSERT(sizeof(weight_dtype_t) == sizeof(shared_b_dtype_t), "Weight SMEM descriptors must use identical addressing");
            DG_STATIC_ASSERT(kNumStages <= 32, "Too many stages");
            auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, UMMA_BLOCK_K, kSwizzleAMode>(shared_storage.smem_a[0], 0, 0);
            auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, UMMA_BLOCK_K, kSwizzleBMode>(shared_storage.smem_b[0], 0, 0);
            const uint32_t a_desc_lo = a_desc.lo;
            const uint32_t b_desc_lo = b_desc.lo;

            // BF16 shared experts: `kind::f16` descriptors over the same tiles
            auto shared_bf16_instr_desc = cute::UMMA::make_instr_desc<
                shared_bf16_t, shared_bf16_t, float,
                UMMA_M, UMMA_N,
                cute::UMMA::Major::K, cute::UMMA::Major::K
            >();
            auto shared_bf16_a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, SHARED_BLOCK_K, kSwizzleAMode>(
                reinterpret_cast<shared_bf16_t*>(shared_storage.smem_a[0]), 0, 0);
            auto shared_bf16_b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, SHARED_BLOCK_K, kSwizzleBMode>(
                reinterpret_cast<shared_bf16_t*>(shared_storage.smem_b[0]), 0, 0);
            const uint32_t shared_bf16_a_desc_lo = shared_bf16_a_desc.lo;
            const uint32_t shared_bf16_b_desc_lo = shared_bf16_b_desc.lo;

            // Checks for MMA instructions
            DG_STATIC_ASSERT((UMMA_M == 64  and UMMA_N %  8 == 0 and  8 <= UMMA_N and UMMA_N <= 256) or
                             (UMMA_M == 128 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256) or
                             (UMMA_M == 256 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256),
                             "Invalid MMA instruction shape");

            // Persistently schedule over blocks
            uint32_t current_iter_idx = 0;
            task_info_t task_info;
            while (next_task(task_info)) {
                const auto num_k_blocks = task_info.shape_k / get_block_k(task_info);
                const bool is_shared_bf16_task = kSharedBF16 and task_info.is_shared();

                // Dynamic update of UMMA N based on effective M
                auto& instr_desc = (not kSharedBF16 and task_info.is_shared()) ? shared_instr_desc : routed_instr_desc;
                if (is_shared_bf16_task) {
                    mma::sm100::update_instr_desc_with_umma_n(shared_bf16_instr_desc, task_info.get_umma_aligned_valid_m());
                } else {
                    mma::sm100::update_instr_desc_with_umma_n(instr_desc, task_info.get_umma_aligned_valid_m());
                }
                const auto shared_bf16_runtime_instr_desc = static_cast<uint64_t>(static_cast<uint32_t>(shared_bf16_instr_desc)) << 32;

                // Wait tensor memory empty barrier arrival
                const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
                const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
                shared_storage.tmem_empty_barriers[accum_stage_idx].wait(accum_phase ^ 1);
                ptx::tcgen05_after_thread_sync();

                // Empty barrier arrival
                auto empty_barrier_arrive = [&](const bool& do_tmem_full_arrive) {
                    auto umma_arrive = [](const uint64_t* barrier) {
                        constexpr uint16_t kCTAMask = (1 << 2) - 1;
                        cutlass::arch::umma_arrive_multicast_2x1SM(barrier, kCTAMask);
                    };
                    umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.empty_barriers[stage_idx]));

                    // NOTES: the tensor memory accumulator pipeline has nothing to do with multicasting
                    if (do_tmem_full_arrive)
                        umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.tmem_full_barriers[accum_stage_idx]));
                    __syncwarp();
                };

                // Launch MMAs
                #pragma unroll 2
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    // Wait TMA load completion
                    shared_storage.full_barriers[stage_idx].wait(phase);
                    ptx::tcgen05_after_thread_sync();

                    if (is_shared_bf16_task) {
                        // BF16 shared expert: plain `kind::f16` MMA, no UTCCP/SF
                        const uint32_t shared_a_desc_base_lo = shared_bf16_a_desc_lo + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16;
                        const uint32_t shared_b_desc_base_lo = shared_bf16_b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16;
                        if (cute::elect_one_sync()) {
                            #pragma unroll
                            for (uint32_t k = 0; k < SHARED_BLOCK_K / SHARED_UMMA_K; ++ k) {
                                shared_bf16_a_desc.lo = mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K, LOAD_BLOCK_M, kSwizzleAMode, shared_bf16_t>(shared_a_desc_base_lo, 0, k * SHARED_UMMA_K);
                                shared_bf16_b_desc.lo = mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K, LOAD_BLOCK_N, kSwizzleBMode, shared_bf16_t>(shared_b_desc_base_lo, 0, k * SHARED_UMMA_K);
                                ptx::SM100_MMA_F16BF16_2x1SM_SS::fma(
                                    shared_bf16_b_desc, shared_bf16_a_desc, accum_stage_idx * UMMA_N,
                                    k_block_idx > 0 or k > 0, shared_bf16_runtime_instr_desc);
                            }
                        }
                        __syncwarp();

                        // Commit to the mbarrier object
                        empty_barrier_arrive(k_block_idx == num_k_blocks - 1);
                        continue;
                    }

                    const uint32_t a_desc_base_lo = a_desc_lo + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16;
                    const uint32_t b_desc_base_lo = b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16;
                    if (cute::elect_one_sync()) {
                        #pragma unroll
                        for (uint32_t umma_k_block_idx = 0; umma_k_block_idx < BLOCK_K / UMMA_BLOCK_K; ++ umma_k_block_idx) {
                            // UTCCP copy SFA and SFB to TMEM
                            using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_M / kNumUTCCPAlignedElems; ++ i) {
                                auto smem_ptr = shared_storage.smem_sfa[stage_idx] + umma_k_block_idx * SF_BLOCK_M + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + i * 4);
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_N / kNumUTCCPAlignedElems; ++ i) {
                                auto smem_ptr = shared_storage.smem_sfb[stage_idx] + umma_k_block_idx * SF_BLOCK_N + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFB + i * 4);
                            }

                            // Issue UMMA
                            #pragma unroll
                            for (uint32_t k = 0; k < UMMA_BLOCK_K / UMMA_K; ++ k) {
                                const auto runtime_instr_desc =
                                    mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, k, k);
                                a_desc.lo = mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(a_desc_base_lo, umma_k_block_idx * UMMA_BLOCK_K * LOAD_BLOCK_M * sizeof(a_dtype_t), k * UMMA_K);
                                b_desc.lo = mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t>(b_desc_base_lo, umma_k_block_idx * UMMA_BLOCK_K * LOAD_BLOCK_N * sizeof(weight_dtype_t), k * UMMA_K);
                                ptx::SM100_MMA_MXF8F6F4_2x1SM_SS::fma(
                                    b_desc, a_desc, accum_stage_idx * UMMA_N,
                                    k_block_idx > 0 or umma_k_block_idx > 0 or k > 0, runtime_instr_desc,
                                    kTmemStartColOfSFB, kTmemStartColOfSFA);
                            }
                        }
                    }
                    __syncwarp();

                    // Commit to the mbarrier object
                    // No explicit `tcgen05.fence::before_thread_sync` is needed, as this is implicitly performed by `tcgen05.commit`
                    empty_barrier_arrive(k_block_idx == num_k_blocks - 1);
                }
            }

            // To safely deconstruct barriers, we need another round of waits
            if (current_iter_idx > 0) {
                const auto accum_phase_idx = ((current_iter_idx - 1) / kNumEpilogueStages) & 1;
                shared_storage.tmem_empty_barriers[(current_iter_idx - 1) % kNumEpilogueStages].wait(accum_phase_idx);
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 3) {
        if constexpr (not kClampedReLU2)
            cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        if (not kLocalDispatch and is_leader_cta)
            scheduler.mainloop(num_tokens, sm_locality_domains);
    } else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

        // NOTES: tensor memory addresses are simplified, as the hardware will ignore the warp index bits,
        // i.e., no need for `tmem_ptr |= (epilogue_warp_idx * 32) << 16`.
        // NOTES: we also forbid two CTAs to share the same SM and its tensor memory
        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&shared_storage.tmem_ptr_in_smem) == 0);

        // GEMM epilogue warps
        const auto epilogue_warp_idx = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const auto epilogue_wg_idx = epilogue_warp_idx / 4;
        const auto epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        const auto warp_idx_in_wg = epilogue_warp_idx % 4;
        DG_STATIC_ASSERT((kNumDispatchWarps + kNumMMANonEpilogueWarps) % 4 == 0 and
                         kNumEpilogueWarps % 4 == 0, "Invalid epilogue warps");

        // TODO: support effective block M
        // NOTES:
        //  - 2 warpgroups divide the whole BM into BM / 2
        //  - 4 warps divide the whole BN into BN / 4
        //  - BM / 2 is further divided into stored blocks, i.e. with `STORE_BLOCK_M` size
        //  - Store blocks are further divided into `ATOM_M`
        constexpr uint32_t WG_BLOCK_M = BLOCK_M / kNumEpilogueWarpgroups;
        constexpr uint32_t kNumBankGroupBytes = 16u;
        constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M / ATOM_M;
        DG_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        DG_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M == 0, "Invalid warpgroup block M");
        DG_STATIC_ASSERT(STORE_BLOCK_M % ATOM_M == 0, "Invalid store block M");
        DG_STATIC_ASSERT(BLOCK_N == 128, "Invalid block N");

        // Subtract one per peer; its completion notification adds one back
        if (not kLocalDispatch and sm_idx == 0 and epilogue_thread_idx < kNumRanks)
            ptx::red_add_rel_sys(workspace.get_combine_ready_count_ptr(epilogue_thread_idx), uint64_t(-1));

        if constexpr (not kClampedReLU2)
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Persistently schedule over blocks
        uint32_t current_iter_idx = 0;
        task_info_t task_info;
        while (next_task(task_info)) {
            // Wait UMMA arrival
            const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
            const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
            shared_storage.tmem_full_barriers[accum_stage_idx].wait(accum_phase);
            ptx::tcgen05_after_thread_sync();

            // MMA completion ensures all consumer warps have read the task before its slot is reused.
            if constexpr (not kLocalDispatch)
                scheduler.release_task_info();

            // Compute offsets
            // NOTES: use shuffle here to let NVCC know warp divergence won't happen
            const uint32_t valid_m = ptx::exchange(task_info.valid_m, 0);
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;
            const uint32_t ring_m_idx = ring_block_idx * BLOCK_M;  // Ring-buffer offset for reusable data buffers
            const uint32_t m_idx = block_idx * BLOCK_M;
            const uint32_t pool_m_idx = pool_block_idx * BLOCK_M;  // Full-pool offset for non-ring metadata
            const uint32_t n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            uint32_t n_idx = n_block_idx * BLOCK_N;

            if (kSharedBF16 and task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1) {
                // The 256 B BF16 output row of a tile is stored as two 64-column halves with 128B swizzle,
                // one in each `smem_d.l1.data` stage buffer (each
                // `STORE_BLOCK_M` rows of 128 B), so every store block first waits for all previous TMA stores to read them.
                constexpr uint32_t kNumHalfBytes = 128;
                // NOTES: this branch is compiled (and dead) in every instantiation, so the check is conditional
                DG_STATIC_ASSERT(not kSharedBF16 or (kNumTMAStoreStages == 2 and L1_OUT_BLOCK_N == BLOCK_N and
                                 BLOCK_N * sizeof(nv_bfloat16) == kNumTMAStoreStages * kNumHalfBytes and
                                 sizeof(SharedStorage::smem_d.l1.data[0][0]) == STORE_BLOCK_M * kNumHalfBytes),
                                 "BF16 shared L1 halves must fill the two FP8 L1 stage buffers");

                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    // Early break if the entire store block is beyond the valid token range
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        break;
                    }

                    // Both stage buffers are rewritten: wait until the previous stores have read them
                    cute::tma_store_wait<0>();
                    sync_threads(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Each thread holds rows `r + 8k` (`r = lane_idx / 4`) of its warp's 32 rows for tokens `2 * (lane_idx % 4) + {0, 1}`.
                    // STSM: transposed 8x8 matrix `k` puts rows `8k .. 8k + 7` of each token into 16-byte chunk
                    // `(warp_idx_in_wg % 2) * 4 + k` of half `warp_idx_in_wg / 2`; lane `l` addresses token `l % 8` of matrix `l / 8`
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        const uint32_t j = s * kNumAtomsPerStore + i;
                        const uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M;
                        uint32_t raw_atom[ATOM_M];
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                               raw_atom[0], raw_atom[1], raw_atom[2], raw_atom[3]);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                               raw_atom[4], raw_atom[5], raw_atom[6], raw_atom[7]);
                        cutlass::arch::fence_view_async_tmem_load();

                        if (j == WG_BLOCK_M / ATOM_M - 1) {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        }

                        const auto fp32_values = reinterpret_cast<const float2*>(raw_atom);
                        nv_bfloat162 bf16_values[4];
                        #pragma unroll
                        for (uint32_t k = 0; k < 4; ++ k)
                            bf16_values[k] = relu2<kActivationClamp, kFastMath>(fp32_values[k]);
                        const uint32_t row = lane_idx % 8;
                        const uint32_t col = (warp_idx_in_wg % 2) * 4 + lane_idx / 8;
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l1.data[epilogue_wg_idx][warp_idx_in_wg / 2])
                            + (i * ATOM_M + row) * kNumHalfBytes
                            + (col ^ row) * kNumBankGroupBytes;
                        ptx::SM90_U32x4_STSM_T<nv_bfloat162>::copy(
                            bf16_values[0], bf16_values[1], bf16_values[2], bf16_values[3], smem_ptr);
                    }
                    sync_threads(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Issue both 64-column TMA stores after all atoms in this store block
                    if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        cute::tma_store_fence();
                        #pragma unroll
                        for (uint32_t h = 0; h < kNumTMAStoreStages; ++ h) {
                            cute::SM90_TMA_STORE_2D::copy(
                                &tensor_map_shared_l1_output,
                                shared_storage.smem_d.l1.data[epilogue_wg_idx][h],
                                n_block_idx * BLOCK_N + h * (BLOCK_N / 2),
                                m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M);
                        }
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }

                // Notify shared L2 arrival
                ptx::tma_store_wait<0>();
                sync_threads(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                    ptx::red_add_rel(workspace.get_shared_l2_full_count_ptr(pool_block_idx), 1u);
                __syncwarp();
            } else if (task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 or task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1) {
                if (kCheckRing and not task_info.is_shared() and (not kClampedReLU2 or pool_block_idx >= kNumRingBlocks)) {
                    // Wait L2 block empty
                    const auto l2_empty_ptr = workspace.get_l2_empty_count_ptr(ring_block_idx);
                    const auto num_expected_blocks = (L2_SHAPE_N / BLOCK_N) * (pool_block_idx / kNumRingBlocks);
                    while (ptx::ld_acq(l2_empty_ptr) != num_expected_blocks);
                    if constexpr (kClampedReLU2)
                        ptx::fence_async_global();
                }

                // Unified L1 epilogue: with `SM100_TMEM_LOAD_16dp256b1x/2x`, each thread holds rows `r + 8k` (`r = lane_idx / 4`,
                // `k < 4`) of its warp's 32 TMEM lanes for 2 tokens. Gated activations pair gate/up rows of granularity 8
                // interleaved weights (16 outputs per warp, one SF group per warp pair), ReLU^2 maps each row to one
                // output (32 outputs per warp, one SF group per warp)
                constexpr uint32_t kNumValuesPerThread = kGatedActivation ? 2 : 4;
                constexpr uint32_t kNumWarpsPerSFGroup = kGranK / (L1_OUT_BLOCK_N / 4);
                DG_STATIC_ASSERT(kNumWarpsPerSFGroup == (kGatedActivation ? 2 : 1), "Invalid L1 output layout");
                float stored_cached_weight = 1.0f;

                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    // Early break if the entire store block is beyond the valid token range
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        break;
                    }

                    // Iterate all atoms in the store block
                    uint4 raw_values[2][2];
                    float2 activation_values[kNumAtomsPerStore][kNumValuesPerThread];
                    float2 amax_values[kNumAtomsPerStore];
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        const uint32_t j = s * kNumAtomsPerStore + i;

                        // Load weights from global into register cache per 32 tokens
                        DG_STATIC_ASSERT(32 % ATOM_M == 0, "Invalid block size");
                        if (not kWeightInCombine and not task_info.is_shared() and (j * ATOM_M) % 32 == 0 and
                            (WG_BLOCK_M % 32 == 0 or j * ATOM_M + lane_idx < WG_BLOCK_M)) {
                            stored_cached_weight = *buffer.l1_topk_weights_buffer
                                .get_data_buffer(ring_m_idx + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M + lane_idx)
                                .template get_base_ptr<float>();
                        }

                        // Load weights from register cache
                        const float2 weights = {
                            ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 0),
                            ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 1)
                        };

                        // Load two atoms, then consume them in order
                        if (i % 2 == 0) {
                            const uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M;
                            #pragma unroll
                            for (uint32_t half_idx = 0; half_idx < 2; ++ half_idx) {
                                auto& values = raw_values[0][half_idx];
                                if (i + 1 < kNumAtomsPerStore) {
                                    auto& next_values = raw_values[1][half_idx];
                                    cute::SM100_TMEM_LOAD_16dp256b2x::copy(tmem_addr | (half_idx << 20),
                                        values.x, values.y, values.z, values.w,
                                        next_values.x, next_values.y, next_values.z, next_values.w);
                                } else {
                                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | (half_idx << 20),
                                        values.x, values.y, values.z, values.w);
                                }
                            }
                            cutlass::arch::fence_view_async_tmem_load();
                        }

                        // Signal tensor memory consumed on the last atom
                        if (j == WG_BLOCK_M / ATOM_M - 1) {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        }

                        const auto fp32_values = reinterpret_cast<float2*>(raw_values[i % 2]);
                        if constexpr (not kGatedActivation) {
                            #pragma unroll
                            for (uint32_t k = 0; k < kNumValuesPerThread; ++ k) {
                                const auto squared = __bfloat1622float2(relu2<kActivationClamp, kFastMath>(fp32_values[k]));
                                activation_values[i][k] = kClampedReLU2 ? squared : __fmul2_rn(squared, weights);
                            }
                        } else {
                            // Apply the activation, SwiGLU: gate * sigmoid(alpha * gate) * (up + beta),
                            // or SiTU: alpha * tanh(gate / alpha) * sigmoid(gate) * up
                            #pragma unroll
                            for (uint32_t k = 0; k < 2; ++ k) {
                                auto bf16_gate = __float22bfloat162_rn(fp32_values[k * 2 + 0]);
                                auto bf16_up =   __float22bfloat162_rn(fp32_values[k * 2 + 1]);

                                float2 gated, up;
                                if constexpr (kUseSiTU) {
                                    // SiTU (no clamp)
                                    constexpr float kInvActivationAlpha = 1.0f / kActivationAlpha;
                                    const auto gate = ptx::cvt_bf16x2_to_fp32x2(bf16_gate);
                                    gated = __fmul2_rn(
                                        __fmul2_rn(
                                            situ_tanh_f32x2<kFastMath>(
                                                __fmul2_rn(gate, {kInvActivationAlpha, kInvActivationAlpha})),
                                            {kActivationAlpha, kActivationAlpha}),
                                        situ_sigmoid_f32x2<kFastMath>(gate));

                                    // A zero beta leaves FlashInfer's optional `situ_linear_beta` unset
                                    up = ptx::cvt_bf16x2_to_fp32x2(bf16_up);
                                    if constexpr (kActivationBeta > 0.0f) {
                                        constexpr float kInvActivationBeta = 1.0f / kActivationBeta;
                                        up = __fmul2_rn(
                                            situ_tanh_f32x2<kFastMath>(
                                                __fmul2_rn(up, {kInvActivationBeta, kInvActivationBeta})),
                                            {kActivationBeta, kActivationBeta});
                                    }
                                } else {
                                    // Clamp (SwiGLU-step clamps the gate after SiLU instead)
                                    if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity()) {
                                        if constexpr (not kClampAfterSilu)
                                            bf16_gate = __hmin2(bf16_gate, {kActivationClamp, kActivationClamp});
                                        bf16_up = ptx::clamp_bf16x2_no_nan(bf16_up, {kActivationClamp, kActivationClamp});
                                    }

                                    // SwiGLU
                                    const auto gate = ptx::cvt_bf16x2_to_fp32x2(bf16_gate);
                                    auto neg_sigmoid_input = make_float2(-gate.x, -gate.y);
                                    if constexpr (kActivationAlpha != 1.0f)
                                        neg_sigmoid_input = __fmul2_rn(gate, {-kActivationAlpha, -kActivationAlpha});
                                    const auto neg_gate_exp = kFastMath ?
                                        math::fast_exp_ftz(neg_sigmoid_input) :
                                        make_float2(expf(neg_sigmoid_input.x), expf(neg_sigmoid_input.y));
                                    const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
                                    if constexpr (kFastMath) {
                                        gated = __fmul2_rn(gate, {math::fast_rcp(denom.x), math::fast_rcp(denom.y)});
                                    } else {
                                        gated = {gate.x / denom.x, gate.y / denom.y};
                                    }
                                    if constexpr (kClampAfterSilu and kActivationClamp != cute::numeric_limits<float>::infinity())
                                        gated = {fminf(gated.x, kActivationClamp), fminf(gated.y, kActivationClamp)};
                                    up = ptx::cvt_bf16x2_to_fp32x2(bf16_up);
                                    if constexpr (kActivationBeta != 0.0f)
                                        up = __fadd2_rn(up, {kActivationBeta, kActivationBeta});
                                }
                                activation_values[i][k] = __fmul2_rn(__fmul2_rn(gated, up), weights);
                            }
                        }

                        // Amax reduction (thread-level)
                        float2 thread_local_amax = {0.f, 0.f};
                        #pragma unroll
                        for (uint32_t k = 0; k < kNumValuesPerThread; ++ k) {
                            thread_local_amax.x = fmaxf(thread_local_amax.x, fabsf(activation_values[i][k].x));
                            thread_local_amax.y = fmaxf(thread_local_amax.y, fabsf(activation_values[i][k].y));
                        }

                        // Amax reduction (warp-level)
                        amax_values[i].x = math::warp_reduce<4, true>(
                            thread_local_amax.x, math::ReduceMax<float>());
                        amax_values[i].y = math::warp_reduce<4, true>(
                            thread_local_amax.y, math::ReduceMax<float>());

                        // Reduce amax (warp-pair-level)
                        if constexpr (kGatedActivation) {
                            if (lane_idx < 4)
                                shared_storage.reduction.amax[epilogue_warp_idx][i * (ATOM_M / 2) + lane_idx] = amax_values[i];
                            __syncwarp();
                        }
                    }

                    // Wait shared memory release from previous TMA store
                    // And fence `shared_storage.reduction.amax`
                    const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                    ptx::tma_store_wait<kNumTMAStoreStages - 1>();
                    sync_threads(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Cast to FP8 E4M3 and store into shared memory
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        // Reduce amax (warp-pair-level)
                        if constexpr (kGatedActivation) {
                            const float2 wp_amax =
                                shared_storage.reduction.amax[epilogue_warp_idx ^ 1][i * (ATOM_M / 2) + lane_idx % 4];
                            amax_values[i].x = fmaxf(amax_values[i].x, wp_amax.x);
                            amax_values[i].y = fmaxf(amax_values[i].y, wp_amax.y);
                        }

                        // Calculate SF
                        const uint2 sf_exp = {math::get_ue8m0_sf_exp(amax_values[i].x),
                                              math::get_ue8m0_sf_exp(amax_values[i].y)};
                        const float2 sf_inv = {math::get_ue8m0_sf_inv<float>(sf_exp.x),
                                               math::get_ue8m0_sf_inv<float>(sf_exp.y)};

                        // Cast and STSM: each 16-output chunk (rows `r` and `r + 8` of 16 TMEM lanes) is one 8x16-byte transposed
                        // store into a token-major tile, whose rows are `L1_OUT_BLOCK_N` bytes with the matching TMA swizzle
                        // (64B for gated activations, 128B for ReLU^2)
                        #pragma unroll
                        for (uint32_t h = 0; h < kNumValuesPerThread / 2; ++ h) {
                            const float2 upper = __fmul2_rn(activation_values[i][h * 2 + 0], sf_inv);
                            const float2 lower = __fmul2_rn(activation_values[i][h * 2 + 1], sf_inv);
                            const auto fp8x4_values = __nv_fp8x4_e4m3(make_float4(upper.x, upper.y, lower.x, lower.y));

                            uint32_t row = lane_idx;
                            uint32_t col = warp_idx_in_wg * (kNumValuesPerThread / 2) + h;
                            const auto swizzled_col = kGatedActivation ? col ^ (row / 2) : col ^ (row % 8);
                            const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l1.data[epilogue_wg_idx][tma_stage_idx])
                                + i * ATOM_M * L1_OUT_BLOCK_N
                                + row * L1_OUT_BLOCK_N
                                + swizzled_col * kNumBankGroupBytes;
                            ptx::SM100_U8x4_STSM_T<__nv_fp8x4_e4m3>::copy(fp8x4_values, smem_ptr);
                        }

                        // Pack SF beside the L1 payload; the following WG barrier orders the reads.
                        if (warp_idx_in_wg % kNumWarpsPerSFGroup == 0 and lane_idx < 4) {
                            const auto sf_ptr = reinterpret_cast<uint8_t*>(
                                &shared_storage.smem_d.l1.packed_sf[epilogue_wg_idx][i * ATOM_M + lane_idx * 2]) +
                                warp_idx_in_wg / kNumWarpsPerSFGroup;
                            sf_ptr[0] = static_cast<uint8_t>(sf_exp.x);
                            sf_ptr[sizeof(packed_sf_t)] = static_cast<uint8_t>(sf_exp.y);
                        }
                        __syncwarp();
                    }
                    sync_threads(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    if (warp_idx_in_wg == 0) {
                        // Store the FP8 payload with TMA
                        if (cute::elect_one_sync()) {
                            uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N;
                            const auto tensor_map_l1_output_ptr = task_info.is_shared() ? &tensor_map_shared_l1_output : &tensor_map_l1_output;
                            cute::tma_store_fence();
                            cute::SM90_TMA_STORE_2D::copy(
                                tensor_map_l1_output_ptr,
                                shared_storage.smem_d.l1.data[epilogue_wg_idx][tma_stage_idx],
                                out_n_idx,
                                m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M);
                            cute::tma_store_arrive();
                        }
                        __syncwarp();
                    } else if (warp_idx_in_wg == 1) {
                        // Store the packed SFs
                        const auto sf_ptr = task_info.is_shared() ?
                            buffer.shared_l2_sf_buffer.get_base_ptr<packed_sf_t>() : buffer.l2_sf_buffer.get_base_ptr<packed_sf_t>();
                        const uint64_t sf_stride = task_info.is_shared() ? kNumSharedSFTokens : kNumSFRingTokens;
                        for (uint32_t row_idx = lane_idx; row_idx < STORE_BLOCK_M; row_idx += 32) {
                            const uint32_t token_idx = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_idx;
                            const auto sf_token_idx = block_idx * SF_BLOCK_M + transform_sf_token_idx_in_block(token_idx);
                            if constexpr (kGatedActivation) {
                                sf_ptr[(n_block_idx / 2 * sf_stride + sf_token_idx) * 2 + n_block_idx % 2] =
                                    shared_storage.smem_d.l1.packed_sf[epilogue_wg_idx][row_idx];
                            } else {
                                sf_ptr[n_block_idx * sf_stride + sf_token_idx] =
                                    shared_storage.smem_d.l1.packed_sf[epilogue_wg_idx][row_idx];
                            }
                        }
                    }
                }

                // Notify L2 and increment L1 empty count
                // TODO: less epilogue sync scope
                ptx::tma_store_wait<0>();
                sync_threads(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                    if (task_info.is_shared()) {
                        ptx::red_add_rel(
                            workspace.get_shared_l2_full_count_ptr(pool_block_idx), 1u);
                    } else {
                        L2KBlockDependency::arrive(workspace.get_l2_full_mask_ptr(ring_block_idx), n_block_idx);

                        // Increment L1 empty count for this physical slot (one per N block)
                        if constexpr (kCheckRing)
                            release_slot(workspace.get_l1_empty_count_ptr(ring_block_idx));
                    }
                }
                __syncwarp();
            } else {
                // Increment L2 empty count for this physical slot (one per N block)
                if (kCheckRing and not task_info.is_shared()) {
                    if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                        release_slot(workspace.get_l2_empty_count_ptr(ring_block_idx));
                    }
                    __syncwarp();
                }

                // Post-expert norm scales of this lane's 8 output columns (the same for every row it writes)
                // NOTES: the shared expert's scales are the row after the local experts
                float2 norm_scales[4];
                if constexpr (kWithPostExpertNorm) {
                    DG_STATIC_ASSERT(BLOCK_N == 128, "Norm partials require 128-column tiles");
                    const uint32_t scale_row_idx = task_info.is_shared() ? kNumExpertsPerRank : task_info.local_expert_idx;
                    const auto scales_ptr = reinterpret_cast<const float4*>(
                        post_expert_norm_scales + static_cast<uint64_t>(scale_row_idx) * kHidden + n_idx + (lane_idx % 16) * 8);
                    const auto lo = __ldg(scales_ptr), hi = __ldg(scales_ptr + 1);
                    norm_scales[0] = make_float2(lo.x, lo.y);
                    norm_scales[1] = make_float2(lo.z, lo.w);
                    norm_scales[2] = make_float2(hi.x, hi.y);
                    norm_scales[3] = make_float2(hi.z, hi.w);
                }

                // L2 BF16 epilogue: write GEMM output to remote combine buffer via NVLink
                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    // Early break if the entire store block is beyond the valid token range
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        break;
                    }

                    // Read the source metadata of this warp's rows before the TMEM loads to overlap the latency
                    layout::inference::TokenSrcMetadata cached_src_metadata[kNumAtomsPerStore];
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumAtomsPerStore; ++ j) {
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + j * ATOM_M + warp_idx_in_wg * 2 + lane_idx / 16;
                        if (m_idx_in_block < valid_m)
                            cached_src_metadata[j] = task_info.is_shared() ?
                                layout::inference::TokenSrcMetadata(sym_buffer.rank_idx, pool_m_idx + m_idx_in_block, kNumTopk) :
                                *workspace.get_token_src_metadata_ptr(pool_m_idx + m_idx_in_block);
                    }
                    __syncwarp();

                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        // Load from TMEM using .16x256b shape to satisfy STSM layout requirements
                        // Start from lane index 0 and 16
                        const uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M +
                            s * STORE_BLOCK_M + i * ATOM_M;
                        uint32_t values[ATOM_M];
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                               values[0], values[1], values[2], values[3]);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                               values[4], values[5], values[6], values[7]);
                        cutlass::arch::fence_view_async_tmem_load();

                        // Wait shared memory release from previous NVLink store
                        // NOTES: skip for the first store block since the prior full barrier already ensures completion
                        if (i == 0 and s > 0)
                            sync_threads(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Signal tensor memory consumed
                        if (s == WG_BLOCK_M / STORE_BLOCK_M - 1 and i == STORE_BLOCK_M / ATOM_M - 1) {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        }

                        // Store into shared memory
                        // NOTES: each lane provides its own address for stmatrix; 2 warps share a BF16 swizzle atom
                        uint32_t row = lane_idx % 8;
                        uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (warp_idx_in_wg / 2) * STORE_BLOCK_M * kSwizzleCDMode +
                            i * ATOM_M * kSwizzleCDMode +
                            row * (kNumBankGroupBytes * 8) +
                            (col ^ row) * kNumBankGroupBytes;
                        ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
                            math::cast_into_bf16_and_pack(values[0], values[1]),
                            math::cast_into_bf16_and_pack(values[2], values[3]),
                            math::cast_into_bf16_and_pack(values[4], values[5]),
                            math::cast_into_bf16_and_pack(values[6], values[7]),
                            smem_ptr
                        );
                    }

                    // Wait shared memory ready
                    sync_threads(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Write into remote buffers
                    // Each warp writes 2 rows (lane_idx/16 splits the warp into two halves, one per row)
                    const uint32_t row_in_atom = (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
                    const uint32_t bank_group_idx = lane_idx % 8;

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumAtomsPerStore; ++ j) {
                        const uint32_t row_in_store = j * ATOM_M + warp_idx_in_wg * 2 + lane_idx / 16;
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_in_store;

                        // Skip padding rows beyond the actual token count for this expert
                        if (m_idx_in_block >= valid_m)
                            break;

                        const auto& [dst_rank_idx, dst_token_idx, dst_topk_idx] = cached_src_metadata[j];

                        // Read from shared memory
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (lane_idx % 16 / 8) * STORE_BLOCK_M * kSwizzleCDMode +
                            row_in_store * kSwizzleCDMode +
                            (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                        auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));

                        // Post-expert norm: write the squared-norm partial of the unscaled BF16 output, then send
                        // `bf16(y * scale)`; combine applies `rsqrt(sum / kHidden + eps) * weight`
                        // NOTES: each half warp holds the 128 columns of one row, and the combine readiness signal after
                        // the grid sync publishes the partials with the BF16 rows
                        if constexpr (kWithPostExpertNorm) {
                            auto bf16_values = reinterpret_cast<nv_bfloat162*>(&packed);
                            float partial = 0;
                            #pragma unroll
                            for (uint32_t q = 0; q < 4; ++ q) {
                                const auto values = __bfloat1622float2(bf16_values[q]);
                                partial += values.x * values.x + values.y * values.y;
                                bf16_values[q] = __float22bfloat162_rn(__fmul2_rn(values, norm_scales[q]));
                            }
                            // NOTES: rows past `valid_m` stop whole half warps
                            const uint32_t half_warp_mask = 0xffffu << (lane_idx & 16);
                            #pragma unroll
                            for (uint32_t offset = 8; offset > 0; offset >>= 1)
                                partial += __shfl_xor_sync(half_warp_mask, partial, offset, 16);
                            if (lane_idx % 16 == 0) {
                                const auto dst_norm_ptr = buffer.combine_norm_buffer.get_rank_buffer(dst_topk_idx)
                                    .get_data_buffer(dst_token_idx).template get_base_ptr<float>() + n_block_idx;
                                *sym_buffer.map(dst_norm_ptr, dst_rank_idx) = partial;
                            }
                        }

                        // Write into remote
                        const auto dst_token = buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                               .get_data_buffer(dst_token_idx);
                        const auto dst_ptr = math::advance_ptr<float4>(
                            dst_token.get_base_ptr(),
                            n_idx * static_cast<uint32_t>(sizeof(nv_bfloat16)) + (lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));
                        *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;
                    }
                }

                // Ensure the next epilogue safe to use shared memory
                sync_threads(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
            }
        }

        // Keep combine in the epilogue branch unless all warps must rejoin for cleanup.
#ifdef DG_CLAMPED_RELU2
    }

    finish_l2();

    if (warp_idx < kNumDispatchWarps) {
        clean_workspace();
    } else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        // ptxas can spill post-norm combine values after the warps reconverge.
        if constexpr (kWithPostExpertNorm)
            cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();
        const auto epilogue_warp_idx = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const auto epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
#else
        // Both CTAs must free tensor memory from the same logical warp.
        if (epilogue_warp_idx == 0)
            Allocator().free(0, kNumTmemCols);
#endif

        // Combine: reduce top-k results and write back
        // NOTES: reuse shared memory from start up to the reduction storage
        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);
        constexpr uint32_t kNumMaxRegistersForBuffer = 128;

        // 2 load stages per warp + shared FP32 RMSNorm weights (output written directly via coalesced global stores)
        constexpr uint32_t kNumRMSWeightsSmemBytes = kWithRMSNorm ? kHidden * sizeof(float) : 0;
        constexpr uint32_t kNumChunks = kLocalDispatch ? kHidden / 256 :
            2 * kNumEpilogueWarps * kNumHiddenBytes + kNumRMSWeightsSmemBytes <= kNumReusableSmemBytes and
            kHidden <= 32 * kNumMaxRegistersForBuffer ? 1 : 2;
        constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
        constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        DG_STATIC_ASSERT(kHidden % kNumChunks == 0, "Hidden must be divisible by number of chunks");
        DG_STATIC_ASSERT(kNumChunkBytes % 16 == 0, "Combine chunk must be TMA-aligned (16 bytes)");
        DG_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
        DG_STATIC_ASSERT(kNumTopk + (kNumSharedExperts > 0 ? 1u : 0u) <= 32u, "Top-k + shared must fit in a single warp");
        DG_STATIC_ASSERT(2 * kNumEpilogueWarps * kNumChunkBytes + kNumRMSWeightsSmemBytes <= kNumReusableSmemBytes,
                         "Combine buffers exceed reusable shared memory");

        // Per-warp 2-stage load buffers, followed by shared FP32 RMSNorm weights
        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + i * kNumEpilogueWarps) * kNumChunkBytes);
        });
        const auto smem_rms_weights = math::advance_ptr<float>(
            smem_buffer, kNumEpilogueWarps * 2 * kNumChunkBytes);
        uint32_t rms_stage_idx = 0;

        // Per-warp barriers
        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return &shared_storage.combine_barriers[i + epilogue_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;

        DG_STATIC_ASSERT(kNumRanks <= kNumEpilogueThreads, "Insufficient threads for combine readiness");

        if constexpr (not kClampedReLU2) {
            // All local L2 writes are done after this grid sync
            comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(
                workspace, sm_idx, epilogue_thread_idx,
                [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
            );

            // Notify remote ranks; ordered before the cleanup barrier by the dispatch/epilogue sync below
            if (sm_idx == 0 and epilogue_thread_idx < kNumRanks)
                ptx::red_add_rel_sys(sym_buffer.map(workspace.get_combine_ready_count_ptr(sym_buffer.rank_idx), epilogue_thread_idx), uint64_t(1));

            // Dispatch can clear the workspace after every epilogue warp has finished L2.
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        }

        // Cache RMSNorm weights once as FP32 in shared memory for all epilogue warps
        if constexpr (kWithRMSNorm) {
            for (uint32_t i = epilogue_thread_idx; i < kHidden; i += kNumEpilogueThreads)
                smem_rms_weights[i] = static_cast<float>(rms_weights[i]);
            sync_threads(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
        }

        // Iterate over all token chunks, 1 token 1 topk latency: ~3 us
        // RMSNorm keeps a token's chunks in adjacent warps of the same CTA
        constexpr uint32_t kNumWarpsPerCombineGroup = kWithRMSNorm ? kNumChunks : 1;
        constexpr uint32_t kNumCombineStride = kNumSMs * kNumEpilogueWarps;
        DG_STATIC_ASSERT(kLocalDispatch or kNumCombineStride % kNumChunks == 0, "Combine stride must preserve chunk index");
        const uint32_t combine_group_idx = epilogue_warp_idx / kNumWarpsPerCombineGroup * kNumSMs + sm_idx;
        const uint32_t first_token_chunk_idx = combine_group_idx * kNumWarpsPerCombineGroup +
                                               epilogue_warp_idx % kNumWarpsPerCombineGroup;
        for (uint32_t token_chunk_idx = first_token_chunk_idx; token_chunk_idx < num_tokens * kNumChunks; token_chunk_idx += kNumCombineStride) {
            const uint32_t token_idx = token_chunk_idx / kNumChunks;
            const uint32_t chunk_idx = (kClampedReLU2 ? token_chunk_idx : first_token_chunk_idx) % kNumChunks;
            const uint32_t chunk_byte_offset = chunk_idx * kNumChunkBytes;

            // Read top-k slot indices: each lane reads one slot, then broadcast via exchange
            const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx]) :
                (kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);
            const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);

            float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
            if constexpr (kLocalDispatch) {
                const auto weights = buffer.input_topk_weights_buffer.get_base_ptr<float>();
                const float weight = stored_topk_slot_idx >= 0 ? weights[token_idx * kNumTopk + lane_idx] : 0.0f;
                uint4 values[kNumTopk] = {};
                #pragma unroll
                for (uint32_t i = 0; i < kNumTopk; ++ i) {
                    const auto row = buffer.combine_token_buffer.get_rank_buffer(i).get_data_buffer(token_idx);
                    if (total_mask & (1u << i))
                        values[i] = row.get_base_ptr<uint4>()[chunk_idx * 32 + lane_idx];
                }
                #pragma unroll
                for (uint32_t i = 0; i < kNumTopk; ++ i) {
                    const auto scale = ptx::exchange(weight, i);
                    const auto bf16 = reinterpret_cast<const nv_bfloat162*>(&values[i]);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                        reduced[l] = __fadd2_rn(reduced[l], __fmul2_rn(__bfloat1622float2(bf16[l]), {scale, scale}));
                }
            } else {
                // Wait for the ranks of the selected experts to finish their L2 writes
                const bool is_routed = lane_idx < kNumTopk and stored_topk_slot_idx >= 0;
                const auto peer_ready_ptr = workspace.get_combine_ready_count_ptr(
                    is_routed ? static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank : 0);
                comm::wait_until([&]() { return __all_sync(0xffffffff, not is_routed or ptx::ld_acq_sys(peer_ready_ptr) == 0); },
                                 [&]() { printf("DeepGEMM combine peers timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx); });
                // The elected TMA issuer may differ from the lane that acquired readiness.
                if constexpr (kDistributedClampedReLU2)
                    __syncwarp();
                ptx::fence_async_global();

                // Move mask and load
                uint32_t mask = total_mask;
                float stage_scales[2] = {};
                const auto move_mask_and_load = [&](const uint32_t& i) {
                    if (mask) {
                        // Shared slot goes first, then routed slots in top-k order
                        uint32_t slot_idx = __ffs(mask) - 1;
                        if constexpr (kHasShared) {
                            if (mask & (1u << kNumTopk))
                                slot_idx = kNumTopk;
                        }
                        mask ^= 1u << slot_idx;

                        // Load
                        if (cute::elect_one_sync()) {
                            const auto src_ptr = math::advance_ptr<uint8_t>(
                                buffer.combine_token_buffer.get_rank_buffer(slot_idx)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                chunk_byte_offset);
                            ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumChunkBytes);
                            ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumChunkBytes);
                        }
                        __syncwarp();

                        if constexpr (kWeightInCombine) {
                            float sum = 0.0f;
                            if constexpr (kWithPostExpertNorm) {
                                const auto partials = buffer.combine_norm_buffer.get_rank_buffer(slot_idx)
                                    .get_data_buffer(token_idx).template get_base_ptr<float>();
                                sum = epilogue::post_expert_norm::reduce_sum_sq<kHidden>(partials, lane_idx);
                            }
                            // The shared slot carries weight 1.
                            float scale = slot_idx < kNumTopk ?
                                buffer.input_topk_weights_buffer.get_base_ptr<float>()[token_idx * kNumTopk + slot_idx] : 1.0f;
                            if constexpr (kWithPostExpertNorm)
                                scale = epilogue::post_expert_norm::get_scale<kHidden>(sum, post_expert_norm_eps, scale);
                            stage_scales[0] = i == 0 ? scale : stage_scales[0];
                            stage_scales[1] = i == 0 ? stage_scales[1] : scale;
                        }
                        return true;
                    }
                    return false;
                };

                // Load the first selection
                bool do_reduce = move_mask_and_load(load_stage_idx);

                // Accumulate all top-k contributions for this chunk in float registers
                while (do_reduce) {
                    // Prefetch next top-k into the buffer while current is being accumulated
                    do_reduce = move_mask_and_load(load_stage_idx ^ 1);

                    // Accumulate
                    combine_load_barriers[load_stage_idx]->wait(combine_phase);
                    const float scale = load_stage_idx == 0 ? stage_scales[0] : stage_scales[1];
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                        const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                        const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l) {
                            auto& acc = reduced[j * kNumElemsPerUint4 + l];
                            if constexpr (kWeightInCombine) {
                                // Unfused multiply-add, like the reference
                                acc = __fadd2_rn(acc, __fmul2_rn(__bfloat1622float2(bf16_values[l]), make_float2(scale, scale)));
                            } else {
                                ptx::accumulate(acc, bf16_values[l]);
                            }
                        }
                    }
                    cutlass::arch::fence_view_async_shared();
                    if constexpr (kClampedReLU2)
                        __syncwarp();
                    combine_phase ^= load_stage_idx;
                    load_stage_idx ^= 1;
                }
            }

            float inv_rms = 1.0f;
            if constexpr (kWithRMSNorm) {
                float2 sum_sq[4] = {};
                #pragma unroll
                for (uint32_t value_idx = 0; value_idx < kNumUint4PerLane * kNumElemsPerUint4; ++ value_idx) {
                    // BF16 RMSNorm consumes the BF16-rounded combine output.
                    if constexpr (not kIsOutputFP32)
                        reduced[value_idx] = ptx::cvt_bf16x2_to_fp32x2(__float22bfloat162_rn(reduced[value_idx]));
                    sum_sq[value_idx & 3] = __ffma2_rn(reduced[value_idx], reduced[value_idx], sum_sq[value_idx & 3]);
                }
                const auto sum_01 = __fadd2_rn(sum_sq[0], sum_sq[1]);
                const auto sum_23 = __fadd2_rn(sum_sq[2], sum_sq[3]);
                const auto sum_all = __fadd2_rn(sum_01, sum_23);
                float total_sum_sq = sum_all.x + sum_all.y;
                // All lanes receive the warp sum, so any elected lane can publish it.
                total_sum_sq = math::warp_reduce_sum<32>(total_sum_sq);

                if constexpr (kNumChunks == 2) {
                    const auto rms_stage = shared_storage.reduction.sum_sq[rms_stage_idx];
                    if (cute::elect_one_sync())
                        ptx::st_shared(rms_stage + epilogue_warp_idx, total_sum_sq);
                    if constexpr (kClampedReLU2)
                        sync_threads(64, kRMSNormBarrierStartIdx + epilogue_warp_idx / 2);
                    else
                        ptx::sync_unaligned(64, kRMSNormBarrierStartIdx + epilogue_warp_idx / 2);
                    total_sum_sq += ptx::ld_shared(rms_stage + (epilogue_warp_idx ^ 1));
                    // The next token's barrier orders these reads before this bank is reused.
                    rms_stage_idx ^= 1;
                }
                inv_rms = rsqrtf(total_sum_sq * (1.0f / kHidden) + rms_eps);
            }

            // Apply optional RMSNorm and write directly via coalesced global stores
            const auto inv_rms2 = make_float2(inv_rms, inv_rms);
            #pragma unroll
            for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                const uint32_t hidden_idx = chunk_idx * (kHidden / kNumChunks) +
                    (j * 32 + lane_idx) * (kNumElemsPerUint4 * 2);
                float2 vals[kNumElemsPerUint4];
                #pragma unroll
                for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l) {
                    vals[l] = reduced[j * kNumElemsPerUint4 + l];
                    if constexpr (kWithRMSNorm) {
                        const auto weight = ptx::ld_shared(reinterpret_cast<const float2*>(smem_rms_weights + hidden_idx + l * 2));
                        vals[l] = __fmul2_rn(__fmul2_rn(vals[l], inv_rms2), weight);
                    }
                }

                const auto dst = reinterpret_cast<output_dtype_t*>(y) + static_cast<uint64_t>(token_idx) * kHidden + hidden_idx;
                if constexpr (kIsOutputFP32) {
                    ptx::st_evict_first(dst, vals[0], vals[1], vals[2], vals[3]);
                } else {
                    uint4 casted;
                    auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                        casted_bf16[l] = __float22bfloat162_rn(vals[l]);
                    ptx::st_evict_first(reinterpret_cast<uint4*>(dst), casted);
                }
            }
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_100f");
#endif
}

} // namespace deep_gemm::fp8_fp4_ext
