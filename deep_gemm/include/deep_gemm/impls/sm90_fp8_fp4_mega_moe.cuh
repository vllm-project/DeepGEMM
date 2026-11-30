#pragma once

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"
// With tokens on M, the code after the `return` or `continue` of its branches is not reachable
#pragma nv_diagnostic push
#pragma nv_diag_suppress 128

#include <cstdint>
#include <type_traits>
#include <cuda_fp8.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/combine_owner_layout.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/register_fp8_weights.cuh>
#ifdef DG_SM90_MOE_BULK_REGISTER_WEIGHTS
#include <deep_gemm/layout/register_fp8_weight_bulk.cuh>
#endif
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/scheduler/mega_moe.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>

#ifdef DG_SM90_MOE_M128_FINAL_RETURN_CODEC
#include <deep_gemm/layout/bf16_final_return_codec.cuh>
#endif

namespace deep_gemm {

// `ptx` helpers with a `memory` clobber, so that plain memory accesses are not reordered across them
namespace ordered_ptx {

CUTLASS_DEVICE void sync_aligned(const uint32_t& num_threads, const uint32_t& barrier_idx) {
    asm volatile("bar.sync %0, %1;" :: "r"(barrier_idx), "r"(num_threads) : "memory");
}

CUTLASS_DEVICE void sync_unaligned(const uint32_t& num_threads, const uint32_t& barrier_idx) {
    asm volatile("barrier.sync %0, %1;" :: "r"(barrier_idx), "r"(num_threads) : "memory");
}

CUTLASS_DEVICE void arrive_unaligned(const uint32_t& num_threads, const uint32_t& barrier_idx) {
    asm volatile("barrier.arrive %0, %1;" :: "r"(barrier_idx), "r"(num_threads) : "memory");
}

CUTLASS_DEVICE void red_add_rel(const uint32_t* ptr, const uint32_t& value) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(ptr), "r"(value) : "memory");
}

CUTLASS_DEVICE uint64_t atomic_add_sys(const uint64_t* ptr, const uint64_t& value) {
    uint64_t ret;
    asm volatile("atom.sys.global.add.u64 %0, [%1], %2;" : "=l"(ret) : "l"(ptr), "l"(value) : "memory");
    return ret;
}

// Generic-to-async proxy shared memory fence with a `memory` clobber
CUTLASS_DEVICE void fence_view_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

} // namespace ordered_ptx

// An 8-entry E4M3 lookup table of the FP4 (E2M1) magnitudes times `2 ^ (shift - 5)`, for `shift` in [0, 11]
CUTLASS_DEVICE uint2 make_fp4_to_fp8_lut(const uint32_t& shift) {
    return {0x14100800u + shift * 0x08080800u, 0x24201c18u + shift * 0x08080808u};
}

// Dequantize the 8 FP4 codes of a word (see `relayout_fp4_weights_for_sm90_mega_moe`) into 2 x 4 E4M3 values
CUTLASS_DEVICE void dequant_fp4x8_to_fp8x8(const uint32_t& codes, const uint2& lut, uint32_t& first, uint32_t& second) {
    const auto prmt = [&](const uint32_t& selectors) {
        uint32_t magnitudes;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(magnitudes) : "r"(lut.x), "r"(lut.y), "r"(selectors));
        return magnitudes;
    };
    const auto selectors = codes & 0x77777777u;
    first = prmt(selectors) | (codes & 0x80808080u);
    second = prmt(selectors >> 16) | ((codes << 4) & 0x80808080u);
}

template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts, uint32_t kNumSharedExperts,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M_L2,
    uint32_t SF_BLOCK_M,
    uint32_t kNumRingTokens,
    uint32_t kNumSFRingTokens,
    uint32_t kNumStages,
    uint32_t kNumBytesPerPull,
    uint32_t kNumDispatchThreads, uint32_t kNumNonMathThreads,
    uint32_t kNumMathThreads,
    uint32_t kNumSMs, uint32_t kNumRanks,
    float kActivationClamp,
    bool kClampAfterSilu,
    float kActivationAlpha,
    float kActivationBeta,
    bool kFastMath,
    bool kPingPong,
    bool kRoutedFP8,
    bool kHasShared = (kNumSharedExperts > 0),
    uint32_t L1_SHAPE_N = kIntermediateHidden * 2,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMathWarps = kNumMathThreads / 32,
    uint32_t kNumMathWarpgroups = kNumMathWarps / 4,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonMathThreads + kNumMathThreads,
    uint32_t kNumTokensPerWarp = 32 / kNumTopk,
    uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks,
    uint32_t kNumRingBlocks = kNumRingTokens / BLOCK_M,
    uint32_t kNumSharedSFTokens = layout::get_num_max_shared_sf_tokens(kNumMaxTokensPerRank),
    typename task_info_t = sched::TaskInfo<kHasShared>
>
#ifdef DG_SM90_MOE_M16_TWO_RESIDENT
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 2) void
#else
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
#endif
sm90_fp8_fp4_mega_moe_impl(void* y,
                           int* cumulative_local_expert_recv_stats,
                           const int* replica_catalog,
                           const uint32_t num_tokens,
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
                           const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights_sf
#ifdef DG_SM90_MOE_SHORT_M128_ACTIVATIONS
                           , const __grid_constant__ cute::TmaDescriptor tensor_map_short_l1_acts
                           , const __grid_constant__ cute::TmaDescriptor tensor_map_short_l2_acts
                           , const __grid_constant__ cute::TmaDescriptor tensor_map_short_shared_l1_acts
                           , const __grid_constant__ cute::TmaDescriptor tensor_map_short_shared_l2_acts
#endif
#ifdef DG_SM90_MOE_BULK_REGISTER_WEIGHTS
                           , const uint8_t* bulk_weights, const int32_t* bulk_directory,
                           uint32_t bulk_weight_bytes
#endif
                           ) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    // Template checks
    DG_STATIC_ASSERT(kNumDispatchThreads == 128, "Invalid number of dispatch threads");
    DG_STATIC_ASSERT(kNumNonMathThreads == 128, "Invalid number of non-math threads");
#ifdef DG_SM90_MOE_M16_TWO_RESIDENT
    DG_STATIC_ASSERT(kNumMathThreads == 128 and kNumSMs == 264 and not kPingPong,
                     "Two resident CTAs need one math warpgroup each");
    DG_STATIC_ASSERT(kRoutedFP8 and kNumRanks == 8 and (kNumExperts == 288 or kNumExperts == 320 or kNumExperts == 352 or kNumExperts == 416) and kNumSharedExperts == 1 and
                     kNumTopk == 8 and kHidden == 4096 and kIntermediateHidden == 2048 and
                     BLOCK_M == 16 and BLOCK_N == 128 and BLOCK_K == 128 and STORE_BLOCK_M_L2 == 16,
                     "Two-resident prototype is restricted to native FP8 GLM decode");
    DG_STATIC_ASSERT((kNumStages == 4 and kNumBytesPerPull == 4096) or
                     (kNumStages == 5 and kNumBytesPerPull == 2048), "Invalid two-resident pipeline geometry");
#else
    DG_STATIC_ASSERT(kNumMathThreads == 256, "Invalid number of math threads");
#endif
    DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");

    // Thread indices
    const uint32_t cta_rank_in_cluster = cute::block_rank_in_cluster();
    const bool is_leader_cta = cta_rank_in_cluster == 0;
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
#ifdef DG_SM90_MOE_SHORT_M128_ACTIVATIONS
        cute::prefetch_tma_descriptor(&tensor_map_short_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_short_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_short_shared_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_short_shared_l2_acts);
#endif
    }

    // Workspaces and Buffer
    const auto buffer = layout::MegaMoEBuffer(
        sym_buffer.get_base_ptr(),
        kHidden, kIntermediateHidden,
        kNumRanks, kNumExperts,
        kNumMaxTokensPerRank, kNumTopk,
        kNumRingTokens, kNumSFRingTokens,
        /*with_sf=*/ true,
        kNumSharedExperts
    );
    const auto workspace = buffer.workspace;
#ifdef DG_SM90_MOE_416_PLANNER
    // M128 direct-fanout and combine-owner metadata occupy the high end of
    // l1_empty_count even in launches where the M16 planner is disabled. Keep
    // the whole planner reservation below their worst-case capacity-dependent
    // range, so a large prefill cannot clobber a later planner generation.
    constexpr uint32_t kPlannerWords = 65536;
    constexpr uint32_t kHighMetadataWords = kNumRanks * kNumMaxTokensPerRank * kNumTopk +
                                             2 * kNumRanks + 2 * kNumMaxTokensPerRank;
    DG_STATIC_ASSERT(kHighMetadataWords + kPlannerWords < layout::MegaMoESignals::kNumMaxRingBlocks,
                     "Planner and M128 metadata cannot fit in ring signal storage");
    constexpr uint32_t kPlannerBase = layout::MegaMoESignals::kNumMaxRingBlocks -
                                      kHighMetadataWords - kPlannerWords;
    DG_STATIC_ASSERT((kNumExperts == 352 or kNumExperts == 416) and kNumExpertsPerRank == kNumExperts / 8 and kNumRanks == 8 and
                     kNumTopk == 8 and BLOCK_M == 16 and kNumSMs == 264,
                     "Planner requires experimental EP8 M16 352/416-slot geometry");
    DG_STATIC_ASSERT(kNumRingBlocks < kPlannerBase, "Planner scratch aliases active ring");
#if defined(DG_SM90_MOE_416_COMMOPT) && (DG_SM90_MOE_416_COMMOPT & 2)
    const auto input_to_physical = [](int expert) {
        return expert >= 0 and expert < 288 ? (expert / 36) * kNumExpertsPerRank + expert % 36 : -1;
    };
#endif
    const auto remap_expert = [&](int expert) {
#if defined(DG_SM90_MOE_416_COMMOPT) && (DG_SM90_MOE_416_COMMOPT & 2)
        expert = input_to_physical(expert);
#endif
        const auto* mapping = workspace.get_l1_empty_count_ptr(kPlannerBase + 320);
        return expert >= 0 and expert < static_cast<int>(kNumExperts) ? static_cast<int>(mapping[expert]) : expert;
    };
#endif

#if defined(DG_SM90_MOE_PREFILL_DIRECT_FANOUT)
    constexpr bool kDirectFanout = DG_SM90_MOE_PREFILL_DIRECT_FANOUT != 0;
    constexpr bool kMixedFanout = DG_SM90_MOE_PREFILL_DIRECT_FANOUT >= 2;
    constexpr bool kFirstRingFanout = DG_SM90_MOE_PREFILL_DIRECT_FANOUT >= 3;
    constexpr bool kPeerRelay = DG_SM90_MOE_PREFILL_DIRECT_FANOUT == 6;
    constexpr bool kMultiSourceFanout = DG_SM90_MOE_PREFILL_DIRECT_FANOUT == 4 or kPeerRelay;
#else
    constexpr bool kDirectFanout = false;
    constexpr bool kMixedFanout = false;
    constexpr bool kFirstRingFanout = false;
    constexpr bool kMultiSourceFanout = false;
    constexpr bool kPeerRelay = false;
#endif
    constexpr uint32_t kHotSourceMinTokens = 4096;
    constexpr uint32_t kColdSourceMaxTokens = 128;
    // The inverse rows occupy the high part of the existing ring-counter array. Each
    // active (source token, destination rank) rewrites all eight words before tag 1.
    constexpr uint32_t kFanoutTableWords = kNumRanks * kNumMaxTokensPerRank * kNumTopk;
    constexpr uint32_t kFanoutTableOffset = layout::MegaMoESignals::kNumMaxRingBlocks - kFanoutTableWords;
    constexpr uint32_t kFanoutSourceOffset = kFanoutTableOffset - kNumRanks;
    constexpr uint32_t kFanoutQueueMask = 0xffffu;
    constexpr uint32_t kRelayPeerShift = 22;
    constexpr uint32_t kRelayRouteMask = (1u << kRelayPeerShift) - 1;
    constexpr uint32_t kRelayRecordBytes = 4096 + 128;
    constexpr uint32_t kRelayPayloadBytes = kNumMaxTokensPerRank * kRelayRecordBytes;
    DG_STATIC_ASSERT(not kPeerRelay or
                     (kNumMaxTokensPerRank >= kHotSourceMinTokens and kNumExpertsPerRank <= 64 and
                      kRelayPayloadBytes + kNumMaxTokensPerRank * sizeof(uint64_t) <=
                          (kNumMaxTokensPerRank - kColdSourceMaxTokens) * kHidden * sizeof(nv_bfloat16)),
                     "Relay cache fits the suffix of one routed combine plane");
    DG_STATIC_ASSERT(not kDirectFanout or (kRoutedFP8 and BLOCK_M == 128 and kHidden == 4096 and
                     kNumBytesPerPull == kHidden and kNumTopk == 8 and kNumRanks == 8 and kNumMaxTokensPerRank <= 9600),
                     "Direct fanout requires native SM90 M128 FP8, EP8 and one 4 KiB pull per row");
    DG_STATIC_ASSERT(not kDirectFanout or (kFanoutTableWords + kNumRanks <= layout::MegaMoESignals::kNumMaxRingBlocks and
                     math::constexpr_ceil_div(kNumRingTokens, static_cast<uint32_t>(layout::kMinCandidateBlockM)) <= kFanoutSourceOffset and
                     (offsetof(layout::MegaMoESignals, l1_empty_count) + kFanoutTableOffset * sizeof(uint32_t)) % 32 == 0),
                     "The aligned fanout table must be outside the physical ring counters");
    const auto fanout_sources = workspace.get_l1_empty_count_ptr(kDirectFanout ? kFanoutSourceOffset : 0);
    const auto fanout_rows = workspace.get_l1_empty_count_ptr(kDirectFanout ? kFanoutTableOffset : 0);

    using CombineOwnerLayout = layout::CombineOwnerLayout;
#if defined(DG_SM90_MOE_COMBINE_OWNER)
    constexpr bool kCombineOwner = DG_SM90_MOE_COMBINE_OWNER == 1;
#else
    constexpr bool kCombineOwner = false;
#endif
#if defined(DG_SM90_MOE_COMBINE_OWNER_LEAVE_LOCAL)
    constexpr bool kCombineOwnerLeaveLocal = DG_SM90_MOE_COMBINE_OWNER_LEAVE_LOCAL == 1;
#else
    constexpr bool kCombineOwnerLeaveLocal = false;
#endif
#if defined(DG_SM90_MOE_COMBINE_OWNER_LOW_FLOOR)
    constexpr bool kCombineOwnerLowFloor = DG_SM90_MOE_COMBINE_OWNER_LOW_FLOOR == 1;
#else
    constexpr bool kCombineOwnerLowFloor = false;
#endif
    DG_STATIC_ASSERT(not kCombineOwnerLeaveLocal or kCombineOwner, "Leave-local requires combine ownership");
    DG_STATIC_ASSERT(not kCombineOwnerLowFloor or kCombineOwner, "Lower hot floor requires combine ownership");
    DG_STATIC_ASSERT(not kCombineOwner or (kMultiSourceFanout and kRoutedFP8 and BLOCK_M == 128 and
                     BLOCK_N == 128 and BLOCK_K == 128 and kHidden == CombineOwnerLayout::kHidden and
                     kIntermediateHidden == 2048 and (kNumExperts == 288 or kNumExperts == 320 or kNumExperts == 352 or kNumExperts == 416) and kNumSharedExperts == 1 and kHasShared and
                     kNumTopk + 1 == CombineOwnerLayout::kNumSlots and kNumRanks == CombineOwnerLayout::kNumRanks and
                     kNumMaxTokensPerRank == CombineOwnerLayout::kCapacity and kNumSMs == 132),
                     "Combine ownership requires GLM SM90 M128 FP8, EP8 and fanout mode 4 or 6");
    // Relay uses the low suffix in routed slots 0 and 1. The relocated
    // leaves occupy the two mailbox banks above that range in every slot.
    DG_STATIC_ASSERT(not (kCombineOwner and kPeerRelay) or
                     (kColdSourceMaxTokens * CombineOwnerLayout::kRowBytes +
                      kRelayPayloadBytes + kNumMaxTokensPerRank * sizeof(uint64_t) <=
                      CombineOwnerLayout::kBankStart * CombineOwnerLayout::kRowBytes),
                     "FP8 relay buffers and BF16 combine mailboxes must be disjoint");
    constexpr uint32_t kCombineOwnerSupported = 1u << 31;
    constexpr uint32_t kCombineOwnerHasRoutes = 1u << 30;
    constexpr uint32_t kCombineOwnerRowsMask = kCombineOwnerHasRoutes - 1u;
    constexpr uint32_t kCombineOwnerHeaderOffset = kFanoutSourceOffset - kNumRanks;
    constexpr uint32_t kCombineOwnerReadyOffset = kCombineOwnerHeaderOffset - 2u * kNumMaxTokensPerRank;
    DG_STATIC_ASSERT(not kCombineOwner or (kFanoutTableWords + 2u * kNumRanks + 2u * kNumMaxTokensPerRank <=
                     layout::MegaMoESignals::kNumMaxRingBlocks and
                     math::constexpr_ceil_div(kNumRingTokens, static_cast<uint32_t>(layout::kMinCandidateBlockM)) <=
                         kCombineOwnerReadyOffset and
                     (offsetof(layout::MegaMoESignals, l1_empty_count) +
                         kCombineOwnerReadyOffset * sizeof(uint32_t)) % alignof(uint64_t) == 0),
                     "Combine ownership metadata must fit between native ring and fanout signals");
    const auto combine_owner_headers = workspace.get_l1_empty_count_ptr(kCombineOwner ? kCombineOwnerHeaderOffset : 0);
    auto* const combine_final_ready = reinterpret_cast<uint64_t*>(
        workspace.get_l1_empty_count_ptr(kCombineOwner ? kCombineOwnerReadyOffset : 0));

    using L2KBlockDependency = sched::L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K>;

    // SF configs
    // One MN-major SF word per 128 K: an FP32 activation scale, or packed routed weight exponents
    DG_STATIC_ASSERT(BLOCK_K == 128, "Only one activation SF per K block is supported");
    DG_STATIC_ASSERT(SF_BLOCK_M == math::constexpr_align(BLOCK_M, 128u), "Invalid SF_BLOCK_M");
    const auto transform_sf_token_idx = [](const uint32_t& idx) {
        return (idx % 32) * 4 + idx / 32;
    };

    // Block weight SF (`kRoutedFP8`): tile `j` of 128 rows reads block row `j` for L2, and for L1 (64 gate and 64 up rows) block rows
    // `j & ~1` (gate) and `(j & ~1) + 1` (up), see `transform_fp8_block_sf_for_sm90_mega_moe`. Each stage loads the box of 4 block rows holding them
    DG_STATIC_ASSERT(not kRoutedFP8 or BLOCK_N == 128, "Block weight SF need tiles of one 128-row block");

    // MMA configs
    // Always swap A/B, packed FP4 routed weights are dequantized into registers (RS-WGMMA)
    // FP8 weights (shared experts, and routed experts with `kRoutedFP8`) are read from shared memory (SS-WGMMA)
    using WGMMA = typename mma::sm90::FP8MMARSSelector<BLOCK_M>::type;
    using SharedWGMMA = typename mma::sm90::FP8MMASelector<BLOCK_M>::type;
    using a_dtype_t = cutlass::float_e4m3_t;
    using shared_b_dtype_t = cutlass::float_e4m3_t;
#ifndef DG_SM90_MOE_M16_TWO_RESIDENT
    DG_STATIC_ASSERT(BLOCK_N == WGMMA::M * kNumMathWarpgroups, "Each math warpgroup computes 64 weight rows");
#endif
    DG_STATIC_ASSERT(SharedWGMMA::M == WGMMA::M and SharedWGMMA::K == WGMMA::K, "Shared and routed WGMMAs must share the accumulator layout");
    DG_STATIC_ASSERT(BLOCK_M <= 128, "BLOCK_M > 128 does not fit into the math registers");

    // Math warpgroup roles
    // Cooperative: both math warpgroups compute every task, 64 weight rows each
    // Ping-pong: one warpgroup computes a whole task, with its own TMA warp, schedule stage, pipeline stages and epilogue buffers
    constexpr uint32_t kNumPipelines = kPingPong ? kNumMathWarpgroups : 1;
    constexpr uint32_t kNumTaskMathWarpgroups = kNumMathWarpgroups / kNumPipelines;
    constexpr uint32_t kNumRowTiles = BLOCK_N / WGMMA::M / kNumTaskMathWarpgroups;
    constexpr uint32_t kNumEpilogueThreads = kNumTaskMathWarpgroups * 128;
    constexpr uint32_t kNumWGMMAsPerTile = BLOCK_K / WGMMA::K;
#ifdef DG_SM90_MOE_BULK_REGISTER_WEIGHTS
    constexpr bool kCommonSW128Registers = DG_SM90_MOE_BULK_REGISTER_WEIGHTS == 4;
    constexpr bool kCommonSW128Weights = DG_SM90_MOE_BULK_REGISTER_WEIGHTS == 3 or kCommonSW128Registers;
    constexpr bool kRegisterWeights = not kCommonSW128Weights or kCommonSW128Registers;
    constexpr bool kSparseBulkWeights = DG_SM90_MOE_BULK_REGISTER_WEIGHTS == 2;
    DG_STATIC_ASSERT(DG_SM90_MOE_BULK_REGISTER_WEIGHTS == 1 or kSparseBulkWeights or kCommonSW128Weights,
                     "Invalid bulk weight mode");
    DG_STATIC_ASSERT(not kCommonSW128Registers or kNumSMs == 264,
                     "SW128 register gather requires the resident M16 kernel");
    DG_STATIC_ASSERT(not kCommonSW128Weights or
                     (kRoutedFP8 and kNumSharedExperts == 1 and BLOCK_N == 128 and BLOCK_K == 128 and
                      (BLOCK_M == 16 or BLOCK_M == 32 or BLOCK_M == 64 or BLOCK_M == 128)),
                     "SW128 bulk weights require native SM90 FP8 128x128 tiles");
    // SFB TMA writes words [0,4). Keep the selector table and each stage's
    // record flag in the unused words, preserving the existing shared layout.
    constexpr uint32_t kBulkSelectorsBase = 8;
    constexpr uint32_t kBulkRawRecordWord = 31;
    DG_STATIC_ASSERT(kBulkSelectorsBase >= layout::kNumBlockSFWords and
                     kBulkSelectorsBase + 16 <= kBulkRawRecordWord and
                     kBulkRawRecordWord < layout::kNumBlockSFStageWords,
                     "Bulk weight metadata overlaps SFB");
#elif defined(DG_SM90_MOE_REGISTER_WEIGHTS) && DG_SM90_MOE_REGISTER_WEIGHTS
    constexpr bool kRegisterWeights = true;
#else
    constexpr bool kRegisterWeights = false;
#endif
    DG_STATIC_ASSERT(not kRegisterWeights or (kRoutedFP8 and BLOCK_M == 16 and BLOCK_N == 128 and
                     BLOCK_K == 128 and kNumStages == 4 and kNumRowTiles == 2 and kNumMathWarpgroups == 1 and
                     not kPingPong), "Register weights require two-resident SM90 M16");
#ifdef DG_SM90_MOE_M16_BYTE_PLANE_K_OVERLAP
#if !defined(DG_SM90_MOE_M16_BYTE_PLANE) || !defined(DG_SM90_MOE_BYTE_PLANE_CARRY_TREE)
#error "K-pair overlap needs the M16 carry packet"
#endif
    static_assert(kCommonSW128Registers and kRegisterWeights and kNumWGMMAsPerTile == 4 and kNumRowTiles == 2);
    static_assert(DG_SM90_MOE_M16_BYTE_PLANE_K_OVERLAP == 1 or DG_SM90_MOE_M16_BYTE_PLANE_K_OVERLAP == 2);
    constexpr bool kSeparateKPairGroups = DG_SM90_MOE_M16_BYTE_PLANE_K_OVERLAP == 2;
#else
    constexpr bool kSeparateKPairGroups = false;
#endif
    DG_STATIC_ASSERT(not kPingPong or (BLOCK_M <= 64 and kNumExperts / kNumRanks <= 64),
                     "Ping-pong needs the accumulators of 2 tiles in the 208 math registers");
    DG_STATIC_ASSERT(kNumPipelines <= kNumStages and kNumRowTiles <= 2, "Invalid ping-pong config");

    // FP8 routed weights sit in shared memory, so BLOCK_M 128 needs no swap: each math warpgroup takes 64 tokens as WGMMA A and
    // all 128 weight rows as WGMMA B. A thread then holds 2 tokens, whose 4 scale products fit behind the WGMMAs
    constexpr bool kTokensOnM = kRoutedFP8 and BLOCK_M == 128;
#ifdef DG_SM90_MOE_M128_TRANSPOSE
    static_assert(DG_SM90_MOE_M128_TRANSPOSE == 1 or DG_SM90_MOE_M128_TRANSPOSE == 2);
    static_assert(kTokensOnM and kCommonSW128Weights and not kRegisterWeights and
                  BLOCK_N == 128 and BLOCK_K == 128 and kNumStages == 5 and not kPingPong and
                  kNumRanks == 8 and kNumExperts == 352 and kNumSharedExperts == 1 and kNumTopk == 8 and
                  kHidden == 4096 and kIntermediateHidden == 2048 and kNumSMs == 132);
    constexpr bool kMathTokensOnM = false;
    constexpr bool kPacketM128 = DG_SM90_MOE_M128_TRANSPOSE == 2;
#else
    constexpr bool kMathTokensOnM = kTokensOnM;
    constexpr bool kPacketM128 = false;
#endif
#ifdef DG_SM90_MOE_M32_BYTE_PLANE
    static_assert(DG_SM90_MOE_M32_BYTE_PLANE == 1);
    static_assert(BLOCK_M == 32 and BLOCK_N == 128 and BLOCK_K == 128 and STORE_BLOCK_M_L2 == 32 and
                  kRoutedFP8 and kCommonSW128Weights and not kRegisterWeights and kNumStages == 9 and
                  kPingPong and kNumMathWarpgroups == 2 and kNumRowTiles == 2 and kNumBytesPerPull == 4096 and
                  kNumRanks == 8 and kNumExperts == 352 and kNumSharedExperts == 1 and kNumTopk == 8 and
                  kHidden == 4096 and kIntermediateHidden == 2048 and kNumSMs == 132 and
                  kNumMaxTokensPerRank == 9600 and kNumRingTokens == 11520 and kNumSFRingTokens == 184320);
    constexpr bool kPacketM32 = true;
#else
    constexpr bool kPacketM32 = false;
#endif
#ifdef DG_SM90_MOE_M64_BYTE_PLANE
    static_assert(DG_SM90_MOE_M64_BYTE_PLANE == 1 or DG_SM90_MOE_M64_BYTE_PLANE == 2);
    static_assert(BLOCK_M == 64 and BLOCK_N == 128 and BLOCK_K == 128 and STORE_BLOCK_M_L2 == 32 and
                  kRoutedFP8 and kCommonSW128Weights and not kRegisterWeights and kNumStages == 7 and
                  kPingPong and kNumMathWarpgroups == 2 and kNumRowTiles == 2 and kNumBytesPerPull == 4096 and
                  kNumRanks == 8 and kNumExperts == 352 and kNumSharedExperts == 1 and kNumTopk == 8 and
                  kHidden == 4096 and kIntermediateHidden == 2048 and kNumSMs == 132 and
                  kNumMaxTokensPerRank == 9600 and kNumRingTokens == 11520 and kNumSFRingTokens == 184320);
    constexpr bool kPacketM64 = true;
#else
    constexpr bool kPacketM64 = false;
#endif
#ifdef DG_SM90_MOE_M128_PACKET_B_PIPELINE
    static_assert(DG_SM90_MOE_M128_PACKET_B_PIPELINE == 1 and kMathTokensOnM and kCommonSW128Weights and
                  not kRegisterWeights and not kPingPong and kNumStages == 5 and kNumSMs == 132 and
                  kNumRanks == 8 and kNumExperts == 352 and kNumTopk == 8 and kNumSharedExperts == 1 and
                  kHidden == 4096 and kIntermediateHidden == 2048 and BLOCK_N == 128 and BLOCK_K == 128);
    constexpr uint32_t kPacketLookaheadBytes = 2 * layout::kBulkWeightTileBytes;
#else
    constexpr uint32_t kPacketLookaheadBytes = 0;
#endif
#ifdef DG_SM90_MOE_SHORT_M128_ACTIVATIONS
    DG_STATIC_ASSERT(kTokensOnM and kHasShared and BLOCK_K == 128 and sizeof(a_dtype_t) == 1,
                     "Short activation maps require a single FP8 SM90 M128 TMA atom");
#endif
    DG_STATIC_ASSERT(not kTokensOnM or (kNumRowTiles == 1 and BLOCK_M == WGMMA::M * kNumMathWarpgroups and BLOCK_N == SharedWGMMA::N),
                     "Each math warpgroup computes 64 tokens against the whole weight tile");

    // Swizzle configs
    constexpr uint32_t kSwizzleAMode = 128;
    constexpr uint32_t kSwizzleBMode = 64;
    constexpr uint32_t kSwizzleSharedBMode = 128;
    constexpr uint32_t kNumWeightBytesPerRow = BLOCK_K / 2;
    constexpr uint32_t kNumSharedWeightBytesPerRow = BLOCK_K;
    DG_STATIC_ASSERT(kNumWeightBytesPerRow == kSwizzleBMode and kNumSharedWeightBytesPerRow == kSwizzleSharedBMode, "Invalid weight swizzling");

    // Epilogue configs
    // L1 stores a whole `[BLOCK_M, 64]` FP8 tile with one TMA store, L2 stages `STORE_BLOCK_M_L2` tokens per 64-row tile
    constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;
    constexpr uint32_t kNumL2StoreRowBytes = WGMMA::M * sizeof(nv_bfloat16);
    constexpr uint32_t kNumL2StoreTiles = cute::max(kNumMathWarpgroups, kNumRowTiles);
    DG_STATIC_ASSERT(BLOCK_M % STORE_BLOCK_M_L2 == 0 and STORE_BLOCK_M_L2 % 16 == 0, "Invalid L2 store block M");
    constexpr uint32_t kNumBankGroupBytes = 16;

    // Shared memory
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Scheduler configs
    constexpr uint32_t kNumScheduleStages = 2;
    constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumMathThreads / kNumPipelines;

    // Amax exchange slots between the 2 CTAs of a cluster
    constexpr uint32_t kNumAmaxSlots = 2;

    struct EmptyCombineOwnerStorage {};
    struct SharedStorage {
        alignas(kSharedMemoryAlignment) uint32_t expert_token_count[kNumExperts];
        alignas(kSharedMemoryAlignment) uint8_t dispatch_send_buffer[kNumDispatchWarps][kNumBytesPerPull];
        union {
            alignas(kSharedMemoryAlignment) cutlass::float_e4m3_t l1[BLOCK_M * L1_OUT_BLOCK_N];
            alignas(kSharedMemoryAlignment) nv_bfloat16 l2[kNumL2StoreTiles][STORE_BLOCK_M_L2 * WGMMA::M];
        } smem_d[kNumPipelines];
        alignas(kSharedMemoryAlignment) a_dtype_t smem_a[kNumStages][BLOCK_M * BLOCK_K];
        alignas(kSharedMemoryAlignment) uint8_t smem_b[kNumStages][BLOCK_N * (kHasShared or kRoutedFP8 ? kNumSharedWeightBytesPerRow : kNumWeightBytesPerRow)];
        uint32_t smem_sfa[kNumStages][SF_BLOCK_M];
        uint32_t smem_sfb[kNumStages][kRoutedFP8 ? layout::kNumBlockSFStageWords : BLOCK_N];
        float4 amax_reduction[kNumMathWarps][BLOCK_M / 4];
        float4 peer_amax[kNumPipelines][kNumAmaxSlots][BLOCK_M / 4];
        task_info_t task_infos[kNumScheduleStages];
        Barrier dispatch_barriers[kNumDispatchWarps];
        Barrier full_barriers[kNumStages];
        Barrier empty_barriers[kNumStages];
        Barrier peer_amax_full_barriers[kNumPipelines][kNumAmaxSlots];
        Barrier combine_barriers[kNumMathWarps * 2];
        Barrier task_info_full_barriers[kNumScheduleStages];
        Barrier task_info_empty_barriers[kNumScheduleStages];
        // Persistent through combine's reuse of the earlier shared workspace.
        [[no_unique_address]] std::conditional_t<kCombineOwner, CombineOwnerLayout, EmptyCombineOwnerStorage> combine_owner;
#ifdef DG_SM90_MOE_M128_PACKET_B_PIPELINE
        Barrier packet_full[2];
        Barrier packet_empty[2];
        uint32_t packet_end[2];
#endif
    };
    constexpr uint32_t kNumReusableSmemBytes = offsetof(SharedStorage, peer_amax);
    constexpr uint32_t kNativeSharedStorageEnd =
        offsetof(SharedStorage, task_info_empty_barriers) + sizeof(SharedStorage::task_info_empty_barriers);
    DG_STATIC_ASSERT(not kCombineOwner or
                     sizeof(SharedStorage) == math::constexpr_align(kNativeSharedStorageEnd, kSharedMemoryAlignment),
                     "Combine ownership storage must fit in the existing shared allocation");
    DG_STATIC_ASSERT(not kRoutedFP8 or (offsetof(SharedStorage, smem_sfb) % 128 == 0 and sizeof(SharedStorage::smem_sfb[0]) % 128 == 0),
                     "Block weight SF TMA destinations must be 128-byte aligned");
    DG_STATIC_ASSERT(sizeof(SharedStorage) + kPacketLookaheadBytes <= 232448, "Shared storage exceeds the SM90 shared memory per block");
#ifdef DG_SM90_MOE_M16_TWO_RESIDENT
    DG_STATIC_ASSERT(sizeof(SharedStorage) <= 113 * 1024,
                     "Leave one KiB per CTA for the system shared memory reserve");
#endif
    if (threadIdx.x == 0) {
        uint32_t num_dynamic_smem_bytes;
        asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(num_dynamic_smem_bytes));
        DG_DEVICE_ASSERT(sizeof(SharedStorage) + kPacketLookaheadBytes <= num_dynamic_smem_bytes);
    }
    SharedStorage &shared_storage = *reinterpret_cast<SharedStorage*>(smem_buffer);
#ifdef DG_SM90_MOE_M128_PACKET_B_PIPELINE
    static_assert(sizeof(SharedStorage) == 199680);
    static_assert(offsetof(SharedStorage, packet_full) >= kNumReusableSmemBytes);
    // The packet stream has its own two slots. Its terminal marker may be
    // consumed after math starts using the earlier shared regions for combine.
    const auto packet_full = [&](uint32_t slot) {
        return &shared_storage.packet_full[slot];
    };
    const auto packet_empty = [&](uint32_t slot) {
        return &shared_storage.packet_empty[slot];
    };
    const auto packet_tile = [&](uint32_t slot) {
        return smem_buffer + sizeof(SharedStorage) + slot * layout::kBulkWeightTileBytes;
    };
#endif

    // Send buffers
    constexpr auto pull_layout = layout::Data(kNumBytesPerPull);
    const auto smem_send_buffers = layout::Buffer(
        pull_layout, kNumDispatchWarps, 1,
        static_cast<void*>(shared_storage.dispatch_send_buffer));

    // Initialization
    if (warp_idx == 0) {
        // Clean shared memory
        constexpr uint32_t kNumExpertCountUint4 = math::constexpr_ceil_div<uint32_t>(kNumExperts * sizeof(uint32_t), sizeof(uint4));
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumExpertCountUint4; i += 32)
            ptx::st_shared(reinterpret_cast<uint4*>(shared_storage.expert_token_count) + i, 0u, 0u, 0u, 0u);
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
                // Arrive at A + B (one producer with ping-pong), released by every math warp of the task
#ifdef DG_SM90_MOE_M128_PACKET_B_PIPELINE
                // A/SFA, SFB, and one shared-proxy publication from each B decoder.
                shared_storage.full_barriers[i].init(4);
#else
                shared_storage.full_barriers[i].init(kPingPong ? 1 : 2);
#endif
                shared_storage.empty_barriers[i].init(kNumTaskMathWarpgroups * 4);
            }
#ifdef DG_SM90_MOE_M128_PACKET_B_PIPELINE
            #pragma unroll
            for (uint32_t slot = 0; slot < 2; ++slot) {
                packet_full(slot)->init(1);
                packet_empty(slot)->init(2);
                ptx::st_shared(&shared_storage.packet_end[slot], 0u);
            }
#endif
            #pragma unroll
            for (uint32_t i = 0; i < kNumPipelines * kNumAmaxSlots; ++ i)
                shared_storage.peer_amax_full_barriers[i / kNumAmaxSlots][i % kNumAmaxSlots].init(1);
            #pragma unroll
            for (uint32_t i = 0; i < kNumMathWarps * 2; ++ i)
                shared_storage.combine_barriers[i].init(1);
            #pragma unroll
            for (uint32_t i = 0; i < kNumScheduleStages; ++ i) {
                shared_storage.task_info_full_barriers[i].init(1);
                shared_storage.task_info_empty_barriers[i].init(kNumScheduleConsumerThreads);
            }
        }
        cutlass::arch::fence_barrier_init();
    }
#ifdef DG_SM90_MOE_BULK_REGISTER_WEIGHTS
    if constexpr (kSparseBulkWeights) {
        if (threadIdx.x < 16)
            shared_storage.smem_sfb[0][kBulkSelectorsBase + threadIdx.x] =
                layout::bulk_weight_byte_selector(threadIdx.x);
    }
#endif
    cute::cluster_sync();

    // Wait for primary kernel completion
    cudaGridDependencySynchronize();

    // Task scheduler
    constexpr uint32_t kNumTaskGroupMBlocks = kTokensOnM ? sched::kNumSM90TaskGroupMBlocks : 1;
    auto scheduler = sched::MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank,
        kNumSMs, kNumRanks,
        kNumRingBlocks, /*kNumLocalityDomains=*/ 1,
        kNumSharedExperts, false, kPingPong, kNumTaskGroupMBlocks>(
            workspace,
            shared_storage.task_info_full_barriers,
            shared_storage.task_info_empty_barriers,
            shared_storage.task_infos
    );

    // GEMM pipeline and TMA phases
    // With ping-pong, pipeline `i` owns the stages `[stage_begin, stage_end)`
    uint32_t stage_begin = 0, stage_end = kNumStages;
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == stage_end - 1 ? stage_begin : stage_idx + 1;
        phase ^= stage_idx == stage_begin;
    };
    const auto bind_to_pipeline = [&](const uint32_t& pipeline_idx) {
        stage_begin = pipeline_idx * kNumStages / kNumPipelines;
        stage_end = (pipeline_idx + 1) * kNumStages / kNumPipelines;
        stage_idx = stage_begin;
        scheduler.bind_to_sched_stage(pipeline_idx);
    };

    // Intra-SM Barrier indices
    constexpr uint32_t kDispatchBarrierIdx = 0;
    constexpr uint32_t kDispatchWithMathBarrierIdx = 1;
    constexpr uint32_t kMathFullBarrierIdx = 2;
    constexpr uint32_t kMathWGBarrierStartIdx = 3;
    constexpr uint32_t kDispatchReadyBarrierIdx = kMathWGBarrierStartIdx + kNumMathWarpgroups;
#ifdef DG_SM90_MOE_416_PLANNER
    // Uniform for every warp and CTA; host initializes before each graph call.
    const bool early_shared=ptx::ld_volatile(workspace.get_l1_empty_count_ptr(kPlannerBase+200704/4+1281))!=0;
#else
    constexpr bool early_shared=false;
#endif

    // NVLink barrier tags
    constexpr uint32_t kBeforeDispatchPullBarrierTag = 1;
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 2;

    // Adjust registers
    // NOTES: FP8 routed weights hold no FP4 fragments, so BLOCK_M 128 fits above 64 local experts with a middle split
    constexpr bool kUseMoreMathRegisters = kNumExpertsPerRank <= 64;
    constexpr bool kUseMiddleMathRegisters = kRoutedFP8 and not kUseMoreMathRegisters and BLOCK_M > 64;
#ifdef DG_SM90_MOE_M16_TWO_RESIDENT
#ifdef DG_SM90_MOE_416_PLANNER
    constexpr uint32_t kNumDispatchRegisters = 48;
    constexpr uint32_t kNumNonMathRegisters = 24;
#else
    constexpr uint32_t kNumDispatchRegisters = kNumBytesPerPull == 2048 ? 48 : 40;
    constexpr uint32_t kNumNonMathRegisters = kNumBytesPerPull == 2048 ? 24 : 32;
#endif
    constexpr uint32_t kNumMathRegisters = 168;
    constexpr uint32_t kCtaRegisterLimit = 384 * 80;
#else
    // Preserve the existing composed register allocation outside resident M16.
#if defined(DG_SM90_MOE_M64_PULL_VARIANT)
    constexpr bool kPullNeedsMoreDispatch = true;
#else
    constexpr bool kPullNeedsMoreDispatch = false;
#endif
    constexpr uint32_t kNumDispatchRegisters = (kMixedFanout or kPullNeedsMoreDispatch) ? 56 : (kUseMiddleMathRegisters ? 72 : (kUseMoreMathRegisters ? 48 : 96));
#ifdef DG_SM90_MOE_M128_PACKET_B_PIPELINE
    constexpr uint32_t kNumNonMathRegisters = 48;
    constexpr uint32_t kNumMathRegisters = 200;
#else
    constexpr uint32_t kNumNonMathRegisters = (kMixedFanout or kPullNeedsMoreDispatch) ? 32 : (kUseMiddleMathRegisters ? 48 : (kUseMoreMathRegisters ? 40 : 72));
    constexpr uint32_t kNumMathRegisters = kUseMiddleMathRegisters ? 192 : (kUseMoreMathRegisters ? 208 : 168);
#endif
    constexpr uint32_t kCtaRegisterLimit = 64512;
#endif
    DG_STATIC_ASSERT(kUseMoreMathRegisters or kUseMiddleMathRegisters or BLOCK_M <= 64, "BLOCK_M > 64 does not fit into the reduced math registers");
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonMathRegisters * kNumNonMathThreads +
                     kNumMathRegisters * kNumMathThreads <= kCtaRegisterLimit,
                     "Too many registers");

    // Grid sync index assignments (dispatch and math use separate counters to avoid conflicts)
    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kMathGridSyncIndex = 1;

    // TMA copies of the weights with SF of a K block into the current stage, returns their bytes
    const auto load_weights = [&](const task_info_t& task_info, const uint32_t& k_block_idx
#ifdef DG_SM90_MOE_M128_PACKET_B_PIPELINE
                                  , uint8_t* packet_destination = nullptr, Barrier* packet_ready = nullptr
#endif
                                  ) {
        const auto tensor_map_b_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_weights :
                                      task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_weights :
                                      task_info.block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights :
                                    /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights;
        const auto tensor_map_sfb_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_weights_sf :
                                        task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_weights_sf :
                                        task_info.block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights_sf :
                                      /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights_sf;
        const auto num_k_blocks = task_info.shape_k / BLOCK_K;
        const auto n_block_idx = task_info.n_cluster_idx * 2 + cta_rank_in_cluster;

        // The weight descriptors split N into 2 halves, and their K is in bytes
        const uint32_t half_n = task_info.shape_n / 2, n_idx = n_block_idx * BLOCK_N, half_idx = n_idx >= half_n;
        const uint32_t half_n_idx = n_idx - half_idx * half_n, expert_idx = task_info.is_shared() ? 0 : task_info.local_expert_idx;
#ifdef DG_SM90_MOE_BULK_REGISTER_WEIGHTS
        constexpr uint32_t kRoutedW1Tiles = (kNumExperts / kNumRanks) * (L1_SHAPE_N / BLOCK_N) * (L1_SHAPE_K / BLOCK_K);
        constexpr uint32_t kRoutedW2Tiles = (kNumExperts / kNumRanks) * (L2_SHAPE_N / BLOCK_N) * (L2_SHAPE_K / BLOCK_K);
        constexpr uint32_t kSharedW1Tiles = kNumSharedExperts * (L1_SHAPE_N / BLOCK_N) * (L1_SHAPE_K / BLOCK_K);
        const uint32_t projection_offset = task_info.block_phase == sched::BlockPhase::Linear1 ? 0 :
            task_info.block_phase == sched::BlockPhase::Linear2 ? kRoutedW1Tiles :
            task_info.block_phase == sched::BlockPhase::SharedLinear1 ? kRoutedW1Tiles + kRoutedW2Tiles :
                kRoutedW1Tiles + kRoutedW2Tiles + kSharedW1Tiles;
        const uint32_t tile = projection_offset +
            (expert_idx * (task_info.shape_n / BLOCK_N) + n_block_idx) * num_k_blocks + k_block_idx;
        uint32_t num_weight_bytes = layout::kBulkWeightTileBytes;
        uint32_t offset = tile * layout::kBulkWeightTileBytes;
        if constexpr (kSparseBulkWeights) {
            const uint32_t entry = bulk_directory[tile];
            const uint32_t first = (entry >> 1) * 16;
            const uint32_t last = (static_cast<uint32_t>(bulk_directory[tile + 1]) >> 1) * 16;
            num_weight_bytes = last - first;
            offset = first;
            const uint32_t raw_record = entry & 1u;
            DG_DEVICE_ASSERT(last <= bulk_weight_bytes and last > first and
                             num_weight_bytes <= layout::kBulkWeightTileBytes and
                             (raw_record ? num_weight_bytes == layout::kBulkWeightTileBytes :
                                           num_weight_bytes >= layout::kBulkTailBase + 8));
            shared_storage.smem_sfb[stage_idx][kBulkRawRecordWord] = raw_record;
        }
        // A common SW128 tile already has the byte order produced by the
        // original swizzled TMA, so the SS WGMMA descriptor stays unchanged.
#if defined(DG_SM90_MOE_M128_PACKET_B_PIPELINE)
        packet_ready->arrive_and_expect_tx(num_weight_bytes);
        ptx::tma_load_1d(packet_destination, bulk_weights + offset, packet_ready, num_weight_bytes,
                         cute::TMA::CacheHintSm100::EVICT_NORMAL);
#elif defined(DG_SM90_MOE_SW128_BULK_EVICT_NORMAL)
        constexpr auto bulk_hint = kCommonSW128Weights and not kCommonSW128Registers ? cute::TMA::CacheHintSm100::EVICT_NORMAL :
                                                        cute::TMA::CacheHintSm100::EVICT_FIRST;
        ptx::tma_load_1d(shared_storage.smem_b[stage_idx], bulk_weights + offset,
                         &shared_storage.full_barriers[stage_idx], num_weight_bytes, bulk_hint);
#else
        ptx::tma_load_1d(shared_storage.smem_b[stage_idx], bulk_weights + offset,
                         &shared_storage.full_barriers[stage_idx], num_weight_bytes);
#endif
#else
        if (kRoutedFP8 or task_info.is_shared()) {
#if defined(DG_SM90_MOE_M16_NATIVE_CACHE)
            constexpr uint32_t kCacheMode = DG_SM90_MOE_M16_NATIVE_CACHE;
            DG_STATIC_ASSERT(kCacheMode >= 1 and kCacheMode <= 3, "Invalid native M16 weight cache mode");
            constexpr auto kStreamingHint = static_cast<uint64_t>(
                kCacheMode == 3 ? cute::TMA::CacheHintSm100::EVICT_LAST : cute::TMA::CacheHintSm100::EVICT_FIRST);
            if (kCacheMode != 2 or not task_info.is_shared()) {
                tma::copy_nd<BLOCK_K, BLOCK_N, kSwizzleSharedBMode, shared_b_dtype_t, 4, kStreamingHint>(
                    tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], reinterpret_cast<shared_b_dtype_t*>(shared_storage.smem_b[stage_idx]), 1,
                    k_block_idx * BLOCK_K, half_n_idx, half_idx, expert_idx);
            } else {
                tma::copy_nd<BLOCK_K, BLOCK_N, kSwizzleSharedBMode, shared_b_dtype_t, 4>(
                    tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], reinterpret_cast<shared_b_dtype_t*>(shared_storage.smem_b[stage_idx]), 1,
                    k_block_idx * BLOCK_K, half_n_idx, half_idx, expert_idx);
            }
#else
            tma::copy_nd<BLOCK_K, BLOCK_N, kSwizzleSharedBMode, shared_b_dtype_t, 4>(
                tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], reinterpret_cast<shared_b_dtype_t*>(shared_storage.smem_b[stage_idx]), 1,
                k_block_idx * BLOCK_K, half_n_idx, half_idx, expert_idx);
#endif
        } else {
            tma::copy_nd<kNumWeightBytesPerRow, BLOCK_N, kSwizzleBMode, uint8_t, 4>(
                tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], 1,
                k_block_idx * kNumWeightBytesPerRow, half_n_idx, half_idx, expert_idx);
        }
        const uint32_t num_weight_bytes = BLOCK_N * (kRoutedFP8 or task_info.is_shared() ? kNumSharedWeightBytesPerRow : kNumWeightBytesPerRow);
#endif
        // Weight SF: with `kRoutedFP8`, the box of 4 block rows (128x128 block scales) starting at `n_block_idx & ~3`;
        // otherwise the `BLOCK_N` per-row SF words at `n_idx`
        constexpr uint32_t kNumSFBBoxWords = kRoutedFP8 ? layout::kNumBlockSFWords : BLOCK_N;
        tma::copy<kNumSFBBoxWords, 1, 0>(
            tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx],
            kRoutedFP8 ? n_block_idx & ~(layout::kNumBlockSFWords - 1) : n_idx, expert_idx * num_k_blocks + k_block_idx);
#ifdef DG_SM90_MOE_M128_PACKET_B_PIPELINE
        return kNumSFBBoxWords * static_cast<uint32_t>(sizeof(uint32_t));
#else
        return num_weight_bytes + kNumSFBBoxWords * static_cast<uint32_t>(sizeof(uint32_t));
#endif
    };

    // Different warp roles
    if (warp_idx < kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();

#ifdef DG_SM90_MOE_416_PLANNER
        // Research-only, same-protocol EP8 calls with 16 tokens/source at
        // most, a fixed 128-entry catalog and 52 physical slots per rank.
        DG_DEVICE_ASSERT(num_tokens <= 16);
        if (sm_idx == 0) {
            constexpr uint32_t kScratchOffset=200704/sizeof(uint32_t);
            constexpr uint32_t kWordsPerSource=kNumExperts/4; // 104
            constexpr uint32_t kCandidates=128;
            static_assert(kNumDispatchThreads==128 and kNumDispatchWarps==4);
            static_assert(kWordsPerSource*kNumRanks<=832);
            static_assert(200704+8192 < 65536*sizeof(uint32_t));
            auto* const scratch=workspace.get_l1_empty_count_ptr(kPlannerBase+kScratchOffset);
            auto* const mapping=workspace.get_l1_empty_count_ptr(kPlannerBase+320);
#if defined(DG_SM90_MOE_416_COMMOPT) && DG_SM90_MOE_416_COMMOPT == 2
            // Explicit read-only 128 x 2 catalog; host validates tensor metadata.
            DG_DEVICE_ASSERT(replica_catalog != nullptr);
            const auto* candidates=replica_catalog;
#else
            const auto* candidates=reinterpret_cast<const int*>(workspace.get_l1_empty_count_ptr(kPlannerBase+64));
#endif
            auto* const shared=reinterpret_cast<uint32_t*>(shared_storage.dispatch_send_buffer);
            auto* const generation=scratch+848;
            auto* const totals=scratch+849;
            auto* const moves=reinterpret_cast<int*>(scratch+1265);
            if(thread_idx==0)shared[0]=ptx::atomic_add(generation,1u)+1u;
            ordered_ptx::sync_aligned(kNumDispatchThreads,kDispatchBarrierIdx);
            const uint32_t g=shared[0];
            for(uint32_t k=thread_idx;k<num_tokens*kNumTopk;k+=kNumDispatchThreads) {
#if defined(DG_SM90_MOE_416_COMMOPT) && (DG_SM90_MOE_416_COMMOPT & 2)
                const int expert=input_to_physical(static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[k]));
#else
                const int expert=static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[k]);
#endif
                if(expert>=0 and expert<static_cast<int>(kNumExperts))
                    atomicAdd_block(shared_storage.expert_token_count+expert,1);
            }
            ordered_ptx::sync_aligned(kNumDispatchThreads,kDispatchBarrierIdx);
            if(thread_idx<kWordsPerSource) {
                const uint32_t e=thread_idx*4;
                const uint32_t packed=shared_storage.expert_token_count[e] |
                    (shared_storage.expert_token_count[e+1]<<8) |
                    (shared_storage.expert_token_count[e+2]<<16) |
                    (shared_storage.expert_token_count[e+3]<<24);
                #pragma unroll
                for(uint32_t peer=0;peer<kNumRanks;++peer) {
                    auto* dest=sym_buffer.map(scratch+sym_buffer.rank_idx*kWordsPerSource+thread_idx,peer);
                    *reinterpret_cast<volatile uint32_t*>(dest)=packed;
                }
            }
            if(thread_idx==0) {
                #pragma unroll
                for(uint32_t peer=0;peer<kNumRanks;++peer) {
                    auto* dest=sym_buffer.map(scratch+832+sym_buffer.rank_idx,peer);
                    *reinterpret_cast<volatile uint32_t*>(dest)=num_tokens>0?1u:0u;
                }
            }
            __threadfence_system();
            // The candidate retains the 128-thread CTA barrier and per-peer
            // system release/acquire. CTA-to-system transitivity and mapped
            // peer-buffer aliasing require independent stress verification.
            ordered_ptx::sync_aligned(kNumDispatchThreads,kDispatchBarrierIdx);
#if defined(DG_SM90_MOE_416_COMMOPT) && ((DG_SM90_MOE_416_COMMOPT & 1) || DG_SM90_MOE_416_COMMOPT == 2)
            // The first eight threads publish/wait below. Other threads prepare
            // identity entries and the empty move list while peers arrive.
            if(thread_idx>=kNumRanks) {
                for(uint32_t e=thread_idx-kNumRanks;e<kNumExperts;e+=kNumDispatchThreads-kNumRanks)mapping[e]=e;
                if(thread_idx<kNumRanks+16)moves[thread_idx-kNumRanks]=-1;
                __threadfence_block();
            }
#endif
            if(thread_idx<kNumRanks) {
                auto* ready=sym_buffer.map(scratch+840+sym_buffer.rank_idx,thread_idx);
                asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ready),"r"(g) : "memory");
                const auto begin=clock64();
                while(ptx::ld_acq_sys(scratch+840+thread_idx)!=g) {
                    if(clock64()-begin>2500000000ull)DG_DEVICE_ASSERT(false and "416 planner ready timeout");
                    __nanosleep(64);
                }
            }
            ordered_ptx::sync_aligned(kNumDispatchThreads,kDispatchBarrierIdx);
            if(thread_idx<kWordsPerSource) {
                uint32_t s0=0,s1=0,s2=0,s3=0;
                #pragma unroll
                for(uint32_t peer=0;peer<kNumRanks;++peer) {
                    const uint32_t v=ptx::ld_volatile(scratch+peer*kWordsPerSource+thread_idx);
                    s0+=v&255u;s1+=(v>>8)&255u;s2+=(v>>16)&255u;s3+=v>>24;
                }
                const uint32_t e=thread_idx*4;
                shared_storage.expert_token_count[e]=totals[e]=s0;
                shared_storage.expert_token_count[e+1]=totals[e+1]=s1;
                shared_storage.expert_token_count[e+2]=totals[e+2]=s2;
                shared_storage.expert_token_count[e+3]=totals[e+3]=s3;
            }
            if(thread_idx<kNumRanks)shared[10+thread_idx]=ptx::ld_volatile(scratch+832+thread_idx);
            ordered_ptx::sync_aligned(kNumDispatchThreads,kDispatchBarrierIdx);
#if !defined(DG_SM90_MOE_416_COMMOPT) || (!(DG_SM90_MOE_416_COMMOPT & 1) && DG_SM90_MOE_416_COMMOPT != 2)
            for(uint32_t e=thread_idx;e<kNumExperts;e+=kNumDispatchThreads)mapping[e]=e;
            if(thread_idx<16)moves[thread_idx]=-1;
            __threadfence_block();
            ordered_ptx::sync_aligned(kNumDispatchThreads,kDispatchBarrierIdx);
#endif
            if(thread_idx<kNumRanks) {
                uint32_t load=shared[10+thread_idx];
                for(uint32_t e=thread_idx*kNumExpertsPerRank;e<(thread_idx+1)*kNumExpertsPerRank;++e)
                    load+=(shared_storage.expert_token_count[e]+15u)/16u;
                shared[2+thread_idx]=load;
            }
            ordered_ptx::sync_aligned(kNumDispatchThreads,kDispatchBarrierIdx);
            // One candidate per dispatch lane; four warp winners are reduced
            // deterministically to one CTA winner. All warps take each barrier.
            const int src=candidates[2*thread_idx], dst=candidates[2*thread_idx+1];
            bool used=false;
            for(uint32_t move=0;move<8;++move) {
                bool valid=not used and src>=0 and src<kNumExperts and dst>=0 and dst<kNumExperts and
                    src/kNumExpertsPerRank!=dst/kNumExpertsPerRank and src%kNumExpertsPerRank<36 and dst%kNumExpertsPerRank>=36 and
                    shared_storage.expert_token_count[src]>=1 and shared_storage.expert_token_count[src]<=16 and
                    shared_storage.expert_token_count[dst]==0;
                const int from=valid?static_cast<int>(shared[2+src/kNumExpertsPerRank]):-1;
                const int to=valid?static_cast<int>(shared[2+dst/kNumExpertsPerRank]):-1;
                valid=valid and from>=to+2;
                const uint32_t primary=valid?(static_cast<uint32_t>(from)<<16)|(65535u-static_cast<uint32_t>(to)):0u;
                const uint32_t warp_primary=__reduce_max_sync(0xffffffffu,primary);
                const uint32_t secondary=valid and primary==warp_primary?static_cast<uint32_t>((src*kNumExperts+dst)*128+thread_idx):0xffffffffu;
                const uint32_t warp_secondary=__reduce_min_sync(0xffffffffu,secondary);
                if(lane_idx==0) {shared[24+warp_idx]=warp_primary;shared[28+warp_idx]=warp_secondary;}
                ordered_ptx::sync_aligned(kNumDispatchThreads,kDispatchBarrierIdx);
                if(warp_idx==0) {
                    const uint32_t wp=lane_idx<kNumDispatchWarps?shared[24+lane_idx]:0u;
                    const uint32_t bestp=__reduce_max_sync(0xffffffffu,wp);
                    const uint32_t ws=lane_idx<kNumDispatchWarps and wp==bestp?shared[28+lane_idx]:0xffffffffu;
                    const uint32_t best=__reduce_min_sync(0xffffffffu,ws);
                    if(lane_idx==0) {
                        shared[32]=best;
                        if(best!=0xffffffffu) {
                            const uint32_t pair=best/128,best_src=pair/kNumExperts,best_dst=pair%kNumExperts;
                            --shared[2+best_src/kNumExpertsPerRank];++shared[2+best_dst/kNumExpertsPerRank];mapping[best_src]=best_dst;
                            moves[2*move]=static_cast<int>(best_src);moves[2*move+1]=static_cast<int>(best_dst);
                            __threadfence_block();
                        }
                    }
                }
                ordered_ptx::sync_aligned(kNumDispatchThreads,kDispatchBarrierIdx);
                const uint32_t best=shared[32];
                if(best==0xffffffffu)break;
                const uint32_t pair=best/128,best_src=pair/kNumExperts,best_dst=pair%kNumExperts;
                if(src==static_cast<int>(best_src) or dst==static_cast<int>(best_dst))used=true;
            }
            for(uint32_t e=thread_idx;e<kNumExperts;e+=kNumDispatchThreads)shared_storage.expert_token_count[e]=0;
            ordered_ptx::sync_aligned(kNumDispatchThreads,kDispatchBarrierIdx);
        }
#endif

        // Dispatch warps
        const auto relay_base = [&](uint32_t bank) {
            return buffer.combine_token_buffer.get_rank_buffer(bank)
                .get_data_buffer(kColdSourceMaxTokens).get_base_ptr<uint8_t>();
        };
        const auto relay_ready = [&](uint32_t bank) {
            return reinterpret_cast<uint64_t*>(relay_base(bank) + kRelayPayloadBytes);
        };
        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
#ifdef DG_SM90_MOE_M16_COMPACT_PREFIX
        DG_STATIC_ASSERT(kNumSMs == 264 and BLOCK_M == 16 and kRoutedFP8 and not kPingPong,
                         "Compact prefix is only available for the resident M16 path");
        constexpr bool kCompactPrefix = true;
#else
        constexpr bool kCompactPrefix = false;
#endif
        const bool single_source_cta = kCompactPrefix and num_tokens <= kNumDispatchWarps * kNumTokensPerWarp;
        const auto read_topk_idx = [&](const auto& process) {
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                // Allocate slots for each token-topk
                int expert_idx = -1;
                if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
                    expert_idx = static_cast<int>(
                        buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[i * kNumTopk + lane_idx]);
#ifdef DG_SM90_MOE_416_PLANNER
                    expert_idx = remap_expert(expert_idx);
#endif
                    if (expert_idx >= 0)
                        process(i * kNumTopk + lane_idx, expert_idx);
                }
                __syncwarp();
            }
        };

        if (not single_source_cta) {
            // Count experts' tokens and obtain a disjoint range per CTA.
            read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
                atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
            });
            ordered_ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                const uint32_t local_count = shared_storage.expert_token_count[i];
                if (kCompactPrefix and local_count == 0)
                    continue;
                const uint64_t send_value = (kCompactPrefix ? 0ull : (1ull << 32)) | local_count;
                shared_storage.expert_token_count[i] = static_cast<uint32_t>(
                    ptx::atomic_add(workspace.get_expert_send_count_ptr(i), send_value));
            }
            ordered_ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
        }

        // Write the stock forward route in both modes so every receiver has a fallback.
        const auto write_source_index = [&](const uint32_t& token_topk_idx, const int& expert_idx) {
            const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
            const auto dst_slot_idx = atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
            const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
            *sym_buffer.map(dst_ptr, dst_rank_idx) = token_topk_idx;
            return dst_slot_idx;
        };
        const auto write_inverse_rows = [&]() {
            const uint32_t token_subgroup = 0xffu << (lane_idx & ~7u);
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens; i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                const uint32_t token_topk_idx = i * kNumTopk + lane_idx;
                uint32_t dst_rank = kNumRanks, word = 0;
                if (i + lane_idx / kNumTopk < num_tokens) {
                    auto expert = static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_topk_idx]);
#ifdef DG_SM90_MOE_416_PLANNER
                    expert = remap_expert(expert);
#endif
                    if (expert >= 0) {
                        const auto queue_slot = write_source_index(token_topk_idx, expert);
                        dst_rank = expert / kNumExpertsPerRank;
                        word = ((expert % kNumExpertsPerRank) << 16u) + queue_slot + 1u;
                    }
                }
                const uint32_t own_peer = dst_rank < kNumRanks and dst_rank != sym_buffer.rank_idx ? 1u << dst_rank : 0;
                uint32_t peers = __reduce_or_sync(token_subgroup, own_peer);
                if constexpr (kPeerRelay)
                    word |= peers << kRelayPeerShift;
                while (peers) {
                    const uint32_t peer = __ffs(peers) - 1;
                    auto* slot = fanout_rows + sym_buffer.rank_idx * kNumMaxTokensPerRank * kNumTopk + token_topk_idx;
                    *sym_buffer.map(slot, peer) = peer == dst_rank ? word : 0;
                    peers &= peers - 1;
                }
                __syncwarp();
            }
        };
        if constexpr (kDirectFanout) {
            if (not kMixedFanout or num_tokens >= kHotSourceMinTokens)
                write_inverse_rows();
            else
                read_topk_idx(write_source_index);
        } else {
            read_topk_idx(write_source_index);
        }

        if constexpr (kCombineOwner) {
            // Markers from an earlier graph invocation can carry the same grid ID.
            const uint32_t rows = cute::min(num_tokens, kNumMaxTokensPerRank);
            for (uint32_t row = sm_idx * kNumDispatchThreads + thread_idx; row < rows;
                 row += kNumSMs * kNumDispatchThreads)
                combine_final_ready[row] = 0;
        }
        if constexpr (kPeerRelay) {
            // No current routed write can reach the combine buffer before tag 1.
            // Clear both banks even on an ineligible receiver for replay and hot-rank changes.
            for (uint32_t i = sm_idx * kNumDispatchThreads + thread_idx; i < kNumMaxTokensPerRank;
                 i += kNumSMs * kNumDispatchThreads) {
                relay_ready(0)[i] = 0;
                relay_ready(1)[i] = 0;
            }
        }

        if (not single_source_cta) {
            comm::grid_sync<kNumSMs, kDispatchGridSyncIndex>(
                workspace, sm_idx, thread_idx,
                [=]() { ordered_ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }
            );
        } else if (sm_idx == 0) {
            ordered_ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
        }

        // Write expert count
        if (sm_idx == 0) {
            uint32_t has_routes = 0;
            // Clear the peers' combine readiness, and push this launch's grid index + 1 (never zero) to every peer
            if (thread_idx < kNumRanks) {
                *workspace.get_combine_ready_grid_idx_ptr(thread_idx) = 0;
                *sym_buffer.map(workspace.get_peer_grid_idx_ptr(sym_buffer.rank_idx), thread_idx) = ptx::get_grid_idx() + 1;
            }
            __syncwarp();

            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                const auto dst_rank_idx = i / kNumExpertsPerRank;
                const auto dst_local_expert_idx = i % kNumExpertsPerRank;
                const uint64_t expert_status = kCompactPrefix ?
                    (static_cast<uint64_t>(kNumSMs) << 32) | (single_source_cta ?
                        shared_storage.expert_token_count[i] :
                        static_cast<uint32_t>(*workspace.get_expert_send_count_ptr(i))) :
                    *workspace.get_expert_send_count_ptr(i);
                if constexpr (kDirectFanout)
                    has_routes |= static_cast<uint32_t>(expert_status);
                *sym_buffer.map(
                    workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
                    dst_rank_idx) = expert_status & 0xffffffff;
                ordered_ptx::atomic_add_sys(
                    sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                    expert_status);
            }
            if constexpr (kDirectFanout) {
                const auto warp_has_routes = __reduce_or_sync(0xffffffff, has_routes);
                if (lane_idx == 0)
                    shared_storage.expert_token_count[warp_idx] = warp_has_routes;
            }
        }
        ordered_ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
        if constexpr (kDirectFanout) {
            if (sm_idx == 0 and thread_idx < kNumRanks) {
                uint32_t has_routes = 0;
                #pragma unroll
                for (uint32_t warp = 0; warp < kNumDispatchWarps; ++warp)
                    has_routes |= shared_storage.expert_token_count[warp];
                *sym_buffer.map(fanout_sources + sym_buffer.rank_idx, thread_idx) =
                    has_routes != 0 ? (kMixedFanout ? num_tokens : 1u) : 0u;
                if constexpr (kCombineOwner) {
                    const uint32_t header = num_tokens | kCombineOwnerSupported |
                                            (has_routes != 0 ? kCombineOwnerHasRoutes : 0u);
                    *sym_buffer.map(combine_owner_headers + sym_buffer.rank_idx, thread_idx) = header;
                }
            }
        }

        // Barrier before pulling
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                             kDispatchGridSyncIndex, kBeforeDispatchPullBarrierTag>(
            workspace, sym_buffer, sm_idx, thread_idx,
            [=]() { ordered_ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            /* After the grid sync above, there is no more writes by other SMs (except 0) */ false,
            /* After the NVLink barrier, there is a grid sync */ true
        );

        if constexpr (kDirectFanout)
            asm volatile("fence.proxy.alias;" ::: "memory");
        ptx::fence_proxy_async_global();

        if constexpr (kCombineOwner) {
            if (thread_idx == 0) {
                CombineOwnerLayout::RankInput inputs[CombineOwnerLayout::kNumRanks];
                #pragma unroll
                for (uint32_t rank = 0; rank < CombineOwnerLayout::kNumRanks; ++rank) {
                    const uint32_t header = combine_owner_headers[rank];
                    inputs[rank] = {header & kCombineOwnerRowsMask, (header & kCombineOwnerHasRoutes) != 0,
                                    (header & kCombineOwnerSupported) != 0};
                }
                // The existing dispatch/math barrier publishes this CTA-local
                // snapshot before scatter and combine. Peer headers can then
                // be reused by a subsequent launch after tag 2.
                shared_storage.combine_owner = CombineOwnerLayout::build<kCombineOwnerLeaveLocal, kCombineOwnerLowFloor>(inputs);
            }
        }

        // Wait token data arrival
        scheduler.fetch_expert_recv_count();

        bool use_mixed_pull = false;
        uint32_t hot_source_rank = 0;
        uint32_t hot_source_mask = 0;
        uint32_t relay_hot_sources = 0, relay_cold_ranks = 0;
        if constexpr (kMixedFanout) {
            const uint32_t source_tokens = lane_idx < kNumRanks ? fanout_sources[lane_idx] : 0u;
            if constexpr (kPeerRelay) {
                const uint32_t all_hot = __ballot_sync(0xffffffff, source_tokens >= kHotSourceMinTokens);
                relay_hot_sources = __popc(all_hot) <= 2 ? all_hot : 0;
                relay_cold_ranks = __ballot_sync(0xffffffff, lane_idx < kNumRanks and source_tokens <= kColdSourceMaxTokens);
            }
            if constexpr (kFirstRingFanout) {
                const uint32_t remote_tokens = lane_idx != sym_buffer.rank_idx ? source_tokens : 0u;
                const uint32_t most_tokens = __reduce_max_sync(0xffffffff, remote_tokens);
                if constexpr (kMultiSourceFanout)
                    hot_source_mask = __ballot_sync(0xffffffff, remote_tokens >= kHotSourceMinTokens);
                use_mixed_pull = most_tokens >= kHotSourceMinTokens;
                if (use_mixed_pull)
                    hot_source_rank = __ffs(__ballot_sync(0xffffffff, remote_tokens == most_tokens)) - 1u;
            } else {
                const uint32_t hot_sources = __ballot_sync(0xffffffff, source_tokens >= kHotSourceMinTokens);
                const uint32_t other_large_sources = __ballot_sync(0xffffffff,
                    source_tokens > kColdSourceMaxTokens and source_tokens < kHotSourceMinTokens);
                use_mixed_pull = __popc(hot_sources) == 1 and other_large_sources == 0 and
                    (hot_sources & (1u << sym_buffer.rank_idx)) == 0 and scheduler.num_total_m_blocks <= kNumRingBlocks;
                if (use_mixed_pull)
                    hot_source_rank = __ffs(hot_sources) - 1;
            }
            if (use_mixed_pull) {
                // A follower may classify its slot after math permits cleanup.
                // Snapshot the counts before releasing math. Single-source mode
                // uses the hot rank's scratch row for its cold total.
                for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                    const uint32_t rank = i / kNumExpertsPerRank;
                    const uint32_t expert = i % kNumExpertsPerRank;
                    const auto count = static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(rank, expert));
                    if (not kMultiSourceFanout and rank == hot_source_rank) {
                        const auto total = static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(expert));
                        shared_storage.expert_token_count[i] = total - count;
                    } else {
                        shared_storage.expert_token_count[i] = count;
                    }
                }
                ordered_ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            }
        }

        // The math side may start shared tasks before planning completes.
        if (early_shared)
            ordered_ptx::arrive_unaligned(kNumDispatchThreads + kNumMathThreads, kDispatchReadyBarrierIdx);
        else
            ordered_ptx::sync_unaligned(kNumDispatchThreads + kNumMathThreads, kDispatchWithMathBarrierIdx);

        // Pull token data and SF from remote ranks into local L1 buffer
        uint32_t pull_mbarrier_phase = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0);
        const auto pull_mbarrier = &shared_storage.dispatch_barriers[warp_idx];
#if defined(DG_SM90_MOE_PULL_BATCH) and !defined(DG_SM90_MOE_PREFILL_DIRECT_FANOUT)
        // Per-rank counts for current expert (re-loaded when expert changes)
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int current_expert_idx = -1;
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;

#if !defined(DG_SM90_MOE_PULL_BATCH)
        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
        for (uint32_t token_idx = sm_idx * kNumDispatchWarps + warp_idx; ; token_idx += kNumGlobalWarps) {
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
            if (current_expert_idx >= kNumExpertsPerRank)
                break;

            // Load per-rank counts when expert changes
            if (old_expert_idx != current_expert_idx) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    stored_rank_count[i] = j < kNumRanks ?
                        static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, current_expert_idx)) : 0;
                }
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
                // Reduce within each lane first, then warp-reduce once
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

            // Read source token-topk index (written by remote dispatch via NVLink)
            const uint32_t src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
                current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;

            // Hidden bytes are divided into chunks
            constexpr uint32_t kNumChunks = kHidden / kNumBytesPerPull;
            DG_STATIC_ASSERT(kNumChunks * kNumBytesPerPull == kHidden, "kNumBytesPerPull must divide hidden");

            // TMA load token from remote rank and store into local
            const uint32_t pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
            const uint32_t pool_block_idx = pool_token_idx / BLOCK_M;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t token_idx_in_block = token_idx_in_expert % BLOCK_M;

            // Wait for ring buffer slot to be available (previous consumer must have finished all N blocks)
            constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
            const auto l1_empty_count_target = (pool_block_idx / kNumRingBlocks) * kNumL1BlockNs;
            if (l1_empty_count_target > 0) {
                const auto empty_ptr = workspace.get_l1_empty_count_ptr(ring_block_idx);
                // NOTES: with tokens on M this wait is long, so it polls without the L1 invalidation of an acquire
                if constexpr (kTokensOnM) {
                    constexpr uint32_t kRingSlotPollSleepNs = 8000;
                    while (ptx::ld_volatile(empty_ptr) < l1_empty_count_target)
                        asm volatile("nanosleep.u32 %0;" :: "r"(kRingSlotPollSleepNs));
                }
                while (ptx::ld_acq(empty_ptr) < l1_empty_count_target);
                ptx::fence_proxy_async_global();
            }

            const auto src_base_ptr = sym_buffer.map(
                buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), current_rank_in_expert_idx);
            const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(pool_token_idx % kNumRingTokens).get_base_ptr();
            const auto issue_and_wait_pull_store = [&](const uint32_t& i) {
                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                asm volatile("" ::: "memory");
                ptx::tma_store_1d(
                    math::advance_ptr(dst_base_ptr, i * kNumBytesPerPull),
                    pull_buffer.get_base_ptr(), kNumBytesPerPull
                );
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
            };
            if (cute::elect_one_sync()) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumChunks; ++ i) {
                    ptx::tma_load_1d(
                        pull_buffer.get_base_ptr(),
                        math::advance_ptr(src_base_ptr, i * kNumBytesPerPull),
                        pull_mbarrier, kNumBytesPerPull
                    );
                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
                    i != (kNumChunks - 1) ? issue_and_wait_pull_store(i) : void();
                }
            }
            __syncwarp();

            // Load the weight first
            const auto weight = *sym_buffer.map(
                buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                current_rank_in_expert_idx);

            // Load and store SF
            constexpr uint32_t kNumSFUint32 = kHidden / 128;
            DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % 128 == 0, "Invalid SF");
            const auto remote_sf_ptr = sym_buffer.map(
                buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(),
                current_rank_in_expert_idx);
            const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
            const auto sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                transform_sf_token_idx(token_idx_in_block);
            #pragma unroll
            for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFUint32, 32u); ++ i) {
                const uint32_t j = i * 32 + lane_idx;
                if (j < kNumSFUint32)
                    local_sf_ptr[j * kNumSFRingTokens + sf_ring_token_idx] = remote_sf_ptr[j];
            }
            __syncwarp();

            // Store weights and metadata
            if (cute::elect_one_sync()) {
                *buffer.l1_topk_weights_buffer.get_data_buffer(pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = weight;

                // Write source metadata for combine write-back (logical pool token)
                *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                    {current_rank_in_expert_idx, src_token_idx, src_topk_idx};

                // Complete last chunk's store
                issue_and_wait_pull_store(kNumChunks - 1);
                const bool is_last_token = (token_idx == expert_end_idx - 1);
                ordered_ptx::red_add_rel(
                    workspace.get_l1_full_count_ptr(ring_block_idx),
                    is_last_token ? BLOCK_M - token_idx_in_block : 1u
                );
            }
            __syncwarp();
        }
#else
        struct PullRow {
            uint32_t src_rank, src_topk, pool_token, credit;
        };

        const auto resolve_row = [&](const uint32_t token_idx, PullRow& row) {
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
            if (current_expert_idx >= kNumExpertsPerRank)
                return false;

            // Load per-rank counts when expert changes
            if (old_expert_idx != current_expert_idx) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    stored_rank_count[i] = j < kNumRanks ?
                        static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, current_expert_idx)) : 0;
                }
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
                // Reduce within each lane first, then warp-reduce once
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

            // Read source token-topk index (written by remote dispatch via NVLink)
            const uint32_t src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
                current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);

            const uint32_t token_idx_in_block = token_idx_in_expert % BLOCK_M;
            row = {
                current_rank_in_expert_idx, src_token_topk_idx,
                expert_pool_block_offset * BLOCK_M + token_idx_in_expert,
                token_idx == expert_end_idx - 1 ? BLOCK_M - token_idx_in_block : 1u,
            };
            return true;
        };

        const auto wait_for_slot = [&](const uint32_t pool_block_idx) {
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            // Wait for ring buffer slot to be available (previous consumer must have finished all N blocks)
            constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
            const auto l1_empty_count_target = (pool_block_idx / kNumRingBlocks) * kNumL1BlockNs;
            if (l1_empty_count_target > 0) {
                const auto empty_ptr = workspace.get_l1_empty_count_ptr(ring_block_idx);
                // NOTES: with tokens on M this wait is long, so it polls without the L1 invalidation of an acquire
                if constexpr (kTokensOnM) {
                    constexpr uint32_t kRingSlotPollSleepNs = 8000;
                    while (ptx::ld_volatile(empty_ptr) < l1_empty_count_target)
                        asm volatile("nanosleep.u32 %0;" :: "r"(kRingSlotPollSleepNs));
                }
                while (ptx::ld_acq(empty_ptr) < l1_empty_count_target);
                ptx::fence_proxy_async_global();
            }
        };

        const auto pull_row_metadata = [&](const PullRow& row) {
            const uint32_t ring_block_idx = row.pool_token / BLOCK_M % kNumRingBlocks;
            const uint32_t token_idx_in_block = row.pool_token % BLOCK_M;
            // Load the weight first
            const auto weight = *sym_buffer.map(
                buffer.input_topk_weights_buffer.get_base_ptr<float>() + row.src_topk,
                row.src_rank);

            // Load and store SF
            constexpr uint32_t kNumSFUint32 = kHidden / 128;
            DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % 128 == 0, "Invalid SF");
            const auto remote_sf_ptr = sym_buffer.map(
                buffer.input_sf_buffer.get_data_buffer(row.src_topk / kNumTopk).get_base_ptr<uint32_t>(),
                row.src_rank);
            const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
            const auto sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                transform_sf_token_idx(token_idx_in_block);
            #pragma unroll
            for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFUint32, 32u); ++ i) {
                const uint32_t j = i * 32 + lane_idx;
                if (j < kNumSFUint32)
                    local_sf_ptr[j * kNumSFRingTokens + sf_ring_token_idx] = remote_sf_ptr[j];
            }
            __syncwarp();

            // Store weights and metadata
            if (cute::elect_one_sync()) {
                *buffer.l1_topk_weights_buffer.get_data_buffer(row.pool_token % kNumRingTokens).template get_base_ptr<float>() = weight;

                // Write source metadata for combine write-back (logical pool token)
                *workspace.get_token_src_metadata_ptr(row.pool_token) =
                    {row.src_rank, row.src_topk / kNumTopk, row.src_topk % kNumTopk};
            }
        };

        // Keep the stock staging layout and math pipeline depth for all variants.
        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
        constexpr uint32_t kNumChunks = kHidden / kNumBytesPerPull;
        DG_STATIC_ASSERT(kNumChunks * kNumBytesPerPull == kHidden, "kNumBytesPerPull must divide hidden");
#if defined(DG_SM90_MOE_PULL_BATCH)
        constexpr uint32_t kPullBatch = DG_SM90_MOE_PULL_BATCH;
#else
        constexpr uint32_t kPullBatch = 0;
#endif
        DG_STATIC_ASSERT(kPullBatch == 0 or kPullBatch == 1 or kPullBatch == 2 or kPullBatch == 4, "Invalid pull batch");
        if constexpr (kPullBatch == 0) {
            for (uint32_t token_idx = sm_idx * kNumDispatchWarps + warp_idx; ; token_idx += kNumGlobalWarps) {
                PullRow row;
                if (not resolve_row(token_idx, row))
                    break;
                const uint32_t pool_block_idx = row.pool_token / BLOCK_M;
                const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
                wait_for_slot(pool_block_idx);
                const auto src_base_ptr = sym_buffer.map(
                    buffer.input_token_buffer.get_data_buffer(row.src_topk / kNumTopk).get_base_ptr(), row.src_rank);
                const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(row.pool_token % kNumRingTokens).get_base_ptr();
                const auto issue_and_wait_pull_store = [&](const uint32_t& i) {
                    ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                    asm volatile("" ::: "memory");
                    ptx::tma_store_1d(
                        math::advance_ptr(dst_base_ptr, i * kNumBytesPerPull),
                        pull_buffer.get_base_ptr(), kNumBytesPerPull
                    );
                    cute::tma_store_arrive();
                    ptx::tma_store_wait<0>();
                };
                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumChunks; ++ i) {
                        ptx::tma_load_1d(
                            pull_buffer.get_base_ptr(),
                            math::advance_ptr(src_base_ptr, i * kNumBytesPerPull),
                            pull_mbarrier, kNumBytesPerPull
                        );
                        ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
                        i != (kNumChunks - 1) ? issue_and_wait_pull_store(i) : void();
                    }
                }
                __syncwarp();

                pull_row_metadata(row);
                if (cute::elect_one_sync()) {
                    issue_and_wait_pull_store(kNumChunks - 1);
                    ordered_ptx::red_add_rel(workspace.get_l1_full_count_ptr(ring_block_idx), row.credit);
                }
                __syncwarp();
            }
        } else {
            DG_STATIC_ASSERT(kRoutedFP8 and kHidden == 4096 and kNumBytesPerPull == 4096,
                             "The dispatch pull experiment needs the GLM FP8 staging layout");
#if defined(DG_SM90_MOE_M64_PULL_VARIANT)
            DG_STATIC_ASSERT(kPullBatch == 1 and BLOCK_M == 64 and kNumDispatchWarps == 4,
                             "M64 pull variants require four dispatch warps and single-row staging");
            constexpr uint32_t kPullVariant = DG_SM90_MOE_M64_PULL_VARIANT;
            DG_STATIC_ASSERT(kPullVariant >= 1 and kPullVariant <= 4, "invalid M64 pull variant");
            constexpr uint32_t kChunkBytes = kPullVariant == 4 ? 1024 : (kPullVariant == 2 or kPullVariant == 3 ? 4096 : 2048);
            constexpr uint32_t kActiveWarps = kPullVariant == 2 ? 2 : 4;
#else
            constexpr uint32_t kChunkBytes = 2048;
            constexpr uint32_t kActiveWarps = kNumDispatchWarps / 2;
#endif
            // Warps 0 and 1 each use their own 4 KiB and the 4 KiB of one idle warp.
            // All four warps still participate in the original dispatch and CTA barriers.
            if (warp_idx < kActiveWarps) {
                const auto tile_buffer = [&](const uint32_t slot) {
                    const uint32_t buffer_warp = warp_idx + (slot / 2) * kActiveWarps;
                    return math::advance_ptr(
                        smem_send_buffers.get_rank_buffer(buffer_warp).get_data_buffer(0).get_base_ptr(),
                        (slot % 2) * kChunkBytes);
                };

                const auto issue_pulls = [&](const PullRow* rows, const uint32_t count, const uint32_t offset) {
                    if (cute::elect_one_sync()) {
                        #pragma unroll
                        for (uint32_t slot = 0; slot < kPullBatch; ++ slot) {
                            if (slot < count) {
                                const auto src = sym_buffer.map(buffer.input_token_buffer
                                    .get_data_buffer(rows[slot].src_topk / kNumTopk).get_base_ptr(), rows[slot].src_rank);
                                ptx::tma_load_1d(tile_buffer(slot), math::advance_ptr(src, offset),
                                                 pull_mbarrier, kChunkBytes);
                            }
                        }
                        ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, count * kChunkBytes);
                    }
                    __syncwarp();
                };

                const auto complete_pulls = [&](const PullRow* rows, const uint32_t count, const uint32_t offset) {
                    if (cute::elect_one_sync()) {
                        ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                        asm volatile("" ::: "memory");
                        #pragma unroll
                        for (uint32_t slot = 0; slot < kPullBatch; ++ slot) {
                            if (slot < count) {
                                const auto dst = buffer.l1_token_buffer
                                    .get_data_buffer(rows[slot].pool_token % kNumRingTokens).get_base_ptr();
                                ptx::tma_store_1d(math::advance_ptr(dst, offset), tile_buffer(slot), kChunkBytes);
                            }
                        }
                        cute::tma_store_arrive();
                        ptx::tma_store_wait<0>();
                    }
                    __syncwarp();
                };

                const auto publish = [&](const PullRow* rows, const uint32_t count) {
                    if (cute::elect_one_sync()) {
                        uint32_t block = rows[0].pool_token / BLOCK_M;
                        uint32_t credit = rows[0].credit;
                        #pragma unroll
                        for (uint32_t slot = 1; slot < kPullBatch; ++ slot) {
                            if (slot < count) {
                                const uint32_t next_block = rows[slot].pool_token / BLOCK_M;
                                if (next_block != block) {
                                    ordered_ptx::red_add_rel(workspace.get_l1_full_count_ptr(block % kNumRingBlocks), credit);
                                    block = next_block;
                                    credit = 0;
                                }
                                credit += rows[slot].credit;
                            }
                        }
                        ordered_ptx::red_add_rel(workspace.get_l1_full_count_ptr(block % kNumRingBlocks), credit);
                    }
                    __syncwarp();
                };

                const auto transfer = [&](const PullRow* rows, const uint32_t count) {
#if defined(DG_SM90_MOE_M64_PULL_VARIANT)
                    #pragma unroll
                    for (uint32_t chunk = 0; chunk < kHidden / kChunkBytes; ++chunk) {
                        issue_pulls(rows, count, chunk * kChunkBytes);
                        if (chunk == kHidden / kChunkBytes - 1)
                            pull_row_metadata(rows[0]);
                        complete_pulls(rows, count, chunk * kChunkBytes);
                    }
#else
                    issue_pulls(rows, count, 0);
                    complete_pulls(rows, count, 0);
                    issue_pulls(rows, count, kChunkBytes);
                    #pragma unroll
                    for (uint32_t slot = 0; slot < kPullBatch; ++ slot) {
                        if (slot < count)
                            pull_row_metadata(rows[slot]);
                    }
                    complete_pulls(rows, count, kChunkBytes);
#endif
                    publish(rows, count);
                };

                constexpr uint32_t kBatchStride = kNumSMs * kActiveWarps * kPullBatch;
                const uint32_t first = (sm_idx * kActiveWarps + warp_idx) * kPullBatch;
                for (uint32_t token_idx = first; ; token_idx += kBatchStride) {
                    PullRow rows[kPullBatch]{};
                    uint32_t count = 0;
                    uint32_t last_pool_token = 0;
                    #pragma unroll
                    for (uint32_t slot = 0; slot < kPullBatch; ++ slot) {
                        if (count == slot and resolve_row(token_idx + slot, rows[slot])) {
                            ++ count;
                            last_pool_token = rows[slot].pool_token;
                        }
                    }
                    if (count == 0)
                        break;

                    // A wrapped row must never wait while holding an earlier publication.
                    // Release the whole group only when every row is in the first generation.
                    if (last_pool_token < kNumRingTokens) {
                        transfer(rows, count);
                    } else {
                        #pragma unroll
                        for (uint32_t slot = 0; slot < kPullBatch; ++ slot) {
                            if (slot < count) {
                                wait_for_slot(rows[slot].pool_token / BLOCK_M);
                                transfer(rows + slot, 1);
                            }
                        }
                    }
                    if (count < kPullBatch)
                        break;
                }
            }
        }
#endif

#else
        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;

        const auto pull_fanout_group = [&](const uint32_t src_rank, const uint32_t token_topk,
                                            const uint32_t expert, const uint32_t queue_slot,
                                            const uint32_t* source_rows, const float* source_weights) {
            const auto scales = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
            const auto src_token = token_topk / kNumTopk;
            const auto packed_word = lane_idx < kNumTopk ? source_rows[src_token * kNumTopk + lane_idx] : 0;
            const auto word = kPeerRelay ? packed_word & kRelayRouteMask : packed_word;
            const auto slots = __ballot_sync(0xffffffff, word != 0);
            const auto owner = __reduce_min_sync(0xffffffff, word == 0 ? 0xffffffffu : word);
            if (owner != (expert << 16u) + queue_slot + 1u)
                return;

            const uint8_t* relay_record = nullptr;
            int relay_bank_to_publish = -1;
            if constexpr (kPeerRelay) {
                const auto destinations = __shfl_sync(0xffffffff, packed_word >> kRelayPeerShift, __ffs(slots) - 1);
                const auto candidates = destinations & relay_cold_ranks;
                if ((relay_hot_sources & (1u << src_rank)) != 0 and candidates != 0 and __popc(destinations) > 1) {
                    const uint32_t sequence = src_token ^ (src_rank * 0x045d9f3bu);
                    const uint32_t ordinal = (sequence * 2654435769u) % __popc(candidates);
                    const uint32_t relay_rank = __fns(candidates, 0, ordinal + 1);
                    const uint32_t bank = __popc(relay_hot_sources & ((1u << src_rank) - 1));
                    if (relay_rank == sym_buffer.rank_idx) {
                        relay_bank_to_publish = static_cast<int>(bank);
                    } else {
                        bool hit = false;
                        if (lane_idx == 0)
                            hit = ptx::ld_acq_sys(sym_buffer.map(relay_ready(bank) + src_token, relay_rank)) != 0;
                        if (__shfl_sync(0xffffffff, static_cast<uint32_t>(hit), 0)) {
                            // The scale loads are generic, while the activation load is issued by TMA.
                            if (lane_idx == 0) {
                                asm volatile("fence.proxy.alias;" ::: "memory");
                                ptx::fence_proxy_async_global();
                            }
                            __syncwarp();
                            relay_record = sym_buffer.map(relay_base(bank) + src_token * kRelayRecordBytes, relay_rank);
                        }
                    }
                }
            }
            if (lane_idx == 0) {
                ptx::tma_load_1d(pull_buffer.get_base_ptr(),
                    kPeerRelay and relay_record != nullptr ? relay_record :
                    sym_buffer.map(buffer.input_token_buffer.get_data_buffer(src_token).get_base_ptr(), src_rank),
                    pull_mbarrier, kNumBytesPerPull);
                ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
            }
            const auto scale = kPeerRelay and relay_record != nullptr ?
                reinterpret_cast<const uint32_t*>(relay_record + kNumBytesPerPull)[lane_idx] :
                sym_buffer.map(buffer.input_sf_buffer.get_data_buffer(src_token).get_base_ptr<uint32_t>(), src_rank)[lane_idx];

            uint32_t own_row = 0, own_credit = 0;
            uint32_t store_slots = slots;
            for (uint32_t pending = slots; pending; pending &= pending - 1) {
                const uint32_t slot = __ffs(pending) - 1;
                const auto route = __shfl_sync(0xffffffff, word, slot) - 1u;
                const uint32_t local_expert = route >> 16u;
                uint32_t expert_row = route & kFanoutQueueMask;
                if constexpr (kMixedFanout) {
                    const uint32_t source_count = shared_storage.expert_token_count[src_rank * kNumExpertsPerRank + local_expert];
                    const uint32_t cold_total = kMultiSourceFanout ? scheduler.get_num_tokens(local_expert) - source_count : source_count;
                    if (expert_row >= cold_total) {
                        expert_row += cold_total;
                    } else {
                        // Cold ranks earlier in this round contribute one extra row.
                        const uint32_t cold_rows = lane_idx < kNumRanks and lane_idx != src_rank ?
                            shared_storage.expert_token_count[lane_idx * kNumExpertsPerRank + local_expert] : 0u;
                        const uint32_t before = cute::min(cold_rows, expert_row + static_cast<uint32_t>(lane_idx < src_rank));
                        expert_row += __reduce_add_sync(0xffffffff, before);
                    }
                }
                const uint32_t row = scheduler.get_pool_block_offset(local_expert) * BLOCK_M + expert_row;
                if constexpr (kFirstRingFanout) {
                    if (row >= kNumRingTokens) {
                        store_slots ^= 1u << slot;
                        continue;
                    }
                }
                const auto expert_tokens = scheduler.get_num_tokens(local_expert);
                if (lane_idx == slot) {
                    own_row = row;
                    own_credit = expert_row + 1 == expert_tokens ? BLOCK_M - row % BLOCK_M : 1u;
                    *buffer.l1_topk_weights_buffer.get_data_buffer(row).get_base_ptr<float>() = source_weights[src_token * kNumTopk + slot];
                    *workspace.get_token_src_metadata_ptr(row) = {src_rank, src_token, slot};
                }
            }

            if (lane_idx == 0)
                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
            __syncwarp();
            if constexpr (kPeerRelay) {
                if (relay_bank_to_publish >= 0) {
                    auto* record = relay_base(relay_bank_to_publish) + src_token * kRelayRecordBytes;
                    reinterpret_cast<uint32_t*>(record + kNumBytesPerPull)[lane_idx] = scale;
                    if (lane_idx == 0)
                        ptx::tma_store_1d(record, pull_buffer.get_base_ptr(), kNumBytesPerPull);
                }
            }
            for (uint32_t pending = store_slots; pending; pending &= pending - 1) {
                const uint32_t row = __shfl_sync(0xffffffff, own_row, __ffs(pending) - 1);
                const auto sf_row = row / BLOCK_M * SF_BLOCK_M + transform_sf_token_idx(row % BLOCK_M);
                scales[lane_idx * kNumSFRingTokens + sf_row] = scale;
                if (lane_idx == 0)
                    ptx::tma_store_1d(buffer.l1_token_buffer.get_data_buffer(row).get_base_ptr(), pull_buffer.get_base_ptr(), kNumBytesPerPull);
            }
            if (lane_idx == 0) {
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
            }
            __syncwarp();

            if constexpr (kPeerRelay) {
                if (relay_bank_to_publish >= 0 and lane_idx == 0) {
                    // Full store completion plus alias ordering precede the system release.
                    asm volatile("fence.proxy.alias;" ::: "memory");
                    ptx::st_rel_sys(relay_ready(relay_bank_to_publish) + src_token, 1);
                }
            }

            // Only the TMA issuing lane publishes after completion. The warp
            // barrier also orders the other lanes' generic SF and metadata stores.
            for (uint32_t pending = store_slots; pending; pending &= pending - 1) {
                const uint32_t slot = __ffs(pending) - 1;
                const uint32_t row = __shfl_sync(0xffffffff, own_row, slot);
                const uint32_t credit = __shfl_sync(0xffffffff, own_credit, slot);
                if (lane_idx == 0)
                    ordered_ptx::red_add_rel(workspace.get_l1_full_count_ptr(row / BLOCK_M), credit);
            }
            __syncwarp();
        };

        bool use_direct_pull = false;
        if constexpr (kDirectFanout and not kMixedFanout) {
            const auto sources = __ballot_sync(0xffffffff, lane_idx < kNumRanks and fanout_sources[lane_idx] != 0);
            use_direct_pull = __popc(sources) == 1 and (sources & (1u << sym_buffer.rank_idx)) == 0 and
                              scheduler.num_total_m_blocks <= kNumRingBlocks;
            if (use_direct_pull) {
                const uint32_t src_rank = __ffs(sources) - 1;
                const auto source_rows = fanout_rows + src_rank * kNumMaxTokensPerRank * kNumTopk;
                const auto source_weights = sym_buffer.map(buffer.input_topk_weights_buffer.get_base_ptr<float>(), src_rank);
                int expert = -1;
                uint32_t begin = 0, end = 0;

                // Retain the original expert-major dispatch frontier. The first route
                // to this receiver owns the group; all later routes are followers.
                for (uint32_t index = sm_idx * kNumDispatchWarps + warp_idx; ; index += kNumGlobalWarps) {
                    while (index >= end) {
                        if (++expert >= kNumExpertsPerRank)
                            break;
                        begin = end;
                        end += scheduler.get_num_tokens(expert);
                    }
                    if (expert >= kNumExpertsPerRank)
                        break;

                    const auto queue_slot = index - begin;
                    const auto token_topk = *workspace.get_src_token_topk_idx_ptr(expert, src_rank, queue_slot);
                    pull_fanout_group(src_rank, token_topk, expert, queue_slot, source_rows, source_weights);
                }
            }
        }

        // Per-rank counts for current expert (re-loaded when expert changes)
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int current_expert_idx = -1;
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;

        if (not use_direct_pull) {
            for (uint32_t token_idx = sm_idx * kNumDispatchWarps + warp_idx; ; token_idx += kNumGlobalWarps) {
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
                if (current_expert_idx >= kNumExpertsPerRank)
                    break;

                const uint32_t token_idx_in_expert = token_idx - expert_start_idx;
                uint32_t current_rank_in_expert_idx, token_idx_in_rank;
                const uint32_t hot_count_or_cold_total = use_mixed_pull ?
                    shared_storage.expert_token_count[hot_source_rank * kNumExpertsPerRank + current_expert_idx] : 0u;
                const uint32_t cold_total = kMultiSourceFanout ?
                    expert_end_idx - expert_start_idx - hot_count_or_cold_total : hot_count_or_cold_total;
                if (use_mixed_pull and token_idx_in_expert >= 2u * cold_total) {
                    // Once all cold queues are exhausted, the native order has only hot rows.
                    current_rank_in_expert_idx = hot_source_rank;
                    token_idx_in_rank = token_idx_in_expert - cold_total;
                } else {
                    // Load per-rank counts when expert changes
                    if (old_expert_idx != current_expert_idx) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                            const uint32_t j = i * 32 + lane_idx;
                            if (use_mixed_pull) {
                                stored_rank_count[i] = j >= kNumRanks ? 0u : (not kMultiSourceFanout and j == hot_source_rank ?
                                    expert_end_idx - expert_start_idx - cold_total :
                                    shared_storage.expert_token_count[j * kNumExpertsPerRank + current_expert_idx]);
                            } else {
                                stored_rank_count[i] = j < kNumRanks ?
                                    static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, current_expert_idx)) : 0;
                            }
                        }
                    }

                    // Round-robin rank selection via iterative min-peeling
                    uint32_t remaining[kNumRanksPerLane];
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                        remaining[i] = stored_rank_count[i];
                    uint32_t offset = 0;
                    uint32_t slot_idx = token_idx_in_expert;
                    while (true) {
                        // Compute active count and min across all ranks
                        // Reduce within each lane first, then warp-reduce once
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
                }

                // Read source token-topk index (written by remote dispatch via NVLink)
                const uint32_t src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
                    current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
                const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
                const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;
                if constexpr (kMixedFanout) {
                    // The earliest route in a first-generation group is also its
                    // original owner. Later generations use native ring reuse.
                    const bool fanout_source = kMultiSourceFanout ?
                        (hot_source_mask & (1u << current_rank_in_expert_idx)) != 0 :
                        current_rank_in_expert_idx == hot_source_rank;
                    if (use_mixed_pull and fanout_source and
                        (not kFirstRingFanout or expert_pool_block_offset * BLOCK_M + token_idx_in_expert < kNumRingTokens)) {
                        const auto source_rank = kMultiSourceFanout ? current_rank_in_expert_idx : hot_source_rank;
                        const auto source_rows = fanout_rows + source_rank * kNumMaxTokensPerRank * kNumTopk;
                        const auto source_weights = sym_buffer.map(buffer.input_topk_weights_buffer.get_base_ptr<float>(), source_rank);
                        pull_fanout_group(source_rank, src_token_topk_idx, current_expert_idx,
                                          token_idx_in_rank, source_rows, source_weights);
                        continue;
                    }
                }

                // Hidden bytes are divided into chunks
                constexpr uint32_t kNumChunks = kHidden / kNumBytesPerPull;
                DG_STATIC_ASSERT(kNumChunks * kNumBytesPerPull == kHidden, "kNumBytesPerPull must divide hidden");

                // TMA load token from remote rank and store into local
                const uint32_t pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
                const uint32_t pool_block_idx = pool_token_idx / BLOCK_M;
                const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
                const uint32_t token_idx_in_block = token_idx_in_expert % BLOCK_M;

                // Wait for ring buffer slot to be available (previous consumer must have finished all N blocks)
                constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
                const auto l1_empty_count_target = (pool_block_idx / kNumRingBlocks) * kNumL1BlockNs;
                if (l1_empty_count_target > 0) {
                    const auto empty_ptr = workspace.get_l1_empty_count_ptr(ring_block_idx);
                    // NOTES: with tokens on M this wait is long, so it polls without the L1 invalidation of an acquire
                    if constexpr (kTokensOnM) {
                        constexpr uint32_t kRingSlotPollSleepNs = 8000;
                        while (ptx::ld_volatile(empty_ptr) < l1_empty_count_target)
                            asm volatile("nanosleep.u32 %0;" :: "r"(kRingSlotPollSleepNs));
                    }
                    while (ptx::ld_acq(empty_ptr) < l1_empty_count_target);
                    ptx::fence_proxy_async_global();
                }

                const auto src_base_ptr = sym_buffer.map(
                    buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), current_rank_in_expert_idx);
                const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(pool_token_idx % kNumRingTokens).get_base_ptr();
                const auto issue_and_wait_pull_store = [&](const uint32_t& i) {
                    ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                    asm volatile("" ::: "memory");
                    ptx::tma_store_1d(
                        math::advance_ptr(dst_base_ptr, i * kNumBytesPerPull),
                        pull_buffer.get_base_ptr(), kNumBytesPerPull
                    );
                    cute::tma_store_arrive();
                    ptx::tma_store_wait<0>();
                };
                // Mixed hot and cold rows share this warp's TMA barrier phase.
                if (kMixedFanout ? lane_idx == 0 : cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumChunks; ++ i) {
                        ptx::tma_load_1d(
                            pull_buffer.get_base_ptr(),
                            math::advance_ptr(src_base_ptr, i * kNumBytesPerPull),
                            pull_mbarrier, kNumBytesPerPull
                        );
                        ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
                        i != (kNumChunks - 1) ? issue_and_wait_pull_store(i) : void();
                    }
                }
                __syncwarp();

                // Load the weight first
                const auto weight = *sym_buffer.map(
                    buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                    current_rank_in_expert_idx);

                // Load and store SF
                constexpr uint32_t kNumSFUint32 = kHidden / 128;
                DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % 128 == 0, "Invalid SF");
                const auto remote_sf_ptr = sym_buffer.map(
                    buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(),
                    current_rank_in_expert_idx);
                const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
                const auto sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                    transform_sf_token_idx(token_idx_in_block);
                #pragma unroll
                for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFUint32, 32u); ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    if (j < kNumSFUint32)
                        local_sf_ptr[j * kNumSFRingTokens + sf_ring_token_idx] = remote_sf_ptr[j];
                }
                __syncwarp();

                // Store weights and metadata
                if (kMixedFanout ? lane_idx == 0 : cute::elect_one_sync()) {
                    *buffer.l1_topk_weights_buffer.get_data_buffer(pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = weight;

                    // Write source metadata for combine write-back (logical pool token)
                    *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                        {current_rank_in_expert_idx, src_token_idx, src_topk_idx};

                    // Complete last chunk's store
                    issue_and_wait_pull_store(kNumChunks - 1);
                    const bool is_last_token = (token_idx == expert_end_idx - 1);
                    ordered_ptx::red_add_rel(
                        workspace.get_l1_full_count_ptr(ring_block_idx),
                        is_last_token ? BLOCK_M - token_idx_in_block : 1u
                    );
                }
                __syncwarp();
            }
        }

#endif

        // Clean workspace for the next usage, and also do cumulative stats
        ordered_ptx::sync_unaligned(kNumDispatchThreads + kNumMathThreads, kDispatchWithMathBarrierIdx);

        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if (sm_idx == 0) {
            // SM 0: clear expert send count and schedule task counters
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                *workspace.get_expert_send_count_ptr(i) = 0;
            if (warp_idx == 0 and cute::elect_one_sync()) {
                *workspace.get_l1_task_count_ptr() = *workspace.get_l2_task_count_ptr() = 0;
                *workspace.get_shared_l1_task_count_ptr() = *workspace.get_shared_l2_task_count_ptr() = 0;
            }
            __syncwarp();
            for (uint32_t i = thread_idx; i < workspace.num_shared_l2_pool_blocks; i += kNumDispatchThreads)
                *workspace.get_shared_l2_full_count_ptr(i) = 0;
            __syncwarp();
        } else {
            // Other SMs: clean blocks
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                // Read expert token count before clearing
                const auto num_recv_tokens = static_cast<uint32_t>(
                    *workspace.get_expert_recv_count_sum_ptr(i));
                const auto num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

                // Compute expert pool block offset
                expert_pool_block_offset = scheduler.get_pool_block_offset(i);

                // Wait read count ready
                ordered_ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                // Clean expert token count, and add cumulative results
                if (warp_idx == 0) {
                    *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                } else if (warp_idx == 1) {
                    if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
                        ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                    __syncwarp();
                }

                // Clean per-rank token count
                for (uint32_t j = thread_idx; j < kNumRanks; j += kNumDispatchThreads)
                    *workspace.get_expert_recv_count_ptr(j, i) = 0;
                __syncwarp();

                // Clean L1 and L2 full stuffs and ring buffer counts
                for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                    *workspace.get_l1_full_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l1_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_full_mask_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                }
                __syncwarp();
            }
        }

        // Wait for all ranks to finish cleaning
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                             kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag>(
            workspace, sym_buffer, sm_idx, thread_idx,
            [=]() { ordered_ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            /* Before the NVLink barrier, there is a grid sync */ true,
            /* At the end of kernel does not need to sync */ false
        );
    } else if (warp_idx == kNumDispatchWarps or (kPingPong and warp_idx == kNumDispatchWarps + 1)) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonMathRegisters>();

        // GEMM TMA load warp for tokens with SFA; with ping-pong, also for weights with SFB, and only for its math warpgroup's tasks
        if constexpr (kPingPong)
            bind_to_pipeline(warp_idx - kNumDispatchWarps);
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            auto tensor_map_a_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_acts :
                                          task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_acts :
                                          task_info.block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts :
                                        /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts;
            uint32_t activation_bytes = sizeof(SharedStorage::smem_a[0]);
#ifdef DG_SM90_MOE_SHORT_M128_ACTIVATIONS
            if (task_info.valid_m <= 64) {
                // Only the first math warpgroup reads A for a partial task.
                tensor_map_a_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_short_l1_acts :
                                   task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_short_l2_acts :
                                   task_info.block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_short_shared_l1_acts :
                                                                                              &tensor_map_short_shared_l2_acts;
                activation_bytes /= 2;
            }
#endif
            const auto tensor_map_sfa_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_acts_sf :
                                            task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_acts_sf :
                                            task_info.block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts_sf :
                                          /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts_sf;
            const auto num_k_blocks = task_info.shape_k / BLOCK_K;
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;

#if defined(DG_SM90_MOE_M64_EARLY_WEIGHT)
            // Reserve the entire transaction count before issuing any TMA.
            // The full barrier cannot flip until A/SFA and B/SFB have all arrived.
            DG_STATIC_ASSERT(kPingPong and kRoutedFP8, "early weight issue needs FP8 ping-pong");
            DG_STATIC_ASSERT(layout::kBulkWeightTileBytes == BLOCK_N * kNumSharedWeightBytesPerRow, "early weight transaction bytes must match SW128 tile");
            constexpr uint32_t kEarlyWeightBytes = BLOCK_N * kNumSharedWeightBytesPerRow +
                layout::kNumBlockSFWords * static_cast<uint32_t>(sizeof(uint32_t));
            L2KBlockDependency l2_k_block_dependency(workspace.get_l2_full_mask_ptr(ring_block_idx), pool_block_idx / kNumRingBlocks);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);
                if (cute::elect_one_sync()) {
                    shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                        activation_bytes + sizeof(SharedStorage::smem_sfa[0]) + kEarlyWeightBytes);
                    load_weights(task_info, k_block_idx);
                }
                __syncwarp();
                if (k_block_idx == 0 and task_info.block_phase == sched::BlockPhase::Linear1) {
                    const auto ptr = workspace.get_l1_full_count_ptr(block_idx);
                    const auto num_expected_tokens = BLOCK_M * (pool_block_idx / kNumRingBlocks + 1);
                    while (ptx::ld_acq(ptr) != num_expected_tokens);
                    ptx::fence_proxy_async_global();
                } else if (k_block_idx == 0 and task_info.block_phase == sched::BlockPhase::SharedLinear2) {
                    const auto ptr = workspace.get_shared_l2_full_count_ptr(block_idx);
                    const auto num_expected_blocks = (SHARED_L2_SHAPE_K / BLOCK_N) * 2;
                    while (ptx::ld_acq(ptr) != num_expected_blocks);
                    ptx::fence_proxy_async_global();
                }
                if (task_info.block_phase == sched::BlockPhase::Linear2) {
                    l2_k_block_dependency.wait(k_block_idx);
                    ptx::fence_proxy_async_global();
                }
                if (cute::elect_one_sync()) {
                    tma::copy<BLOCK_K, BLOCK_M, kSwizzleAMode, a_dtype_t>(
                        tensor_map_a_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_a[stage_idx],
                        k_block_idx * BLOCK_K, block_idx * BLOCK_M);
                    tma::copy<SF_BLOCK_M, 1, 0>(
                        tensor_map_sfa_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfa[stage_idx],
                        block_idx * SF_BLOCK_M, k_block_idx);
                }
                __syncwarp();
            }
#else
            // Wait the entire token arrival
            if (task_info.block_phase == sched::BlockPhase::Linear1) {
                const auto ptr = workspace.get_l1_full_count_ptr(block_idx);
                const auto num_expected_tokens = BLOCK_M * (pool_block_idx / kNumRingBlocks + 1);
                while (ptx::ld_acq(ptr) != num_expected_tokens);
                ptx::fence_proxy_async_global();
            } else if (task_info.block_phase == sched::BlockPhase::SharedLinear2) {
                const auto ptr = workspace.get_shared_l2_full_count_ptr(block_idx);
                const auto num_expected_blocks = (SHARED_L2_SHAPE_K / BLOCK_N) * 2;
                while (ptx::ld_acq(ptr) != num_expected_blocks);
                ptx::fence_proxy_async_global();
            }

            L2KBlockDependency l2_k_block_dependency(workspace.get_l2_full_mask_ptr(ring_block_idx), pool_block_idx / kNumRingBlocks);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                if (task_info.block_phase == sched::BlockPhase::Linear2) {
                    l2_k_block_dependency.wait(k_block_idx);
                    ptx::fence_proxy_async_global();
                }

                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // TMA copy tokens and SFA (with ping-pong also weights with SFB), then arrive at full barrier
                if (cute::elect_one_sync()) {
                    tma::copy<BLOCK_K, BLOCK_M, kSwizzleAMode, a_dtype_t>(
                        tensor_map_a_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_a[stage_idx],
                        k_block_idx * BLOCK_K, block_idx * BLOCK_M);
                    tma::copy<SF_BLOCK_M, 1, 0>(
                        tensor_map_sfa_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfa[stage_idx],
                        block_idx * SF_BLOCK_M, k_block_idx);
                    shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                        activation_bytes + sizeof(SharedStorage::smem_sfa[0]) + (kPingPong ? load_weights(task_info, k_block_idx) : 0));
                }
                __syncwarp();
            }
#endif
        }
#ifdef DG_SM90_MOE_M128_PACKET_B_PIPELINE
    } else if (warp_idx == kNumDispatchWarps + 1) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonMathRegisters>();
        uint32_t packet_step = 0;
        const auto issue_packet = [&](const task_info_t& task, uint32_t k_block,
                                      uint32_t raw_stage, uint32_t raw_phase, uint32_t packet_ticket) {
            if (lane_idx == 0) {
                const uint32_t slot = packet_ticket & 1;
                const uint32_t slot_phase = (packet_ticket >> 1) & 1;
                packet_empty(slot)->wait(slot_phase ^ 1);
                shared_storage.empty_barriers[raw_stage].wait(raw_phase ^ 1);
                const uint32_t current_stage = stage_idx;
                stage_idx = raw_stage;
                shared_storage.full_barriers[raw_stage].arrive_and_expect_tx(
                    load_weights(task, k_block, packet_tile(slot), packet_full(slot)));
                stage_idx = current_stage;
            }
            __syncwarp();
        };

        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            const uint32_t num_k_blocks = task_info.shape_k / BLOCK_K;
            issue_packet(task_info, 0, stage_idx, phase, packet_step);
            for (uint32_t k_block = 0; k_block < num_k_blocks; advance_pipeline(k_block)) {
                // The next raw stage's old occupant is earlier than this K block.
                // Its consumers can release it while this packet is being produced.
                if (k_block + 1 < num_k_blocks) {
                    const bool wrap = stage_idx + 1 == stage_end;
                    const uint32_t next_stage = wrap ? stage_begin : stage_idx + 1;
                    issue_packet(task_info, k_block + 1, next_stage, phase ^ wrap, packet_step + 1);
                }

                const uint32_t slot = packet_step & 1;
                const uint32_t slot_phase = (packet_step >> 1) & 1;
                packet_full(slot)->wait(slot_phase);
                layout::decode_sw128_weight_half(packet_tile(slot), shared_storage.smem_b[stage_idx], 0u, lane_idx);
                // Publish generic shared stores to WGMMA's async proxy and order
                // all packet reads before the slot's next TMA transaction.
                ordered_ptx::fence_view_async_shared();
                __syncwarp();
                if (lane_idx == 0) {
                    packet_empty(slot)->arrive();
                    shared_storage.full_barriers[stage_idx].arrive();
                }
                ++packet_step;
            }
        }
        if (lane_idx == 0) {
            const uint32_t slot = packet_step & 1;
            const uint32_t slot_phase = (packet_step >> 1) & 1;
            packet_empty(slot)->wait(slot_phase ^ 1);
            ptx::st_shared(&shared_storage.packet_end[slot], 1u);
            ptx::fence_acq_rel_cta();
            packet_full(slot)->arrive();
        }
    } else if (warp_idx == kNumDispatchWarps + 2) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonMathRegisters>();
        // This warp follows packet tickets. It never reads or releases a
        // scheduler task slot, even at a W1/W2 or routed/shared boundary.
        for (uint32_t packet_step = 0; ; advance_pipeline(packet_step)) {
            const uint32_t slot = packet_step & 1;
            const uint32_t slot_phase = (packet_step >> 1) & 1;
            packet_full(slot)->wait(slot_phase);
            if (ptx::ld_shared(&shared_storage.packet_end[slot]) != 0)
                break;
            layout::decode_sw128_weight_half(packet_tile(slot), shared_storage.smem_b[stage_idx], 1u, lane_idx);
            ordered_ptx::fence_view_async_shared();
            __syncwarp();
            if (lane_idx == 0) {
                packet_empty(slot)->arrive();
                shared_storage.full_barriers[stage_idx].arrive();
            }
        }
#else
    } else if (not kPingPong and warp_idx == kNumDispatchWarps + 1) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonMathRegisters>();

        // GEMM TMA load warp for weights with SF
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            for (uint32_t k_block_idx = 0; k_block_idx < task_info.shape_k / BLOCK_K; advance_pipeline(k_block_idx)) {
                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // TMA copy weights with SF
                if (cute::elect_one_sync())
                    shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(load_weights(task_info, k_block_idx));
                __syncwarp();
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 2) {
        // Only joins the register deallocation of its warpgroup
        cutlass::arch::warpgroup_reg_dealloc<kNumNonMathRegisters>();
#endif
    } else if (warp_idx == kNumDispatchWarps + 3) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonMathRegisters>();

        // Do mainloop by the leader CTA
        if (is_leader_cta)
            scheduler.mainloop(num_tokens, nullptr);
    } else {
        // Adjust registers
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        // Math warps
        const auto math_thread_idx = thread_idx - (kNumDispatchThreads + kNumNonMathThreads);
        const auto math_warp_idx = __shfl_sync(0xffffffff, math_thread_idx / 32, 0);
        const auto math_wg_idx = math_warp_idx / 4;
        const auto warp_idx_in_wg = math_warp_idx % 4;

        // The pipeline, first 64-row tile and epilogue threads of this warpgroup's tasks
        const uint32_t pipeline_idx = kPingPong ? math_wg_idx : 0;
        const uint32_t first_row_tile_idx = kPingPong ? 0 : math_wg_idx;
        const uint32_t first_epilogue_warp_idx = kPingPong ? math_wg_idx * 4 : 0;
        const uint32_t epilogue_thread_idx = kPingPong ? math_thread_idx % kNumEpilogueThreads : math_thread_idx;
        const auto sync_epilogue = [&]() {
            ordered_ptx::sync_aligned(kNumEpilogueThreads, kPingPong ? kMathWGBarrierStartIdx + math_wg_idx : kMathFullBarrierIdx);
        };
        if constexpr (kPingPong)
            bind_to_pipeline(pipeline_idx);

        // Each thread holds weight rows `row_idx` and `row_idx + 8` of every 64-row tile, and tokens `8 * i + 2 * quad_idx + {0, 1}`
        // With the 8-row gate/up interleave, the two rows are the gate and up of one L1 output channel
        const uint32_t quad_idx = lane_idx % 4;
        const uint32_t row_idx = first_row_tile_idx * WGMMA::M + warp_idx_in_wg * 16 + lane_idx / 4;

        // Stage 0 addresses of the weight codes and SF word of row `row_idx`, pinned so that they are not recomputed per K block
        // The 16-byte chunk `quad_idx` of a 64-byte FP4 row holds one word per WGMMA, XOR-swizzled with `(row / 2) % 4 = lane_idx / 8`
        const auto pin = [](uint32_t x) { asm volatile("mov.b32 %0, %0;" : "+r"(x)); return x; };
        const uint32_t weight_smem_addr = pin(static_cast<uint32_t>(__cvta_generic_to_shared(shared_storage.smem_b[0])) +
                                              row_idx * kNumWeightBytesPerRow + (quad_idx ^ (lane_idx / 8)) * kNumBankGroupBytes);
        const uint32_t sfb_smem_addr = pin(static_cast<uint32_t>(__cvta_generic_to_shared(shared_storage.smem_sfb[0] + transform_sf_token_idx(row_idx))));
        constexpr uint32_t kNumTileWeightBytes = WGMMA::M * kNumWeightBytesPerRow;
        constexpr uint32_t kNumTileSFBWords = WGMMA::M / 32;

        // With tokens on M, the first of the 2 tokens of this thread (the second is 8 rows further) and its stage 0 SF address
        const uint32_t token_idx = math_wg_idx * WGMMA::M + warp_idx_in_wg * 16 + lane_idx / 4;
        const uint32_t sfa_smem_addr = kMathTokensOnM ? pin(static_cast<uint32_t>(__cvta_generic_to_shared(
            shared_storage.smem_sfa[0] + transform_sf_token_idx(token_idx)))) : 0u;

        // Token and shared expert weight descriptors
        auto b_desc = mma::sm90::make_smem_desc(shared_storage.smem_a[0] + (kMathTokensOnM ? math_wg_idx * WGMMA::M * BLOCK_K : 0u),
                                                static_cast<int>(mma::sm90::to_gmma_layout_type<cute::UMMA::Major::K, kSwizzleAMode, a_dtype_t>()));
        auto shared_a_desc = mma::sm90::make_smem_desc(shared_storage.smem_b[0] + (kMathTokensOnM ? 0u : first_row_tile_idx * WGMMA::M * kNumSharedWeightBytesPerRow),
                                                       static_cast<int>(mma::sm90::to_gmma_layout_type<cute::UMMA::Major::K, kSwizzleSharedBMode, shared_b_dtype_t>()));
        const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);
        const uint32_t shared_a_desc_lo = __shfl_sync(0xffffffff, shared_a_desc.reg32_[0], 0);
        constexpr uint32_t kNumTileSharedADescUnits = WGMMA::M * kNumSharedWeightBytesPerRow / 16;

        if (not early_shared)
            ordered_ptx::sync_unaligned(kNumDispatchThreads + kNumMathThreads, kDispatchWithMathBarrierIdx);

        // Persistently schedule over blocks
        uint32_t num_linear1_tasks = 0;
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            const bool is_linear1 = task_info.block_phase == sched::BlockPhase::Linear1 or task_info.block_phase == sched::BlockPhase::SharedLinear1;
            const bool is_shared = task_info.is_shared();
            const uint32_t num_k_blocks = task_info.shape_k / BLOCK_K;

            // Mainloop: one WGMMA per 32-element group and tile, then promote per K block
            // Tokens are the WGMMA N dimension, so a task uses the smallest N covering `valid_m`, the other accumulators stay zero
            float final_accum[kNumRowTiles][WGMMA::kNumAccum] = {};
            uint32_t sfb[kNumRowTiles][2];
            uint32_t next_full_ready = 1;
            const auto mainloop = [&](const auto& n) {
                using NWGMMA = typename mma::sm90::FP8MMARSSelector<std::decay_t<decltype(n)>::value>::type;
                using SharedNWGMMA = typename mma::sm90::FP8MMASelector<std::decay_t<decltype(n)>::value>::type;

                // Test the next full barrier without blocking, so that its latency hides behind the WGMMA wait, then promote tile by tile
                float accum[kNumRowTiles][NWGMMA::kNumAccum];
                const auto wait_and_promote = [&](const auto& get_scale) {
                    const uint32_t next_stage_idx = stage_idx == stage_end - 1 ? stage_begin : stage_idx + 1;
                    next_full_ready = shared_storage.full_barriers[next_stage_idx].test_wait(phase ^ (next_stage_idx == stage_begin));

                    float2 token_scales[NWGMMA::kNumAccum / 4];
                    #pragma unroll
                    for (uint32_t t = 0; t < kNumRowTiles; ++ t) {
                        #pragma unroll
                        for (uint32_t i = 0; i < NWGMMA::kNumAccum; ++ i)
                            ptx::warpgroup_fence_operand(accum[t][i]);
                        if (t + 1 < kNumRowTiles) {
                            // Separate K-pair groups leave both groups of the second row in flight.
                            ptx::warpgroup_wait<kSeparateKPairGroups ? 2 : (kRoutedFP8 ? 1 : kNumWGMMAsPerTile)>();
                        } else {
                            ptx::warpgroup_wait<0>();
                        }

                        #pragma unroll
                        for (uint32_t i = 0; i < NWGMMA::kNumAccum / 4; ++ i) {
                            if (t == 0) {
                                const auto sfa_ptr = shared_storage.smem_sfa[stage_idx] + transform_sf_token_idx(i * 8 + quad_idx * 2);
                                token_scales[i] = {__uint_as_float(ptx::ld_shared(sfa_ptr)), __uint_as_float(ptx::ld_shared(sfa_ptr + 4))};
                            }
                            #pragma unroll
                            for (uint32_t j = 0; j < 4; ++ j) {
                                const auto token_scale = j % 2 == 0 ? token_scales[i].x : token_scales[i].y;
                                final_accum[t][i * 4 + j] = __fmaf_rn(accum[t][i * 4 + j], get_scale(t, j / 2, token_scale), final_accum[t][i * 4 + j]);
                            }
                        }
                    }
                };

                // The block SF word offsets of the task, pinned so that they are not recomputed per K block
                const uint32_t sfb_task_addr = kRoutedFP8 ? pin(static_cast<uint32_t>(__cvta_generic_to_shared(shared_storage.smem_sfb[0])) +
                    ((task_info.n_cluster_idx * 2 + cta_rank_in_cluster) & (is_linear1 ? 2u : 3u)) * static_cast<uint32_t>(sizeof(uint32_t))) : 0u;
                const uint32_t sfb_up_offset = kRoutedFP8 ? pin(is_linear1 ? static_cast<uint32_t>(sizeof(uint32_t)) : 0u) : 0u;

                if constexpr (kMathTokensOnM) {
                    // A warpgroup without valid tokens only keeps the pipeline going, its accumulators stay zero
                    if (math_wg_idx * WGMMA::M >= task_info.valid_m) {
                        for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                            shared_storage.full_barriers[stage_idx].wait(phase);
                            if (lane_idx == 0)
                                shared_storage.empty_barriers[stage_idx].arrive();
                        }
                        return;
                    }

                    for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                        // Wait TMA arrivals unless the previous K block has seen them
                        if (not next_full_ready)
                            shared_storage.full_barriers[stage_idx].wait(phase);

                        // One block scale for the gate rows and one for the up rows (the same word for L2)
                        const uint32_t sfb_stage_addr = sfb_task_addr + stage_idx * static_cast<uint32_t>(sizeof(SharedStorage::smem_sfb[0]));
                        const float weight_scales[2] = {__uint_as_float(ptx::ld_shared_u32(sfb_stage_addr)), __uint_as_float(ptx::ld_shared_u32(sfb_stage_addr + sfb_up_offset))};

                        // Issue WGMMAs: each warpgroup takes its 64 tokens as A and the whole weight tile as B
                        const uint32_t b_desc_base_lo = b_desc_lo + stage_idx * (sizeof(SharedStorage::smem_a[0]) / 16);
                        const uint32_t a_desc_base_lo = shared_a_desc_lo + stage_idx * (sizeof(SharedStorage::smem_b[0]) / 16);
                        #pragma unroll
                        for (uint32_t i = 0; i < NWGMMA::kNumAccum; ++ i)
                            ptx::warpgroup_fence_operand(accum[0][i]);
                        ptx::warpgroup_arrive();
                        #pragma unroll
                        for (uint32_t k = 0; k < kNumWGMMAsPerTile; ++ k) {
                            b_desc.reg32_[0] = b_desc_base_lo + k * WGMMA::K / 16;
                            shared_a_desc.reg32_[0] = a_desc_base_lo + k * WGMMA::K / 16;
                            SharedNWGMMA::wgmma(b_desc, shared_a_desc, accum[0], k > 0);
                        }
                        ptx::warpgroup_commit_batch();

                        // NOTES: tokens `i` and `i + 8` are 32 SF words apart, see `transform_sf_token_idx`
                        const uint32_t sfa_stage_addr = sfa_smem_addr + stage_idx * static_cast<uint32_t>(sizeof(SharedStorage::smem_sfa[0]));
                        const float token_scales[2] = {__uint_as_float(ptx::ld_shared_u32(sfa_stage_addr)),
                                                       __uint_as_float(ptx::ld_shared_u32(sfa_stage_addr + 32 * static_cast<uint32_t>(sizeof(uint32_t))))};
                        const float scales[2][2] = {{weight_scales[0] * token_scales[0], weight_scales[1] * token_scales[0]},
                                                    {weight_scales[0] * token_scales[1], weight_scales[1] * token_scales[1]}};
                        const uint32_t next_stage_idx = (stage_idx + 1) % kNumStages;
                        next_full_ready = shared_storage.full_barriers[next_stage_idx].test_wait(phase ^ (next_stage_idx == 0));
                        #pragma unroll
                        for (uint32_t i = 0; i < NWGMMA::kNumAccum; ++ i)
                            ptx::warpgroup_fence_operand(accum[0][i]);
                        ptx::warpgroup_wait<0>();

                        // Accumulator `i * 4 + j` is channel `8 * i + 2 * quad_idx + j % 2` of token `j / 2`, and the 8-row gate/up interleave
                        // makes odd `i` the up channels
                        #pragma unroll
                        for (uint32_t i = 0; i < NWGMMA::kNumAccum / 4; ++ i) {
                            #pragma unroll
                            for (uint32_t j = 0; j < 4; ++ j)
                                final_accum[0][i * 4 + j] = __fmaf_rn(accum[0][i * 4 + j], scales[j / 2][i % 2], final_accum[0][i * 4 + j]);
                        }

                        // Release the stage after all shared memory reads, see below
                        ordered_ptx::fence_view_async_shared();
                        __syncwarp();
                        if (lane_idx == 0)
                            shared_storage.empty_barriers[stage_idx].arrive();
                    }
                    return;
                }

                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    // Wait TMA arrivals unless the previous K block has seen them
                    if (not next_full_ready)
                        shared_storage.full_barriers[stage_idx].wait(phase);

                    // Weight SF words of both rows of every tile, or with `kRoutedFP8` the gate and up block scales of all tiles (the same word for L2)
                    const uint32_t sfb_stage_addr = (kRoutedFP8 ? sfb_task_addr : sfb_smem_addr) + stage_idx * static_cast<uint32_t>(sizeof(SharedStorage::smem_sfb[0]));
                    #pragma unroll
                    for (uint32_t t = 0; t < kNumRowTiles; ++ t) {
                        #pragma unroll
                        for (uint32_t i = 0; i < 2; ++ i)
                            sfb[t][i] = kRoutedFP8 and t > 0 ? sfb[0][i] : ptx::ld_shared_u32(sfb_stage_addr +
                                (kRoutedFP8 ? i * sfb_up_offset : static_cast<uint32_t>((t * kNumTileSFBWords + i * 32) * sizeof(uint32_t))));
                    }

#ifdef DG_SM90_MOE_M16_RS_UNIFORM_DESCRIPTOR
#if !defined(DG_SM90_MOE_M16_BYTE_PLANE) || !defined(DG_SM90_MOE_416_COMMOPT) || DG_SM90_MOE_416_COMMOPT != 2
#error "Packed uniform descriptors require byte-plane and COMMOPT 2"
#endif
                    static_assert(BLOCK_M == 16 and kNumRanks == 8 and kNumExperts == 352 and
                                  kCommonSW128Registers and kRoutedFP8 and not kPingPong and kNumStages == 4);
                    // Every math lane advances the same stage for the same task.
                    // Expose warp uniformity so ptxas can keep the four
                    // descriptors in uniform registers across both row tiles.
                    const uint32_t descriptor_stage = __shfl_sync(0xffffffffu, stage_idx, 0);
                    const auto b_desc_base_lo = b_desc_lo + descriptor_stage * (sizeof(SharedStorage::smem_a[0]) / 16);
#else
                    const auto b_desc_base_lo = b_desc_lo + stage_idx * (sizeof(SharedStorage::smem_a[0]) / 16);
#endif
                    if (kRoutedFP8 or is_shared) {
                        // FP8 weights with one scale per SF word: FP32, or 4 equal UE8M0 exponent bytes (see `requantize_fp8_weights_for_sm90_mega_moe`)
                        float weight_scales[kNumRowTiles][2];
                        #pragma unroll
                        for (uint32_t t = 0; t < kNumRowTiles; ++ t) {
                            weight_scales[t][0] = __uint_as_float(kRoutedFP8 ? sfb[t][0] : (sfb[t][0] & 0xffu) << 23);
                            weight_scales[t][1] = __uint_as_float(kRoutedFP8 ? sfb[t][1] : (sfb[t][1] & 0xffu) << 23);
                        }

                        const auto promote_fp8 = [&](const uint32_t& t, const uint32_t& i, const float& token_scale) {
                            return weight_scales[t][i] * token_scale;
                        };
                        if constexpr (kRegisterWeights or kPacketM128 or kPacketM64 or kPacketM32) {
#ifdef DG_SM90_MOE_BULK_REGISTER_WEIGHTS
                            const bool raw_record = not kSparseBulkWeights or
                                shared_storage.smem_sfb[stage_idx][kBulkRawRecordWord] != 0;
#else
                            // The prepacked global tile reverses the TMA swizzle, so
                            // each K-pair and lane use the same linear warp packet.
#endif
                            const auto* weights = reinterpret_cast<const uint8_t*>(shared_storage.smem_b[stage_idx]);
                            uint32_t a[kNumRowTiles][2][2][4];
#if defined(DG_SM90_MOE_M64_BYTE_PLANE) && DG_SM90_MOE_M64_BYTE_PLANE == 2
                            // Alternate independent output tiles. Within each output tile the four K32
                            // operations still accumulate in order. Row 0's second commit is third,
                            // so its original wait_group<1> covers both of its groups.
                            #pragma unroll
                            for (uint32_t pair = 0; pair < 2; ++pair) {
                                #pragma unroll
                                for (uint32_t t = 0; t < kNumRowTiles; ++t) {
                                    layout::unpack_sw128_register_pair(weights, t, pair, warp_idx_in_wg, lane_idx, a[t][pair]);
                                    if (pair == 0) {
                                        #pragma unroll
                                        for (uint32_t i = 0; i < NWGMMA::kNumAccum; ++i)
                                            ptx::warpgroup_fence_operand(accum[t][i]);
                                    }
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t fragment = 0; fragment < 2; ++fragment) {
                                        const uint32_t k = pair * 2 + fragment;
                                        b_desc.reg32_[0] = b_desc_base_lo + k * WGMMA::K / 16;
                                        NWGMMA::wgmma(a[t][pair][fragment], b_desc, accum[t], k > 0);
                                    }
                                    ptx::warpgroup_commit_batch();
                                }
                            }
#elif defined(DG_SM90_MOE_M16_BYTE_PLANE_K_OVERLAP)
                            #pragma unroll
                            for (uint32_t t = 0; t < kNumRowTiles; ++t) {
                                #pragma unroll
                                for (uint32_t pair = 0; pair < 2; ++ pair) {
                                    layout::unpack_sw128_register_pair(weights, t, pair, warp_idx_in_wg, lane_idx, a[t][pair]);
                                    if (pair == 0) {
                                        #pragma unroll
                                        for (uint32_t i = 0; i < NWGMMA::kNumAccum; ++ i)
                                            ptx::warpgroup_fence_operand(accum[t][i]);
                                    }
                                    // The next pair writes distinct A registers and is fenced before its MMA.
                                    // This keeps the prior pair's A fragment live through the original wait.
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t fragment = 0; fragment < 2; ++ fragment) {
                                        const uint32_t k = pair * 2 + fragment;
                                        b_desc.reg32_[0] = b_desc_base_lo + k * WGMMA::K / 16;
                                        NWGMMA::wgmma(a[t][pair][fragment], b_desc, accum[t], k > 0);
                                    }
                                    if (kSeparateKPairGroups or pair == 1)
                                        ptx::warpgroup_commit_batch();
                                }
                            }
#else
                            #pragma unroll
                            for (uint32_t t = 0; t < kNumRowTiles; ++ t) {
                                #pragma unroll
                                for (uint32_t pair = 0; pair < 2; ++ pair) {
#ifdef DG_SM90_MOE_BULK_REGISTER_WEIGHTS
                                    const uint32_t packet = (t * 2 + pair) * 4 + warp_idx_in_wg;
                                    if constexpr (kCommonSW128Registers or kPacketM128 or kPacketM64 or kPacketM32) {
                                        // Ping-pong consumers process both 64-channel rows in one warpgroup.
                                        const uint32_t packet_row = kPacketM128 ? first_row_tile_idx : t;
                                        layout::unpack_sw128_register_pair(weights, packet_row, pair, warp_idx_in_wg, lane_idx, a[t][pair]);
                                    } else if (raw_record) {
                                        layout::unpack_raw_bulk_weight_pair(weights + packet * 1024, lane_idx, a[t][pair]);
                                    }
                                    else
                                        layout::unpack_sparse_bulk_weight_pair(
                                            weights, packet, lane_idx, shared_storage.smem_sfb[0] + kBulkSelectorsBase, a[t][pair]);
#else
                                    const auto* packet = weights + ((t * 2 + pair) * 4 + warp_idx_in_wg) * 1024;
                                    layout::unpack_register_weight_pair(packet, lane_idx, a[t][pair]);
#endif
                                }
                                #pragma unroll
                                for (uint32_t i = 0; i < NWGMMA::kNumAccum; ++ i)
                                    ptx::warpgroup_fence_operand(accum[t][i]);
                                ptx::warpgroup_arrive();
                                #pragma unroll
                                for (uint32_t k = 0; k < kNumWGMMAsPerTile; ++ k) {
                                    b_desc.reg32_[0] = b_desc_base_lo + k * WGMMA::K / 16;
                                    NWGMMA::wgmma(a[t][k / 2][k % 2], b_desc, accum[t], k > 0);
                                }
                                ptx::warpgroup_commit_batch();
                            }
#endif
                            wait_and_promote(promote_fp8);
                            #pragma unroll
                            for (uint32_t t = 0; t < kNumRowTiles; ++ t)
                                #pragma unroll
                                for (uint32_t word = 0; word < 16; ++ word)
                                    ptx::warpgroup_fence_operand(a[t][word / 8][word / 4 % 2][word % 4]);
                        } else {
                            // Issue WGMMAs
                            const auto a_desc_base_lo = shared_a_desc_lo + stage_idx * (sizeof(SharedStorage::smem_b[0]) / 16);
                            #pragma unroll
                            for (uint32_t t = 0; t < kNumRowTiles; ++ t) {
                                #pragma unroll
                                for (uint32_t k = 0; k < kNumWGMMAsPerTile; ++ k) {
                                    #pragma unroll
                                    for (uint32_t i = 0; i < NWGMMA::kNumAccum; ++ i)
                                        ptx::warpgroup_fence_operand(accum[t][i]);
                                    if (not kRoutedFP8 or k == 0)
                                        ptx::warpgroup_arrive();
                                    shared_a_desc.reg32_[0] = a_desc_base_lo + t * kNumTileSharedADescUnits + k * WGMMA::K / 16;
                                    b_desc.reg32_[0] = b_desc_base_lo + k * WGMMA::K / 16;
                                    SharedNWGMMA::wgmma(shared_a_desc, b_desc, accum[t], k > 0);
                                    if (not kRoutedFP8 or k + 1 == kNumWGMMAsPerTile)
                                        ptx::warpgroup_commit_batch();
                                }
                            }
                            wait_and_promote(promote_fp8);
                        }
                    } else {
                        // FP4 weights with per-32 table shifts in the SF words (see `transform_fp4_sf_for_sm90_mega_moe`)
                        const auto get_lut = [&](const uint32_t& t, const uint32_t& i, const uint32_t& k) {
                            return make_fp4_to_fp8_lut((sfb[t][i] << (12 - 4 * k)) >> 28);
                        };

                        // Issue WGMMAs
                        // The fragments of every tile stay in registers until the WGMMAs reading them complete
                        const uint32_t weight_stage_addr = weight_smem_addr + stage_idx * static_cast<uint32_t>(sizeof(SharedStorage::smem_b[0]));
                        uint32_t a[kNumRowTiles][kNumWGMMAsPerTile][4];
                        const auto issue = [&](const uint32_t& t, const uint32_t& k, const bool& do_fence) {
                            if (do_fence) {
                                #pragma unroll
                                for (uint32_t i = 0; i < NWGMMA::kNumAccum; ++ i)
                                    ptx::warpgroup_fence_operand(accum[t][i]);
                                ptx::warpgroup_arrive();
                            }
                            b_desc.reg32_[0] = b_desc_base_lo + k * WGMMA::K / 16;
                            NWGMMA::wgmma(a[t][k], b_desc, accum[t], k > 0);
                            ptx::warpgroup_commit_batch();
                        };
                        #pragma unroll
                        for (uint32_t t = 0; t < kNumRowTiles; ++ t) {
                            const uint32_t tile_weight_addr = weight_stage_addr + t * kNumTileWeightBytes;
                            const uint4 codes[2] = {ptx::ld_shared_u32x4(tile_weight_addr), ptx::ld_shared_u32x4(tile_weight_addr + 8 * kNumWeightBytesPerRow)};
                            #pragma unroll
                            for (uint32_t k = 0; k < kNumWGMMAsPerTile; ++ k) {
                                dequant_fp4x8_to_fp8x8(reinterpret_cast<const uint32_t*>(&codes[0])[k], get_lut(t, 0, k), a[t][k][0], a[t][k][2]);
                                dequant_fp4x8_to_fp8x8(reinterpret_cast<const uint32_t*>(&codes[1])[k], get_lut(t, 1, k), a[t][k][1], a[t][k][3]);
                                #pragma unroll
                                for (uint32_t i = 0; i < 4; ++ i)
                                    ptx::warpgroup_fence_operand(a[t][k][i]);
                                if constexpr (kNumRowTiles == 1)
                                    issue(t, k, true);
                            }

                            // With two tiles, dequantize a whole tile before its WGMMAs, so that the next tile's dequantization overlaps them
                            #pragma unroll
                            for (uint32_t k = 0; k < kNumWGMMAsPerTile and kNumRowTiles > 1; ++ k)
                                issue(t, k, k == 0);
                        }
                        wait_and_promote([](const uint32_t&, const uint32_t&, const float& token_scale) { return token_scale; });
                    }

                    // Release the stage after all shared memory reads
                    // NOTES: TMA (the async proxy) refills the stage, so the generic-proxy reads of its weight codes and SF words
                    // need a proxy fence before the release (PTX ISA 9.7.10.28.2). Without it, a refill may land before a load
                    // that is still in flight at the arrive reads its value
                    ordered_ptx::fence_view_async_shared();
                    __syncwarp();
                    if (lane_idx == 0)
                        shared_storage.empty_barriers[stage_idx].arrive();
                }
            };

            // TMA warps have read the task information once the first stage arrives
            shared_storage.full_barriers[stage_idx].wait(phase);
            scheduler.release_task_info();
            // At BLOCK_M 16, the quarter is also the half
            constexpr uint32_t kQuarterN = cute::max(BLOCK_M / 4, 8u);
            if constexpr (kMathTokensOnM) {
                // The tile shape does not depend on `valid_m`
                mainloop(cute::Int<BLOCK_M>{});
            } else if (task_info.valid_m <= kQuarterN) {
                mainloop(cute::Int<kQuarterN>{});
            } else if (kQuarterN < BLOCK_M / 2 and task_info.valid_m <= BLOCK_M / 2) {
                mainloop(cute::Int<BLOCK_M / 2>{});
            } else {
                mainloop(cute::Int<BLOCK_M>{});
            }

            // Apply the per-row weight scales of routed experts
            if (not kRoutedFP8 and not is_shared) {
                #pragma unroll
                for (uint32_t t = 0; t < kNumRowTiles; ++ t) {
                    const float weight_scales[2] = {__uint_as_float((sfb[t][0] & 0xffu) << 23), __uint_as_float((sfb[t][1] & 0xffu) << 23)};
                    #pragma unroll
                    for (uint32_t i = 0; i < WGMMA::kNumAccum; ++ i)
                        final_accum[t][i] *= weight_scales[(i / 2) % 2];
                }
            }

            // Compute offsets
            const uint32_t valid_m = ptx::exchange(task_info.valid_m, 0);
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t block_idx = is_shared ? pool_block_idx : ring_block_idx;
            const uint32_t ring_m_idx = ring_block_idx * BLOCK_M;  // Ring-buffer offset for reusable data buffers
            const uint32_t m_idx = block_idx * BLOCK_M;
            const uint32_t n_block_idx = task_info.n_cluster_idx * 2 + cta_rank_in_cluster;

            if (is_linear1) {
                // Wait L2 block empty
                if (not is_shared) {
                    const auto l2_empty_ptr = workspace.get_l2_empty_count_ptr(ring_block_idx);
                    const auto num_expected_blocks = (L2_SHAPE_N / BLOCK_N) * (pool_block_idx / kNumRingBlocks);
                    while (ptx::ld_acq(l2_empty_ptr) != num_expected_blocks);
                    ptx::fence_proxy_async_global();
                }

                // Apply SwiGLU and top-k weights (1 for shared experts): gate * sigmoid(alpha * gate) * (up + beta) * weight
                const auto apply_swiglu = [&](const float2& gate_accum, const float2& up_accum, const float2& weights) {
                    auto bf16_gate = __float22bfloat162_rn(gate_accum);
                    auto bf16_up = __float22bfloat162_rn(up_accum);

                    // Clamp
                    if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity()) {
                        if constexpr (not kClampAfterSilu)
                            bf16_gate = __hmin2(bf16_gate, {kActivationClamp, kActivationClamp});
                        bf16_up = __hmax2(bf16_up, {-kActivationClamp, -kActivationClamp});
                        bf16_up = __hmin2(bf16_up, {kActivationClamp, kActivationClamp});
                    }

                    // SwiGLU
                    const auto gate = __bfloat1622float2(bf16_gate);
                    auto sigmoid_input = gate;
                    if constexpr (kActivationAlpha != 1.0f)
                        sigmoid_input = {sigmoid_input.x * kActivationAlpha, sigmoid_input.y * kActivationAlpha};
                    const float2 neg_gate_exp = {
                        kFastMath ? __expf(-sigmoid_input.x) : expf(-sigmoid_input.x),
                        kFastMath ? __expf(-sigmoid_input.y) : expf(-sigmoid_input.y)};
                    const float2 denom = {1.0f + neg_gate_exp.x, 1.0f + neg_gate_exp.y};
                    float2 gated;
                    if constexpr (kFastMath) {
                        gated = {gate.x * math::fast_rcp(denom.x), gate.y * math::fast_rcp(denom.y)};
                    } else {
                        gated = {gate.x / denom.x, gate.y / denom.y};
                    }
                    if constexpr (kClampAfterSilu and kActivationClamp != cute::numeric_limits<float>::infinity())
                        gated = {fminf(gated.x, kActivationClamp), fminf(gated.y, kActivationClamp)};
                    auto up = __bfloat1622float2(bf16_up);
                    if constexpr (kActivationBeta != 0.0f)
                        up = {up.x + kActivationBeta, up.y + kActivationBeta};
                    return float2{gated.x * up.x * weights.x, gated.y * up.y * weights.y};
                };

                // FP32 scale `amax / 448` and its inverse, both correctly rounded by one FMA refinement step
                const auto get_sf = [](const float& amax) {
                    const float a = fmaxf(amax, 1e-4f), q = a * (1.0f / 448.0f);
                    return __fmaf_rn(__fmaf_rn(-q, 448.0f, a), 1.0f / 448.0f, q);
                };
                const auto get_sf_inv = [](const float& sf) {
                    const float r = math::fast_rcp(sf);
                    return __fmaf_rn(__fmaf_rn(-sf, r, 1.0f), r, r);
                };

                if constexpr (kMathTokensOnM) {
                    const auto amax_slot_idx = num_linear1_tasks % kNumAmaxSlots;
                    const auto amax_slot_phase = (num_linear1_tasks / kNumAmaxSlots) & 1;
                    auto& peer_amax_full_barrier = shared_storage.peer_amax_full_barriers[pipeline_idx][amax_slot_idx];
                    const auto peer_cta_idx = cta_rank_in_cluster ^ 1;
                    // NOTES: BLOCK_M 128 has no ping-pong, so there is one pipeline and `peer_amax[0]` is its slot
                    // Thread tokens: `token_idx` and `token_idx + 8`, channels `8 * i + 2 * quad_idx + {0, 1}` of the 64 channels of the CTA
                    constexpr uint32_t kNumThreadChannelPairs = WGMMA::kNumAccum / 8;
                    float2 activations[2][kNumThreadChannelPairs];
                    float amax[2];

                    #pragma unroll
                    for (uint32_t r = 0; r < 2; ++ r) {
                        float weight = 1.0f;
                        if (not is_shared)
                            weight = buffer.l1_topk_weights_buffer.get_base_ptr<float>()[ring_m_idx + token_idx + r * 8];
                        amax[r] = 0.0f;
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumThreadChannelPairs; ++ i) {
                            activations[r][i] = apply_swiglu({final_accum[0][i * 8 + r * 2 + 0], final_accum[0][i * 8 + r * 2 + 1]},
                                                             {final_accum[0][i * 8 + r * 2 + 4], final_accum[0][i * 8 + r * 2 + 5]},
                                                             {weight, weight});
                            amax[r] = fmaxf(amax[r], fmaxf(fabsf(activations[r][i].x), fabsf(activations[r][i].y)));
                        }

                        // All 64 channels of a token are in its quad
                        amax[r] = math::warp_reduce<4, false>(amax[r], math::ReduceMax<float>());
                    }

                    // Every warp sends the amax of its 16 tokens to the peer CTA, whose barrier takes all of them
                    // NOTES: only thread 0 sets the expected bytes, a transaction count may go negative until then
                    // `st.async` is a weak write, so order the earlier shared memory accesses at cluster scope before it,
                    // as the cooperative epilogue does
                    ptx::fence_acq_rel_cluster();
                    if (epilogue_thread_idx == 0)
                        peer_amax_full_barrier.arrive_and_expect_tx(BLOCK_M * sizeof(float), peer_cta_idx);
                    if (quad_idx < 2) {
                        ptx::st_async_cluster_u32(reinterpret_cast<float*>(shared_storage.peer_amax[0][amax_slot_idx]) + token_idx + quad_idx * 8,
                                                  __float_as_uint(quad_idx == 0 ? amax[0] : amax[1]), peer_cta_idx, peer_amax_full_barrier);
                    }
                    peer_amax_full_barrier.wait(amax_slot_phase);
                    ++ num_linear1_tasks;
                    // L2 tasks stage in per-warp slots of the L1 output tile buffer, so wait for all warps before writing it
                    sync_epilogue();

                    // Cast into FP8 E4M3 and store into shared memory, a thread writes 2 adjacent channels at once
                    float sf[2];
                    const auto peer_amax = reinterpret_cast<const float*>(shared_storage.peer_amax[0][amax_slot_idx]);
                    #pragma unroll
                    for (uint32_t r = 0; r < 2; ++ r) {
                        sf[r] = get_sf(fmaxf(amax[r], ptx::ld_shared(peer_amax + token_idx + r * 8)));
                        const float sf_inv = get_sf_inv(sf[r]);

                        // 64B swizzling: 16-byte chunk `c` of token row `t` is at `c ^ ((t / 2) % 4)`, with `(t / 2) % 4 = lane_idx / 8` here
                        const auto smem_row = reinterpret_cast<uint8_t*>(shared_storage.smem_d[0].l1) + (token_idx + r * 8) * L1_OUT_BLOCK_N + quad_idx * 2;
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumThreadChannelPairs; ++ i) {
                            const auto fp8x2 = __nv_fp8x2_e4m3(make_float2(activations[r][i].x * sf_inv, activations[r][i].y * sf_inv));
                            *reinterpret_cast<uint16_t*>(smem_row + ((i / 2) ^ (lane_idx / 8)) * kNumBankGroupBytes + (i % 2) * 8) = fp8x2.__x;
                        }
                    }

                    // Store FP32 SF (leader CTA only), then TMA store, notify L2 and increment L1 empty count
                    if (is_leader_cta and quad_idx < 2) {
                        const auto sf_ptr = is_shared ?
                            buffer.shared_l2_sf_buffer.get_base_ptr<uint32_t>() + task_info.n_cluster_idx * kNumSharedSFTokens :
                            buffer.l2_sf_buffer.get_base_ptr<uint32_t>() + task_info.n_cluster_idx * kNumSFRingTokens;
                        sf_ptr[block_idx * SF_BLOCK_M + transform_sf_token_idx(token_idx + quad_idx * 8)] = __float_as_uint(quad_idx == 0 ? sf[0] : sf[1]);
                    }
                    ordered_ptx::fence_view_async_shared();
                    sync_epilogue();
                    if (epilogue_thread_idx == 0) {
                        const auto tensor_map_l1_output_ptr = is_shared ? &tensor_map_shared_l1_output : &tensor_map_l1_output;
                        cute::SM90_TMA_STORE_2D::copy(tensor_map_l1_output_ptr, shared_storage.smem_d[0].l1, n_block_idx * L1_OUT_BLOCK_N, m_idx);
                        cute::tma_store_arrive();
                        ptx::tma_store_wait<0>();
                        if (is_shared) {
                            ordered_ptx::red_add_rel(workspace.get_shared_l2_full_count_ptr(pool_block_idx), 1u);
                        } else {
                            L2KBlockDependency::arrive(workspace.get_l2_full_mask_ptr(ring_block_idx), n_block_idx);
                            ordered_ptx::red_add_rel(workspace.get_l1_empty_count_ptr(ring_block_idx), 1u);
                        }
                    }
                    sync_epilogue();
                    continue;
                }

                float2 activations[kNumRowTiles][WGMMA::kNumAccum / 4];
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
                    float2 weights = {1.0f, 1.0f};
                    if (not is_shared)
                        weights = *reinterpret_cast<const float2*>(buffer.l1_topk_weights_buffer.get_base_ptr<float>() + ring_m_idx + i * 8 + quad_idx * 2);

                    #pragma unroll
                    for (uint32_t t = 0; t < kNumRowTiles; ++ t) {
                        activations[t][i] = apply_swiglu({final_accum[t][i * 4 + 0], final_accum[t][i * 4 + 1]},
                                                         {final_accum[t][i * 4 + 2], final_accum[t][i * 4 + 3]}, weights);
                    }
                }

                // Reduce the per-token amax over the channels of the warp, then over the 64 channels of the CTA
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
                    const auto reduce_amax = [&](const auto& get) {
                        float amax = fabsf(get(activations[0][i]));
                        #pragma unroll
                        for (uint32_t t = 1; t < kNumRowTiles; ++ t)
                            amax = fmaxf(amax, fabsf(get(activations[t][i])));
                        return math::warp_reduce<4, true>(amax, math::ReduceMax<float>());
                    };
                    const float2 amax = {reduce_amax([](const float2& a) { return a.x; }), reduce_amax([](const float2& a) { return a.y; })};
                    if (lane_idx < 4)
                        ptx::st_shared(reinterpret_cast<float2*>(shared_storage.amax_reduction[math_warp_idx]) + i * 4 + lane_idx, amax);
                }
                sync_epilogue();

                // Thread `t < BLOCK_M / 4` reduces tokens `4t` to `4t + 3`, and sends them to the same pipeline of the peer CTA
                const auto amax_slot_idx = num_linear1_tasks % kNumAmaxSlots;
                const auto amax_slot_phase = (num_linear1_tasks / kNumAmaxSlots) & 1;
                auto& peer_amax_full_barrier = shared_storage.peer_amax_full_barriers[pipeline_idx][amax_slot_idx];
                const auto peer_cta_idx = cta_rank_in_cluster ^ 1;
                if (epilogue_thread_idx < BLOCK_M / 4) {
                    float4 amax = ptx::ld_shared(&shared_storage.amax_reduction[first_epilogue_warp_idx][epilogue_thread_idx]);
                    #pragma unroll
                    for (uint32_t i = 1; i < kNumEpilogueThreads / 32; ++ i) {
                        const auto other = ptx::ld_shared(&shared_storage.amax_reduction[first_epilogue_warp_idx + i][epilogue_thread_idx]);
                        amax = {fmaxf(amax.x, other.x), fmaxf(amax.y, other.y), fmaxf(amax.z, other.z), fmaxf(amax.w, other.w)};
                    }
                    shared_storage.amax_reduction[first_epilogue_warp_idx][epilogue_thread_idx] = amax;
                    if (epilogue_thread_idx == 0)
                        peer_amax_full_barrier.arrive_and_expect_tx(BLOCK_M * sizeof(float), peer_cta_idx);
                    ptx::fence_acq_rel_cluster();
                    ptx::st_async_cluster(&shared_storage.peer_amax[pipeline_idx][amax_slot_idx][epilogue_thread_idx], amax, peer_cta_idx, peer_amax_full_barrier);
                }
                sync_epilogue();
                peer_amax_full_barrier.wait(amax_slot_phase);
                ++ num_linear1_tasks;

                // The 128-channel amax of token `i`
                const auto get_amax = [&](const uint32_t& i) {
                    const auto local_amax = reinterpret_cast<const float*>(shared_storage.amax_reduction[first_epilogue_warp_idx]);
                    const auto peer_amax = reinterpret_cast<const float*>(shared_storage.peer_amax[pipeline_idx][amax_slot_idx]);
                    return fmaxf(ptx::ld_shared(local_amax + i), ptx::ld_shared(peer_amax + i));
                };

                // Cast into FP8 E4M3 and store into shared memory
                const uint32_t channel_idx = first_row_tile_idx * (WGMMA::M / 2) + warp_idx_in_wg * 8 + lane_idx / 4;
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
                    const uint32_t token_idx = i * 8 + quad_idx * 2;
                    const float2 sf_inv = {get_sf_inv(get_sf(get_amax(token_idx))), get_sf_inv(get_sf(get_amax(token_idx + 1)))};
                    #pragma unroll
                    for (uint32_t t = 0; t < kNumRowTiles; ++ t) {
                        const auto fp8x2 = __nv_fp8x2_e4m3(make_float2(activations[t][i].x * sf_inv.x, activations[t][i].y * sf_inv.y));

                        // 64B swizzling: 16-byte chunk `c` of token row `t` is at `c ^ ((t / 2) % 4)`; each further 64-row tile adds 2 chunks
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d[pipeline_idx].l1) + token_idx * L1_OUT_BLOCK_N +
                            (((channel_idx / kNumBankGroupBytes + t * 2) ^ ((token_idx / 2) % 4)) * kNumBankGroupBytes) + channel_idx % kNumBankGroupBytes;
                        smem_ptr[0] = static_cast<uint8_t>(fp8x2.__x);
                        smem_ptr[L1_OUT_BLOCK_N] = static_cast<uint8_t>(fp8x2.__x >> 8);
                    }
                }

                // Store FP32 SF into `l2_sf_buffer` or `shared_l2_sf_buffer` (MN-major), only by the leader CTA
                if (is_leader_cta and epilogue_thread_idx < BLOCK_M) {
                    const auto sf_ptr = is_shared ?
                        buffer.shared_l2_sf_buffer.get_base_ptr<uint32_t>() + task_info.n_cluster_idx * kNumSharedSFTokens :
                        buffer.l2_sf_buffer.get_base_ptr<uint32_t>() + task_info.n_cluster_idx * kNumSFRingTokens;
                    sf_ptr[block_idx * SF_BLOCK_M + transform_sf_token_idx(epilogue_thread_idx)] = __float_as_uint(get_sf(get_amax(epilogue_thread_idx)));
                }

                // Issue TMA store
                ordered_ptx::fence_view_async_shared();
                sync_epilogue();
                if (epilogue_thread_idx == 0) {
                    const auto tensor_map_l1_output_ptr = is_shared ? &tensor_map_shared_l1_output : &tensor_map_l1_output;
                    cute::SM90_TMA_STORE_2D::copy(tensor_map_l1_output_ptr, shared_storage.smem_d[pipeline_idx].l1, n_block_idx * L1_OUT_BLOCK_N, m_idx);
                    cute::tma_store_arrive();
                    ptx::tma_store_wait<0>();
                }

                // Notify L2 and increment L1 empty count
                sync_epilogue();
                if (epilogue_thread_idx == 0) {
                    if (is_shared) {
                        ordered_ptx::red_add_rel(workspace.get_shared_l2_full_count_ptr(pool_block_idx), 1u);
                    } else {
                        L2KBlockDependency::arrive(workspace.get_l2_full_mask_ptr(ring_block_idx), n_block_idx);
                        ordered_ptx::red_add_rel(workspace.get_l1_empty_count_ptr(ring_block_idx), 1u);
                    }
                }
            } else {
                // Increment L2 empty count for this physical slot (one per N block)
                if (not is_shared and epilogue_thread_idx == 0)
                    ptx::red_add(workspace.get_l2_empty_count_ptr(ring_block_idx), 1u);

                // L2 BF16 epilogue: write GEMM output to remote combine buffer via NVLink
                // Each warpgroup transposes `STORE_BLOCK_M_L2` tokens per tile through shared memory, then 8 lanes write one token row
                const auto smem_d = reinterpret_cast<uint8_t*>(shared_storage.smem_d[pipeline_idx].l2[first_row_tile_idx]);
                constexpr uint32_t kNumL2StoreTileBytes = STORE_BLOCK_M_L2 * kNumL2StoreRowBytes;
                const uint32_t l2_store_barrier_idx = kNumMathWarpgroups == 1 ? kMathWGBarrierStartIdx : kMathWGBarrierStartIdx + math_wg_idx;
                const uint32_t pool_m_idx = pool_block_idx * BLOCK_M;
                if constexpr (kMathTokensOnM) {
                    // A warp owns 16 whole token rows, so it stages them alone through 8 x 64 tiles, without block barriers
                    constexpr uint32_t kNumWarpStoreBytes = 8 * kNumL2StoreRowBytes;
                    DG_STATIC_ASSERT(kNumMathWarps * kNumWarpStoreBytes <= sizeof(SharedStorage::smem_d[0].l2), "Invalid L2 store staging size");
                    const auto warp_smem_d = reinterpret_cast<uint8_t*>(shared_storage.smem_d[0].l2) + math_warp_idx * kNumWarpStoreBytes;
                    const uint32_t first_token_idx = token_idx - lane_idx / 4;

                    // Lane `i < 16` resolves the destination of token `i` once, null if not valid
                    float4* dst_ptr = nullptr;
                    if (lane_idx < 16 and first_token_idx + lane_idx < valid_m) {
                        auto [dst_rank_idx, dst_token_idx, dst_topk_idx] = is_shared ?
                            layout::TokenSrcMetadata(sym_buffer.rank_idx, pool_m_idx + first_token_idx + lane_idx, kNumTopk) :
                            *workspace.get_token_src_metadata_ptr(pool_m_idx + first_token_idx + lane_idx);
                        if constexpr (kCombineOwner) {
                            if (shared_storage.combine_owner.enabled()) {
                                const auto destination = shared_storage.combine_owner.template location_from_source<kCombineOwnerLeaveLocal>(
                                    dst_rank_idx, dst_token_idx);
                                dst_rank_idx = destination.rank;
                                dst_token_idx = destination.row;
                            }
                        }
                        const auto dst_token = buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx).get_data_buffer(dst_token_idx);
                        dst_ptr = sym_buffer.map(math::advance_ptr<float4>(dst_token.get_base_ptr(), n_block_idx * BLOCK_N * static_cast<uint32_t>(sizeof(nv_bfloat16))), dst_rank_idx);
                    }

                    if (first_token_idx < valid_m) {
                        #pragma unroll
                        for (uint32_t r = 0; r < 2; ++ r) {
                            #pragma unroll
                            for (uint32_t c = 0; c < WGMMA::kNumAccum / 32; ++ c) {
                                // A thread holds the fragment of `stmatrix` as it is: 4 matrices of 8 tokens x 8 channels per instruction
                                #pragma unroll
                                for (uint32_t i = 0; i < 8; i += 4) {
                                    const auto accum_idx = (c * 8 + i) * 4 + r * 2;
                                    ptx::SM90_U32x4_STSM_N<uint32_t>::copy(
                                        math::cast_into_bf16_and_pack(final_accum[0][accum_idx +  0], final_accum[0][accum_idx +  1]),
                                        math::cast_into_bf16_and_pack(final_accum[0][accum_idx +  4], final_accum[0][accum_idx +  5]),
                                        math::cast_into_bf16_and_pack(final_accum[0][accum_idx +  8], final_accum[0][accum_idx +  9]),
                                        math::cast_into_bf16_and_pack(final_accum[0][accum_idx + 12], final_accum[0][accum_idx + 13]),
                                        warp_smem_d + (lane_idx % 8) * kNumL2StoreRowBytes + ((i + lane_idx / 8) ^ (lane_idx % 8)) * kNumBankGroupBytes
                                    );
                                }
                                __syncwarp();

                                // 8 lanes write 128 bytes of one token row
                                #pragma unroll
                                for (uint32_t i = 0; i < 8; i += 4) {
                                    const uint32_t row = i + lane_idx / 8;
                                    const auto packed = ptx::ld_shared(reinterpret_cast<const float4*>(
                                        warp_smem_d + row * kNumL2StoreRowBytes + ((lane_idx % 8) ^ row) * kNumBankGroupBytes));
                                    const auto row_dst_ptr = reinterpret_cast<float4*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(dst_ptr), r * 8 + row));
                                    if (row_dst_ptr != nullptr)
                                        row_dst_ptr[c * 8 + lane_idx % 8] = packed;
                                }
                                __syncwarp();
                            }
                        }
                    }
                    continue;
                } else
                #pragma unroll
                for (uint32_t s = 0; s < BLOCK_M / STORE_BLOCK_M_L2; ++ s) {
                    if (s * STORE_BLOCK_M_L2 >= valid_m)
                        break;

                    // Wait shared memory release from the previous NVLink store
                    if (s > 0)
                        ordered_ptx::sync_aligned(128, l2_store_barrier_idx);

                    // Store into shared memory: 4 transposed 8x8 matrices per `stmatrix`, i.e. 2 token atoms by 2 row atoms
                    #pragma unroll
                    for (uint32_t t = 0; t < kNumRowTiles; ++ t) {
                        #pragma unroll
                        for (uint32_t i = 0; i < STORE_BLOCK_M_L2 / 8; i += 2) {
                            const uint32_t accum_idx = s * (STORE_BLOCK_M_L2 / 8) + i;
                            const uint32_t row = (i + lane_idx / 16) * 8 + lane_idx % 8;
                            const uint32_t col = warp_idx_in_wg * 2 + (lane_idx / 8) % 2;
                            ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
                                math::cast_into_bf16_and_pack(final_accum[t][accum_idx * 4 + 0], final_accum[t][accum_idx * 4 + 1]),
                                math::cast_into_bf16_and_pack(final_accum[t][accum_idx * 4 + 2], final_accum[t][accum_idx * 4 + 3]),
                                math::cast_into_bf16_and_pack(final_accum[t][accum_idx * 4 + 4], final_accum[t][accum_idx * 4 + 5]),
                                math::cast_into_bf16_and_pack(final_accum[t][accum_idx * 4 + 6], final_accum[t][accum_idx * 4 + 7]),
                                smem_d + t * kNumL2StoreTileBytes + row * kNumL2StoreRowBytes + (col ^ (row % 8)) * kNumBankGroupBytes
                            );
                        }
                    }
                    ordered_ptx::sync_aligned(128, l2_store_barrier_idx);

                    // Write into remote buffers
                    #pragma unroll
                    for (uint32_t i = 0; i < STORE_BLOCK_M_L2 / 16; ++ i) {
                        const uint32_t row = i * 16 + warp_idx_in_wg * 4 + lane_idx / 8;
                        const uint32_t m_idx_in_block = s * STORE_BLOCK_M_L2 + row;
                        if (m_idx_in_block >= valid_m)
                            break;

                        // Shared experts write the extra combine slot `kNumTopk` of their own tokens
                        auto [dst_rank_idx, dst_token_idx, dst_topk_idx] = is_shared ?
                            layout::TokenSrcMetadata(sym_buffer.rank_idx, pool_m_idx + m_idx_in_block, kNumTopk) :
                            *workspace.get_token_src_metadata_ptr(pool_m_idx + m_idx_in_block);
                        if constexpr (kTokensOnM and not kMathTokensOnM and kCombineOwner) {
                            if (shared_storage.combine_owner.enabled()) {
                                const auto destination = shared_storage.combine_owner.template location_from_source<kCombineOwnerLeaveLocal>(
                                    dst_rank_idx, dst_token_idx);
                                dst_rank_idx = destination.rank;
                                dst_token_idx = destination.row;
                            }
                        }
                        const auto packed = ptx::ld_shared(reinterpret_cast<const float4*>(
                            smem_d + row * kNumL2StoreRowBytes + ((lane_idx % 8) ^ (row % 8)) * kNumBankGroupBytes));
                        const auto dst_token = buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx).get_data_buffer(dst_token_idx);
                        const auto dst_ptr = math::advance_ptr<float4>(
                            dst_token.get_base_ptr(),
                            (n_block_idx * BLOCK_N + first_row_tile_idx * WGMMA::M) * static_cast<uint32_t>(sizeof(nv_bfloat16)) +
                            (lane_idx % 8) * static_cast<uint32_t>(sizeof(float4)));
                        *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;

                        // The second tile holds the next 64 channels
                        if constexpr (kNumRowTiles > 1) {
                            *sym_buffer.map(dst_ptr + kNumL2StoreRowBytes / sizeof(float4), dst_rank_idx) = ptx::ld_shared(reinterpret_cast<const float4*>(
                                smem_d + kNumL2StoreTileBytes + row * kNumL2StoreRowBytes + ((lane_idx % 8) ^ (row % 8)) * kNumBankGroupBytes));
                        }
                    }
                }

                // Ensure the next epilogue safe to use shared memory
                sync_epilogue();
            }
        }

        // Combine: reduce top-k results and write back
        // Reuse shared memory from the start up to `peer_amax`
        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);

        // 3 slots of chunk is needed: 2 load stages and 1 store
        constexpr uint32_t kNumChunkSlots = 3;
        constexpr uint32_t kNumMaxRegistersForBuffer = 128;

        // Either 1 or 2 chunks, limited by both smem and registers
        constexpr uint32_t kNumChunks =
            kNumChunkSlots * kNumMathWarps * kNumHiddenBytes <= kNumReusableSmemBytes and kHidden <= 32 * kNumMaxRegistersForBuffer ? 1 : 2;
        constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
        constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        DG_STATIC_ASSERT(kNumChunkSlots * kNumMathWarps * kNumHiddenBytes / kNumChunks <= kNumReusableSmemBytes, "Hidden is too large");
        DG_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
        DG_STATIC_ASSERT(kNumTopk + (kHasShared ? 1u : 0u) <= 32u, "Top-k + shared must fit in a single warp");
        DG_STATIC_ASSERT(not kCombineOwner or kNumChunks == 1, "Relocated combine publishes a whole row");
#ifdef DG_SM90_MOE_M128_FINAL_RETURN_CODEC
    #if defined(DG_SM90_MOE_M128_PACKET_B_PIPELINE) || defined(DG_SM90_MOE_M128_TRANSPOSE) || defined(DG_SM90_MOE_M128_COLD_COMBINE_DEPTH3)
    #error "The final BF16 return codec is isolated to raw M128"
    #endif
        namespace return_codec = layout::bf16_final_return;
        DG_STATIC_ASSERT(kCombineOwner and kPeerRelay and kNumExperts == 352 and kNumStages == 5 and kTokensOnM and
                         kCommonSW128Weights and not kRegisterWeights and kNumChunks == 1 and
                         kNumHiddenBytes == return_codec::kRawRowBytes and kNumUint4PerLane == return_codec::kGroups,
                         "Final BF16 return codec requires the raw five-stage 352 layout");
#endif

        // Per-warp buffer: 2 stage load buffers + 1 store buffer
        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint4>(smem_buffer, (math_warp_idx + i * kNumMathWarps) * kNumChunkBytes);
        });
        const auto combine_store_buffer  = math::advance_ptr<uint4>(smem_buffer, (math_warp_idx + kNumMathWarps * 2) * kNumChunkBytes);

        // Per-warp barriers
        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return &shared_storage.combine_barriers[i + math_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;

        // Even an empty routed schedule must await tag 1 before peer reads.
        if (early_shared)
            ordered_ptx::sync_unaligned(kNumDispatchThreads + kNumMathThreads, kDispatchReadyBarrierIdx);

        // Peers' grid indices for tagging their combine readiness
        uint64_t peer_grid_idx = 0;
        if (sm_idx == 0 and math_thread_idx < kNumRanks)
            peer_grid_idx = *workspace.get_peer_grid_idx_ptr(math_thread_idx);

        // All local L2 writes are done after this grid sync
        comm::grid_sync<kNumSMs, kMathGridSyncIndex>(
            workspace, sm_idx, math_thread_idx,
            [&]() { ordered_ptx::sync_aligned(kNumMathThreads, kMathFullBarrierIdx); }
        );

        // Notify remote ranks; ordered before the cleanup barrier by the dispatch/math sync below
        if (sm_idx == 0 and math_thread_idx < kNumRanks)
            ptx::st_rel_sys(sym_buffer.map(workspace.get_combine_ready_grid_idx_ptr(sym_buffer.rank_idx), math_thread_idx), peer_grid_idx);

        // Barrier with dispatch warps, so that they can do clean workspace
        ordered_ptx::fence_view_async_shared();
        ordered_ptx::sync_unaligned(kNumDispatchThreads + kNumMathThreads, kDispatchWithMathBarrierIdx);

        // Iterate over all token chunks
        const auto grid_idx = ptx::get_grid_idx() + 1;
        uint32_t num_remote_tasks = 0;
        if constexpr (kCombineOwner)
            num_remote_tasks = shared_storage.combine_owner.template remote_task_count<kCombineOwnerLeaveLocal>(sym_buffer.rank_idx);
        for (uint32_t token_chunk_idx = math_warp_idx * kNumSMs + sm_idx; token_chunk_idx < num_tokens * kNumChunks + num_remote_tasks; token_chunk_idx += kNumSMs * kNumMathWarps) {
            uint32_t token_idx = token_chunk_idx / kNumChunks;
            const uint32_t chunk_idx = token_chunk_idx % kNumChunks;
            uint32_t leaf_row = token_idx;
            uint32_t origin_rank = sym_buffer.rank_idx;
            if constexpr (kCombineOwner) {
                const auto& ownership = shared_storage.combine_owner;
                if (token_chunk_idx < num_remote_tasks) {
                    // Finish the cold rank's remote rows before its own rows. All
                    // producers have already published their L2 completion.
                    const auto origin = ownership.template remote_source<kCombineOwnerLeaveLocal>(sym_buffer.rank_idx, token_chunk_idx);
                    origin_rank = origin.rank;
                    token_idx = origin.row;
                    leaf_row = ownership.template location_from_source<kCombineOwnerLeaveLocal>(origin_rank, token_idx).row;
                    asm volatile("fence.proxy.alias;" ::: "memory");
                } else {
                    token_idx -= num_remote_tasks;
                    leaf_row = token_idx;
                    const auto owner = ownership.template location_from_source<kCombineOwnerLeaveLocal>(origin_rank, token_idx);
                    if (owner.rank != origin_rank) {
                        // Shared L2 wrote to the owner's mailbox. This origin's
                        // shared slot now holds the already reduced BF16 row.
#ifdef DG_SM90_MOE_M128_FINAL_RETURN_CODEC
                        uint32_t wire_groups = 0;
#endif
                        if (lane_idx == 0) {
                            auto* ready = combine_final_ready + token_idx;
#ifdef DG_SM90_MOE_M128_FINAL_RETURN_CODEC
                            uint64_t ready_word = 0;
                            comm::wait_until([&]() { ready_word = ptx::ld_acq_sys(ready); return ready_word != 0; },
                                             [&]() { printf("DeepGEMM combine return timeout: rank=%u, token=%u\n", origin_rank, token_idx); });
                            DG_DEVICE_ASSERT((ready_word & 1) and ready_word <= ((uint64_t{return_codec::kValidGroups} << 1) | 1));
                            wire_groups = static_cast<uint32_t>(ready_word >> 1);
                            const uint32_t wire_bytes = return_codec::wire_bytes(wire_groups);
#else
                            comm::wait_until([&]() { return ptx::ld_acq_sys(ready) == 1; },
                                             [&]() { printf("DeepGEMM combine return timeout: rank=%u, token=%u\n", origin_rank, token_idx); });
#endif
                            asm volatile("fence.proxy.alias;" ::: "memory");
                            ptx::fence_proxy_async_global();
                            const auto row = buffer.combine_token_buffer.get_rank_buffer(kNumTopk).get_data_buffer(token_idx);
                            ptx::tma_load_1d(combine_load_buffer[load_stage_idx], row.get_base_ptr(),
#ifdef DG_SM90_MOE_M128_FINAL_RETURN_CODEC
                                             combine_load_barriers[load_stage_idx], wire_bytes);
                            ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[load_stage_idx], wire_bytes);
#else
                                             combine_load_barriers[load_stage_idx], kNumChunkBytes);
                            ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[load_stage_idx], kNumChunkBytes);
#endif
                        }
                        __syncwarp();
                        combine_load_barriers[load_stage_idx]->wait(combine_phase);
                        __syncwarp();
#ifdef DG_SM90_MOE_M128_FINAL_RETURN_CODEC
                        wire_groups = __shfl_sync(0xffffffff, wire_groups, 0);
                        const auto packed_input = combine_load_buffer[load_stage_idx];
                        auto* return_buffer = packed_input;
                        if (wire_groups) {
                            // Ordinary combine has drained both load buffers. Its
                            // potentially outstanding store uses a separate buffer.
                            return_buffer = combine_load_buffer[load_stage_idx ^ 1];
                            return_codec::expand(reinterpret_cast<const uint8_t*>(packed_input),
                                                 return_buffer, wire_groups, lane_idx);
                            ordered_ptx::fence_view_async_shared();
                            __syncwarp();
                        }
#endif
                        if (lane_idx == 0) {
                            ptx::tma_store_1d(
                                math::advance_ptr(y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes),
#ifdef DG_SM90_MOE_M128_FINAL_RETURN_CODEC
                                return_buffer, kNumChunkBytes);
#else
                                combine_load_buffer[load_stage_idx], kNumChunkBytes);
#endif
                            cute::tma_store_arrive();
                            ptx::tma_store_wait<0>();
                        }
                        __syncwarp();
                        combine_phase ^= load_stage_idx;
                        load_stage_idx ^= 1;
                        continue;
                    }
                }
            }

            // Read top-k slot indices: each lane reads one slot, then broadcast via exchange
            const auto local_slots = buffer.input_topk_idx_buffer.get_base_ptr<int64_t>();
            // The origin waits for every relocated row, including a shared-only row,
            // so it cannot stage the next launch before this read.
            const auto slots = kCombineOwner and origin_rank != sym_buffer.rank_idx ?
                sym_buffer.map(local_slots, origin_rank) : local_slots;
            int stored_topk_slot_idx = lane_idx < kNumTopk ?
                static_cast<int>(slots[token_idx * kNumTopk + lane_idx]) :
                (kHasShared and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);
#ifdef DG_SM90_MOE_416_PLANNER
            if (lane_idx < kNumTopk) stored_topk_slot_idx = remap_expert(stored_topk_slot_idx);
#endif
            const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);

            // Wait for the ranks of the selected experts to finish their L2 writes
            const bool is_routed = lane_idx < kNumTopk and stored_topk_slot_idx >= 0;
            const bool is_remote_shared = kCombineOwner and lane_idx == kNumTopk and origin_rank != sym_buffer.rank_idx;
            const auto peer_ready_ptr = workspace.get_combine_ready_grid_idx_ptr(
                is_remote_shared ? origin_rank : (is_routed ? static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank : 0));
            comm::wait_until([&]() { return __all_sync(0xffffffff, not (is_routed or is_remote_shared) or ptx::ld_acq_sys(peer_ready_ptr) == grid_idx); },
                             [&]() { printf("DeepGEMM combine peers timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx); });
            ptx::fence_proxy_async_global();

            const uint32_t chunk_byte_offset = chunk_idx * kNumChunkBytes;

            // Move mask and load
            uint32_t mask = total_mask;
            const auto move_mask_and_load = [&](const uint32_t& i) {
                if (mask) {
                    // Shared slot goes first, then routed slots in top-k order
                    const uint32_t slot_idx = (mask >> kNumTopk) ? kNumTopk : __ffs(mask) - 1;
                    mask ^= 1 << slot_idx;

                    // Load
                    if (cute::elect_one_sync()) {
                        const auto src_ptr = math::advance_ptr<uint8_t>(
                            buffer.combine_token_buffer.get_rank_buffer(slot_idx)
                                                .get_data_buffer(leaf_row).get_base_ptr(),
                            chunk_byte_offset);
                        ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumChunkBytes);
                        ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumChunkBytes);
                    }
                    __syncwarp();
                    return true;
                }
                return false;
            };

            // Load the first selection
            bool do_reduce = move_mask_and_load(load_stage_idx);

            // Accumulate all top-k contributions for this chunk in float registers
            float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
            while (do_reduce) {
                // Prefetch next top-k into the buffer while current is being accumulated
                do_reduce = move_mask_and_load(load_stage_idx ^ 1);

                // Accumulate
                combine_load_barriers[load_stage_idx]->wait(combine_phase);
                #pragma unroll
                for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                    const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                    const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                        ptx::accumulate(reduced[j * kNumElemsPerUint4 + l], bf16_values[l]);
                }
                ordered_ptx::fence_view_async_shared();
                __syncwarp();
                combine_phase ^= load_stage_idx;
                load_stage_idx ^= 1;
            }

#ifdef DG_SM90_MOE_M128_FINAL_RETURN_CODEC
            const bool encode_return = origin_rank != sym_buffer.rank_idx;
            uint32_t return_groups = 0, return_bytes = 0;
#endif
            // Cast
            #pragma unroll
            for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                uint4 casted;
                auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                #pragma unroll
                for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                    casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumElemsPerUint4 + l]);

                // Wait share memory release and write
                if (j == 0) {
                    ptx::tma_store_wait<0>();
                    __syncwarp();
                }
#ifdef DG_SM90_MOE_M128_FINAL_RETURN_CODEC
                if (encode_return) {
                    const bool packed = __all_sync(0xffffffff, return_codec::eligible(casted));
                    return_codec::store_group(reinterpret_cast<uint8_t*>(combine_store_buffer) + return_bytes,
                                              casted, lane_idx, packed);
                    return_groups |= static_cast<uint32_t>(packed) << j;
                    return_bytes += packed ? return_codec::kPackedGroupBytes : return_codec::kRawGroupBytes;
                } else {
                    ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                                   casted.x, casted.y, casted.z, casted.w);
                }
#else
                ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                               casted.x, casted.y, casted.z, casted.w);
#endif
            }
            __syncwarp();

            // TMA store the token chunk
            if (kCombineOwner ? lane_idx == 0 : cute::elect_one_sync()) {
                const bool remote_return = kCombineOwner and origin_rank != sym_buffer.rank_idx;
                const auto dst = remote_return ?
                    sym_buffer.map(buffer.combine_token_buffer.get_rank_buffer(kNumTopk)
                                                       .get_data_buffer(token_idx).get_base_ptr(), origin_rank) :
                    math::advance_ptr(y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk_byte_offset);
                ordered_ptx::fence_view_async_shared();
#ifdef DG_SM90_MOE_M128_FINAL_RETURN_CODEC
                ptx::tma_store_1d(dst, combine_store_buffer, remote_return ? return_bytes : kNumChunkBytes);
#else
                ptx::tma_store_1d(dst, combine_store_buffer, kNumChunkBytes);
#endif
                cute::tma_store_arrive();
                if constexpr (kCombineOwner) {
                    if (remote_return) {
                        ptx::tma_store_wait<0>();
                        asm volatile("fence.proxy.alias;" ::: "memory");
#ifdef DG_SM90_MOE_M128_FINAL_RETURN_CODEC
                        const uint64_t ready_word = (static_cast<uint64_t>(return_groups) << 1) | 1;
                        ptx::st_rel_sys(sym_buffer.map(combine_final_ready + token_idx, origin_rank), ready_word);
#else
                        ptx::st_rel_sys(sym_buffer.map(combine_final_ready + token_idx, origin_rank), 1);
#endif
                    }
                }
            }
            __syncwarp();
        }
        cute::tma_store_wait<0>();
    }

    // The peer CTA may still access the shared memory
    cute::cluster_sync();
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_90a");
#endif
}

} // namespace deep_gemm

#pragma nv_diagnostic pop
#pragma clang diagnostic pop
