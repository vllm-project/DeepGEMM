#pragma once

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cutlass/arch/barrier.h>

#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>

// Fork-only TRT-LLM MoE weight layouts, shared by `sm100_bf16_mega_moe_ext` and `sm100_nvfp4_mega_moe`.
// A kernel selects them with `kUseTrtllmWeights`; its native (upstream) weight path stays in the kernel.
//
// TRT-LLM prepares MoE weights for its own kernels:
//   - L1 rows are SwiGLU `[up; gate]` and shuffled so that, after the MMA, each lane holds up before gate and
//     2 adjacent output channels in its 2 TMEM fragments (`kL1GateIdx`, `store_bf16_l1_output_atom`)
//   - L2 rows are shuffled in groups of 32, which the L2 tensor maps undo (`make_trtllm_*_l2_tma_desc` on the host)
//   - BF16 weights are `[num_experts, K / 64, N, 64]` (`load_bf16_weight_tile`)
//   - NVFP4 weights are packed E2M1 `[num_experts, N, K / 2]` and their E4M3 scales are block-swizzled
//     `[N / 128][K / 64][128 words]` (`load_nvfp4_weight_tile`, `store_nvfp4_l1_output_atom`)
// The host helpers (tensor maps) are in `csrc/jit_kernels/impls/trtllm_weights.hpp`.
namespace deep_gemm::layout::trtllm {

// Position of the gate (and the up) fragment in each pair of L1 accumulator fragments a lane holds
template <bool kUseTrtllmWeights>
static constexpr uint32_t kL1GateIdx = kUseTrtllmWeights ? 1 : 0;
template <bool kUseTrtllmWeights>
static constexpr uint32_t kL1UpIdx = 1 - kL1GateIdx<kUseTrtllmWeights>;

#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)

// BF16: load a 2-CTA `LOAD_BLOCK_N x BLOCK_K` weight tile of expert `expert_idx` at output row `n_idx`; L1 maps are
// `(64, N, E * K / 64)` and L2 maps `(64, 4, 8, N / 32, E * K / 64)`, which undo the 32-row shuffle
template <uint32_t BLOCK_K, uint32_t LOAD_BLOCK_N, uint32_t kSwizzleBMode, typename dtype_t>
CUTLASS_DEVICE void load_bf16_weight_tile(const void* tensor_map, cutlass::arch::ClusterTransactionBarrier* barrier,
                                          dtype_t* smem, const bool& is_l1,
                                          const uint32_t& expert_idx, const uint32_t& shape_k,
                                          const uint32_t& k_block_idx, const uint32_t& n_idx) {
    const uint32_t k_block_offset = expert_idx * (shape_k / BLOCK_K) + k_block_idx;
    if (is_l1) {
        tma::copy_nd<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, dtype_t, 3>(
            tensor_map, barrier, smem, 2, 0, n_idx, k_block_offset);
    } else {
        tma::copy_nd<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, dtype_t, 5>(
            tensor_map, barrier, smem, 2, 0, 0, 0, n_idx / 32, k_block_offset);
    }
}

// BF16: stage one `ATOM_M`-row atom of SwiGLU outputs into the 128B-swizzled L1 output tile
// NOTES: with TRT's shuffle, lane `t` holds channels `2 * (t / 4) + {0, 1}` of its warp's 16 for rows `2 * (t % 4) + {0, 1}`,
// in `channel_0` (the lane's first channel of both rows) and `channel_1` (the second)
template <uint32_t ATOM_M, uint32_t L1_OUT_BLOCK_N, uint32_t kNumBankGroupBytes, typename dtype_t>
CUTLASS_DEVICE void store_bf16_l1_output_atom(dtype_t* smem_tile, const uint32_t& atom_idx,
                                              const uint32_t& warp_idx_in_wg, const uint32_t& lane_idx,
                                              const nv_bfloat162& channel_0, const nv_bfloat162& channel_1) {
    DG_STATIC_ASSERT(sizeof(dtype_t) == sizeof(nv_bfloat16), "Invalid BF16 type");
    constexpr uint32_t kNumElemsPerBankGroup = kNumBankGroupBytes / sizeof(dtype_t);
    const uint32_t channel = warp_idx_in_wg * 16 + (lane_idx / 4) * 2;
    #pragma unroll
    for (uint32_t t = 0; t < 2; ++ t) {
        const uint32_t row = (lane_idx % 4) * 2 + t;
        const auto smem_ptr = smem_tile
                            + (atom_idx * ATOM_M + row) * L1_OUT_BLOCK_N
                            + ((channel / kNumElemsPerBankGroup) ^ row) * kNumElemsPerBankGroup
                            + channel % kNumElemsPerBankGroup;
        const auto pair = t == 0 ? __halves2bfloat162(channel_0.x, channel_1.x) : __halves2bfloat162(channel_0.y, channel_1.y);
        *reinterpret_cast<nv_bfloat162*>(smem_ptr) = pair;
    }
}

// NVFP4: load one 2-CTA `LOAD_BLOCK_N x BLOCK_K` weight tile and its scales at K element `k_idx` (within the expert)
// and output row `n_idx` (with the expert's offset) into the native shared memory images. L1 weights use the native
// map and L1 scales a `(128, K / 64, N / 128)` word map; L2 maps are `(K / 2, 4, 8, N / 32)` bytes (one `BLOCK_K / 2`-byte
// swizzled box) and `(4, 4, 8, K / 64, N / 128)` words, which undo the 32-row shuffle. Called by one thread, before the
// barrier's arrival
template <uint32_t BLOCK_K, uint32_t LOAD_BLOCK_N, uint64_t kCacheHint, typename weight_dtype_t>
CUTLASS_DEVICE void load_nvfp4_weight_tile(const void* tensor_map_b, const void* tensor_map_sfb,
                                           cutlass::arch::ClusterTransactionBarrier* barrier,
                                           weight_dtype_t* smem_b, uint32_t* smem_sfb, const bool& is_l1,
                                           const uint32_t& k_idx, const uint32_t& n_idx) {
    DG_STATIC_ASSERT(BLOCK_K % 64 == 0 and BLOCK_K / 2 <= 128 and LOAD_BLOCK_N == 128, "Invalid TRT-LLM NVFP4 tile");
    const auto barrier_ptr = reinterpret_cast<uint64_t*>(barrier);
    if (is_l1) {
        tma::copy<BLOCK_K, LOAD_BLOCK_N, BLOCK_K / 2, weight_dtype_t, false, kCacheHint>(
            tensor_map_b, barrier, smem_b, k_idx, n_idx, 2);
        cute::SM100_TMA_2SM_LOAD_3D::copy(tensor_map_sfb, barrier_ptr, kCacheHint, smem_sfb, 0, k_idx / 64, n_idx / 128);
    } else {
        cute::SM100_TMA_2SM_LOAD_4D::copy(tensor_map_b, barrier_ptr, kCacheHint, smem_b, k_idx / 2, 0, 0, n_idx / 32);
        cute::SM100_TMA_2SM_LOAD_5D::copy(tensor_map_sfb, barrier_ptr, kCacheHint, smem_sfb, 0, 0, 0, k_idx / 64, n_idx / 128);
    }
}

// NVFP4: stage one `ATOM_M`-row atom of quantized SwiGLU outputs into the 32B-swizzled packed E2M1 L1 output tile
// NOTES: with TRT's shuffle, lane `t` holds channels `2 * (t / 4) + {0, 1}` of its warp's 16 in `channel_0` and
// `channel_1` (2 rows each, `.x` and `.y`), so each lane packs the two nibbles of 2 bytes without a lane exchange
template <uint32_t ATOM_M, uint32_t L1_OUT_BLOCK_N_BYTES>
CUTLASS_DEVICE void store_nvfp4_l1_output_atom(uint8_t* smem_tile, const uint32_t& atom_idx,
                                               const uint32_t& warp_idx_in_wg, const uint32_t& lane_idx,
                                               const float2& channel_0, const float2& channel_1) {
    const uint32_t smem_row = atom_idx * ATOM_M + (lane_idx % 4) * 2;
    const uint32_t col = warp_idx_in_wg * 8 + lane_idx / 4;
    #pragma unroll
    for (uint32_t t = 0; t < 2; ++ t) {
        const uint32_t row = smem_row + t;
        smem_tile[row * L1_OUT_BLOCK_N_BYTES + (col ^ ((row & 4) << 2))] = __nv_cvt_float2_to_fp4x2(
            t == 0 ? float2{channel_0.x, channel_1.x} : float2{channel_0.y, channel_1.y}, __NV_E2M1, cudaRoundNearest);
    }
}

#endif

} // namespace deep_gemm::layout::trtllm
