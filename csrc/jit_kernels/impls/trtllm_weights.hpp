#pragma once

#include <torch/csrc/stable/ops.h>
#include "../../utils/torch_compat.hpp"

#include "../../utils/exception.hpp"
#include "runtime_utils.hpp"

// Fork-only host side of the TRT-LLM MoE weight layouts (device side: `deep_gemm/layout/trtllm_weights.cuh`),
// shared by `sm100_bf16_mega_moe_ext`, `sm100_nvfp4_mega_moe` and `sm100_fp8_fp4_mega_moe_ext`
namespace deep_gemm::trtllm {

// TRT-LLM BF16 weights: [num_experts, K / 64, N, 64]
static CUtensorMap make_trtllm_bf16_l1_tma_desc(const torch::stable::Tensor& weights, const int& load_block_n) {
    DG_HOST_ASSERT(weights.dim() == 4 and weights.size(3) == 64 and weights.is_contiguous());
    const auto rows = static_cast<cuuint64_t>(weights.size(2));
    CUtensorMap result;
    const cuuint64_t dims[3] = {64, rows, static_cast<cuuint64_t>(weights.size(0) * weights.size(1))};
    const cuuint64_t strides[2] = {128, rows * 128};
    const cuuint32_t box[3] = {64, static_cast<cuuint32_t>(load_block_n), 1};
    const cuuint32_t element_strides[3] = {1, 1, 1};
    DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, weights.mutable_data_ptr(), dims,
        strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return result;
}

// Also undoes TRT's 32-row L2 shuffle
static CUtensorMap make_trtllm_bf16_l2_tma_desc(const torch::stable::Tensor& weights, const int& load_block_n) {
    DG_HOST_ASSERT(weights.dim() == 4 and weights.size(3) == 64 and weights.is_contiguous());
    DG_HOST_ASSERT(weights.size(2) % 32 == 0 and load_block_n % 32 == 0);
    const auto rows = static_cast<cuuint64_t>(weights.size(2));
    CUtensorMap result;
    const cuuint64_t dims[5] = {64, 4, 8, rows / 32, static_cast<cuuint64_t>(weights.size(0) * weights.size(1))};
    const cuuint64_t strides[4] = {8 * 128, 128, 32 * 128, rows * 128};
    const cuuint32_t box[5] = {64, 4, 8, static_cast<cuuint32_t>(load_block_n / 32), 1};
    const cuuint32_t element_strides[5] = {1, 1, 1, 1, 1};
    DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 5, weights.mutable_data_ptr(), dims,
        strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return result;
}


// TRT layout reader adapted from sgl-project/DeepGEMM cbe1727eacd9ad704795584ce1421dd1f5a8d67e.
// MIT licensed; see the retained LICENSE.
// Undo TRT's L2 shuffle: GMEM row 32*i3 + 8*i1 + i2 -> SMEM row 32*i3 + 4*i2 + i1.
// One box is `box_inner_bytes` (64 or 128, also the swizzle span) of 128 rows.
static CUtensorMap make_trtllm_fp4_l2_tma_desc(
    const torch::stable::Tensor& weights, const int inner_bytes, const int rows, const int box_inner_bytes) {
    DG_HOST_ASSERT(weights.is_contiguous() and rows % 128 == 0);
    DG_HOST_ASSERT((box_inner_bytes == 64 or box_inner_bytes == 128) and inner_bytes % box_inner_bytes == 0);
    CUtensorMap result;
    const cuuint64_t dims[4] = {static_cast<cuuint64_t>(inner_bytes), 4, 8,
                                static_cast<cuuint64_t>(rows / 32)};
    const cuuint64_t strides[3] = {8ull * inner_bytes,
                                   static_cast<cuuint64_t>(inner_bytes), 32ull * inner_bytes};
    const cuuint32_t box[4] = {static_cast<cuuint32_t>(box_inner_bytes), 4, 8, 4};
    const cuuint32_t element_strides[4] = {1, 1, 1, 1};
    DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, weights.mutable_data_ptr(), dims,
        strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
        box_inner_bytes == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return result;
}

// TRT-LLM MXFP4 weights, packed E2M1 `[num_experts, N, K / 2]` with every linear 32-row shuffled (ReLU^2), loaded
// unpacked (`.b4x16_p64`) for `kind::mxf8f6f4`: map `(K, 4, 8, N / 32, E)` with a `(box_k, 4, 8, load_block_n / 32, 1)`
// 128B-swizzled box, GMEM row `32*i3 + 8*i1 + i2` -> SMEM row `32*i3 + 4*i2 + i1`
static CUtensorMap make_trtllm_mxfp4_unpacked_tma_desc(
    const torch::stable::Tensor& weights, const int& box_k, const int& load_block_n) {
    DG_HOST_ASSERT(weights.dim() == 3 and weights.is_contiguous() and weights.element_size() == 1);
    const auto num_experts = static_cast<cuuint64_t>(weights.size(0));
    const auto rows = static_cast<cuuint64_t>(weights.size(1));
    const auto row_bytes = static_cast<cuuint64_t>(weights.size(2));
    DG_HOST_ASSERT(rows % 32 == 0 and load_block_n % 32 == 0 and row_bytes % 64 == 0 and box_k == 128);
    CUtensorMap result;
    const cuuint64_t dims[5] = {row_bytes * 2, 4, 8, rows / 32, num_experts};
    const cuuint64_t strides[4] = {8 * row_bytes, row_bytes, 32 * row_bytes, rows * row_bytes};
    const cuuint32_t box[5] = {static_cast<cuuint32_t>(box_k), 4, 8, static_cast<cuuint32_t>(load_block_n / 32), 1};
    const cuuint32_t element_strides[5] = {1, 1, 1, 1, 1};
    DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 5, weights.mutable_data_ptr(), dims,
        strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return result;
}

// TRT SFs: [row block][k chunk][128 words]. L2 also undoes the 32-row shuffle.
static CUtensorMap make_trtllm_fp4_sf_tma_desc(
    const torch::stable::Tensor& sf, const bool& is_l1,
    const int& num_row_blocks, const int& num_k_chunks,
    const int& box_k_chunks, const int& box_row_blocks) {
    DG_HOST_ASSERT(num_row_blocks > 0 and num_k_chunks > 0);
    DG_HOST_ASSERT(box_k_chunks <= num_k_chunks and box_row_blocks <= num_row_blocks);
    CUtensorMap result;
    const auto row_block_stride = static_cast<cuuint64_t>(num_k_chunks) * 512ull;
    const cuuint32_t element_strides[5] = {1, 1, 1, 1, 1};
    if (is_l1) {
        const cuuint64_t dims[3] = {128, static_cast<cuuint64_t>(num_k_chunks),
                                    static_cast<cuuint64_t>(num_row_blocks)};
        const cuuint64_t strides[2] = {512ull, row_block_stride};
        const cuuint32_t box[3] = {128, static_cast<cuuint32_t>(box_k_chunks),
                                   static_cast<cuuint32_t>(box_row_blocks)};
        DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
            &result, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, sf.mutable_data_ptr(), dims,
            strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    } else {
        const cuuint64_t dims[5] = {4, 4, 8, static_cast<cuuint64_t>(num_k_chunks),
                                    static_cast<cuuint64_t>(num_row_blocks)};
        const cuuint64_t strides[4] = {128ull, 16ull, 512ull, row_block_stride};
        const cuuint32_t box[5] = {4, 4, 8, static_cast<cuuint32_t>(box_k_chunks),
                                   static_cast<cuuint32_t>(box_row_blocks)};
        DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
            &result, CU_TENSOR_MAP_DATA_TYPE_UINT32, 5, sf.mutable_data_ptr(), dims,
            strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    }
    return result;
}

} // namespace deep_gemm::trtllm
