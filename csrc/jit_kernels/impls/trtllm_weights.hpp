#pragma once

#include <torch/csrc/stable/ops.h>
#include "../../utils/torch_compat.hpp"

#include "../../utils/exception.hpp"
#include "runtime_utils.hpp"

// Fork-only host side of the TRT-LLM MoE weight layouts (device side: `deep_gemm/layout/trtllm_weights.cuh`),
// shared by `sm100_bf16_mega_moe_ext` and `sm100_nvfp4_mega_moe`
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

} // namespace deep_gemm::trtllm
