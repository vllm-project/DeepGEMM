"""Compatibility facade for the former ``deep_gemm._C`` extension.

Keeping this module name preserves the existing Python API after moving
operator registration from pybind to ``TORCH_LIBRARY``. It loads the compiled
extension and forwards calls to ``torch.ops.deep_gemm``.
"""

import sys
import types

import torch
from pathlib import Path


class _EpilogueSpec:
    # `alpha` also carries the FP8 clamp value and `aux` the clamped count (see `csrc/apis/epilogue_class.hpp`)
    __slots__ = ('kind', 'alpha', 'sfd', 'aux')

    def __init__(self, kind, alpha=None, sfd=None, aux=None):
        self.kind = kind
        self.alpha = alpha
        self.sfd = sfd
        self.aux = aux


def _unpack_epilogue(value):
    if value is None:
        return 0, None, None, None
    assert isinstance(value, _EpilogueSpec), f'Unsupported epilogue value: {type(value)!r}'
    return value.kind, value.alpha, value.sfd, value.aux


def _load_extension():
    so_files = list(Path(__file__).parent.glob('_C_extension*.so'))
    assert len(so_files) == 1, (
        f'Expected one _C_extension*.so file, found {len(so_files)}: {so_files}'
    )
    torch.ops.load_library(str(so_files[0]))


_load_extension()
_torch_ops = torch.ops.deep_gemm


def _bind_guarded_ops(*names):
    """Bind ops when all are registered (matches one C++ #if guard group)."""
    present = [name for name in names if hasattr(_torch_ops, name)]
    if not present:
        return
    assert len(present) == len(names), (
        f'Guard group mismatch: {sorted(set(names) - set(present))} missing while '
        f'{present} are registered — the C++ #if guards for these ops have diverged.'
    )
    globals().update({name: getattr(_torch_ops, name) for name in names})


init = _torch_ops.init
shutdown = _torch_ops.shutdown
set_num_sms = _torch_ops.set_num_sms
get_num_sms = _torch_ops.get_num_sms
set_tc_util = _torch_ops.set_tc_util
get_tc_util = _torch_ops.get_tc_util
set_pdl = _torch_ops.set_pdl
get_pdl = _torch_ops.get_pdl
set_ignore_compile_dims = _torch_ops.set_ignore_compile_dims
get_mk_alignment_for_contiguous_layout = _torch_ops.get_mk_alignment_for_contiguous_layout
get_theoretical_mk_alignment_for_contiguous_layout = _torch_ops.get_theoretical_mk_alignment_for_contiguous_layout
cublaslt_gemm_nt = _torch_ops.cublaslt_gemm_nt
cublaslt_gemm_nn = _torch_ops.cublaslt_gemm_nn
cublaslt_gemm_tn = _torch_ops.cublaslt_gemm_tn
cublaslt_gemm_tt = _torch_ops.cublaslt_gemm_tt


def set_block_size_multiple_of(value):
    if isinstance(value, int):
        return _torch_ops.set_block_size_multiple_of([value])
    return _torch_ops.set_block_size_multiple_of(list(value))


def set_mk_alignment_for_contiguous_layout(value):
    return _torch_ops.set_mk_alignment_for_contiguous_layout(value)


def _unpack_ab_pair(a, b):
    return a[0], a[1], b[0], b[1]


def _unpack_kv(kv):
    return kv[0], kv[1]


def _as_int_list(value):
    """Reject a bare scalar instead of letting int[N] silently broadcast it into a list."""
    return None if value is None else list(value)


def _register_deep_gemm_kernels():
    """Export compatibility wrappers for the registered DeepGEMM kernels."""
    def fp8_fp4_gemm_nt(a, b, d, c=None, recipe=None, recipe_a=None, recipe_b=None,
                        compiled_dims='nk', disable_ue8m0_cast=False, alpha=None, epilogue=None):
        a_tensor, sfa, b_tensor, sfb = _unpack_ab_pair(a, b)
        return _torch_ops.fp8_fp4_gemm_nt(
            a_tensor, sfa, b_tensor, sfb, d, c, _as_int_list(recipe), _as_int_list(recipe_a), _as_int_list(recipe_b),
            compiled_dims, disable_ue8m0_cast, alpha, *_unpack_epilogue(epilogue),
        )

    def fp8_fp4_gemm_nn(a, b, d, c=None, recipe=None, recipe_a=None, recipe_b=None,
                        compiled_dims='nk', disable_ue8m0_cast=False, alpha=None, epilogue=None):
        a_tensor, sfa, b_tensor, sfb = _unpack_ab_pair(a, b)
        return _torch_ops.fp8_fp4_gemm_nn(
            a_tensor, sfa, b_tensor, sfb, d, c, _as_int_list(recipe), _as_int_list(recipe_a), _as_int_list(recipe_b),
            compiled_dims, disable_ue8m0_cast, alpha, *_unpack_epilogue(epilogue),
        )

    def fp8_fp4_gemm_tn(a, b, d, c=None, recipe=None, recipe_a=None, recipe_b=None,
                        compiled_dims='mn', disable_ue8m0_cast=False, alpha=None, epilogue=None):
        a_tensor, sfa, b_tensor, sfb = _unpack_ab_pair(a, b)
        return _torch_ops.fp8_fp4_gemm_tn(
            a_tensor, sfa, b_tensor, sfb, d, c, _as_int_list(recipe), _as_int_list(recipe_a), _as_int_list(recipe_b),
            compiled_dims, disable_ue8m0_cast, alpha, *_unpack_epilogue(epilogue),
        )

    def fp8_fp4_gemm_tt(a, b, d, c=None, recipe=None, recipe_a=None, recipe_b=None,
                        compiled_dims='mn', disable_ue8m0_cast=False, alpha=None, epilogue=None):
        a_tensor, sfa, b_tensor, sfb = _unpack_ab_pair(a, b)
        return _torch_ops.fp8_fp4_gemm_tt(
            a_tensor, sfa, b_tensor, sfb, d, c, _as_int_list(recipe), _as_int_list(recipe_a), _as_int_list(recipe_b),
            compiled_dims, disable_ue8m0_cast, alpha, *_unpack_epilogue(epilogue),
        )

    def m_grouped_fp8_fp4_gemm_nt_contiguous(a, b, d, grouped_layout, recipe=None, recipe_a=None, recipe_b=None,
                                             compiled_dims='nk', disable_ue8m0_cast=False, use_psum_layout=False,
                                             ensure_zero_padding=True, expected_m_for_psum_layout=None, epilogue=None):
        a_tensor, sfa, b_tensor, sfb = _unpack_ab_pair(a, b)
        return _torch_ops.m_grouped_fp8_fp4_gemm_nt_contiguous(
            a_tensor, sfa, b_tensor, sfb, d, grouped_layout, _as_int_list(recipe), _as_int_list(recipe_a), _as_int_list(recipe_b),
            compiled_dims, disable_ue8m0_cast, use_psum_layout, ensure_zero_padding,
            expected_m_for_psum_layout, *_unpack_epilogue(epilogue),
        )

    def m_grouped_fp8_fp4_gemm_nn_contiguous(a, b, d, grouped_layout, recipe=None, recipe_a=None, recipe_b=None,
                                             compiled_dims='nk', disable_ue8m0_cast=False, use_psum_layout=False,
                                             ensure_zero_padding=True, epilogue=None):
        a_tensor, sfa, b_tensor, sfb = _unpack_ab_pair(a, b)
        return _torch_ops.m_grouped_fp8_fp4_gemm_nn_contiguous(
            a_tensor, sfa, b_tensor, sfb, d, grouped_layout, _as_int_list(recipe), _as_int_list(recipe_a), _as_int_list(recipe_b),
            compiled_dims, disable_ue8m0_cast, use_psum_layout, ensure_zero_padding,
            *_unpack_epilogue(epilogue),
        )

    def m_grouped_fp8_fp4_gemm_nt_masked(a, b, d, masked_m, expected_m, recipe=None, recipe_a=None, recipe_b=None,
                                         compiled_dims='nk', disable_ue8m0_cast=False, epilogue=None):
        a_tensor, sfa, b_tensor, sfb = _unpack_ab_pair(a, b)
        return _torch_ops.m_grouped_fp8_fp4_gemm_nt_masked(
            a_tensor, sfa, b_tensor, sfb, d, masked_m, expected_m, _as_int_list(recipe), _as_int_list(recipe_a), _as_int_list(recipe_b),
            compiled_dims, disable_ue8m0_cast, *_unpack_epilogue(epilogue),
        )

    def k_grouped_fp8_gemm_tn_contiguous(a, b, d, ks_cpu, grouped_layout, c=None, recipe=(1, 1, 128),
                                         compiled_dims='mn', use_psum_layout=False, epilogue=None):
        a_tensor, sfa, b_tensor, sfb = _unpack_ab_pair(a, b)
        return _torch_ops.k_grouped_fp8_gemm_tn_contiguous(
            a_tensor, sfa, b_tensor, sfb, d, ks_cpu, grouped_layout, c, list(recipe),
            compiled_dims, use_psum_layout, *_unpack_epilogue(epilogue),
        )

    def k_grouped_fp8_gemm_nt_contiguous(a, b, d, ks_cpu, grouped_layout, c=None, recipe=(1, 1, 128),
                                         compiled_dims='mn', use_psum_layout=False, epilogue=None):
        a_tensor, sfa, b_tensor, sfb = _unpack_ab_pair(a, b)
        return _torch_ops.k_grouped_fp8_gemm_nt_contiguous(
            a_tensor, sfa, b_tensor, sfb, d, ks_cpu, grouped_layout, c, list(recipe),
            compiled_dims, use_psum_layout, *_unpack_epilogue(epilogue),
        )

    def fp8_einsum(expr, a, b, d, c=None, recipe=(1, 128, 128), epilogue=None, use_128x4_sfd_layout=False):
        d_tensor, sfd = d if isinstance(d, (tuple, list)) else (d, None)
        return _torch_ops.fp8_einsum(
            expr, a[0], a[1], b[0], b[1], d_tensor, c, list(recipe), sfd, use_128x4_sfd_layout,
            *_unpack_epilogue(epilogue),
        )

    def fp8_fp4_mqa_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end, max_seqlen_k,
                           logits_dtype=torch.float32, schedule_meta=None):
        q_fp, q_sf = q[0], q[1]
        kv_fp, kv_sf = _unpack_kv(kv)
        return _torch_ops.fp8_fp4_mqa_logits(
            q_fp, q_sf, kv_fp, kv_sf, weights, cu_seq_len_k_start, cu_seq_len_k_end, max_seqlen_k,
            logits_dtype, schedule_meta,
        )

    def fp8_fp4_paged_mqa_logits(q, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len,
                                 logits_dtype=torch.float32, indices=None):
        q_fp, q_sf = q[0], q[1]
        return _torch_ops.fp8_fp4_paged_mqa_logits(
            q_fp, q_sf, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len,
            logits_dtype, indices,
        )

    globals().update({
        'fp8_fp4_gemm_nt': fp8_fp4_gemm_nt,
        'fp8_fp4_gemm_nn': fp8_fp4_gemm_nn,
        'fp8_fp4_gemm_tn': fp8_fp4_gemm_tn,
        'fp8_fp4_gemm_tt': fp8_fp4_gemm_tt,
        'fp8_gemm_nt': fp8_fp4_gemm_nt,
        'fp8_gemm_nn': fp8_fp4_gemm_nn,
        'fp8_gemm_tn': fp8_fp4_gemm_tn,
        'fp8_gemm_tt': fp8_fp4_gemm_tt,
        'm_grouped_fp8_fp4_gemm_nt_contiguous': m_grouped_fp8_fp4_gemm_nt_contiguous,
        'm_grouped_fp8_fp4_gemm_nn_contiguous': m_grouped_fp8_fp4_gemm_nn_contiguous,
        'm_grouped_fp8_fp4_gemm_nt_masked': m_grouped_fp8_fp4_gemm_nt_masked,
        'm_grouped_fp8_gemm_nt_contiguous': m_grouped_fp8_fp4_gemm_nt_contiguous,
        'm_grouped_fp8_gemm_nn_contiguous': m_grouped_fp8_fp4_gemm_nn_contiguous,
        'm_grouped_fp8_gemm_nt_masked': m_grouped_fp8_fp4_gemm_nt_masked,
        'k_grouped_fp8_gemm_tn_contiguous': k_grouped_fp8_gemm_tn_contiguous,
        'k_grouped_fp8_gemm_nt_contiguous': k_grouped_fp8_gemm_nt_contiguous,
        'fp8_einsum': fp8_einsum,
        'fp8_fp4_mqa_logits': fp8_fp4_mqa_logits,
        'fp8_fp4_paged_mqa_logits': fp8_fp4_paged_mqa_logits,
    })

    # BF16 GEMMs
    def _bf16_gemm(name, a, b, d, c, compiled_dims, alpha, epilogue):
        return getattr(_torch_ops, name)(
            a, b, d, c, compiled_dims, alpha, *_unpack_epilogue(epilogue))

    def bf16_gemm_nt(a, b, d, c=None, compiled_dims='nk', alpha=None, epilogue=None):
        return _bf16_gemm('bf16_gemm_nt', a, b, d, c, compiled_dims, alpha, epilogue)

    def bf16_gemm_nn(a, b, d, c=None, compiled_dims='nk', alpha=None, epilogue=None):
        return _bf16_gemm('bf16_gemm_nn', a, b, d, c, compiled_dims, alpha, epilogue)

    def bf16_gemm_tn(a, b, d, c=None, compiled_dims='mn', alpha=None, epilogue=None):
        return _bf16_gemm('bf16_gemm_tn', a, b, d, c, compiled_dims, alpha, epilogue)

    def bf16_gemm_tt(a, b, d, c=None, compiled_dims='mn', alpha=None, epilogue=None):
        return _bf16_gemm('bf16_gemm_tt', a, b, d, c, compiled_dims, alpha, epilogue)

    def m_grouped_bf16_gemm_nt_contiguous(
        a, b, d, grouped_layout, compiled_dims='nk', use_psum_layout=False,
        ensure_zero_padding=True, expected_m_for_psum_layout=None, epilogue=None,
    ):
        return _torch_ops.m_grouped_bf16_gemm_nt_contiguous(
            a, b, d, grouped_layout, compiled_dims, use_psum_layout, ensure_zero_padding,
            expected_m_for_psum_layout, *_unpack_epilogue(epilogue),
        )

    def m_grouped_bf16_gemm_nn_contiguous(
        a, b, d, grouped_layout, compiled_dims='nk', use_psum_layout=False,
        ensure_zero_padding=True, epilogue=None,
    ):
        return _torch_ops.m_grouped_bf16_gemm_nn_contiguous(
            a, b, d, grouped_layout, compiled_dims, use_psum_layout, ensure_zero_padding,
            *_unpack_epilogue(epilogue),
        )

    def m_grouped_bf16_gemm_nt_masked(
        a, b, d, masked_m, expected_m, compiled_dims='nk', epilogue=None,
    ):
        return _torch_ops.m_grouped_bf16_gemm_nt_masked(
            a, b, d, masked_m, expected_m, compiled_dims, *_unpack_epilogue(epilogue),
        )

    def k_grouped_bf16_gemm_tn_contiguous(
        a, b, d, ks_cpu, grouped_layout, c=None, compiled_dims='mn',
        use_psum_layout=False, epilogue=None,
    ):
        return _torch_ops.k_grouped_bf16_gemm_tn_contiguous(
            a, b, d, ks_cpu, grouped_layout, c, compiled_dims, use_psum_layout,
            *_unpack_epilogue(epilogue),
        )

    def einsum(expr, a, b, d, c=None, epilogue=None):
        return _torch_ops.einsum(expr, a, b, d, c, *_unpack_epilogue(epilogue))

    globals().update({name: value for name, value in locals().items() if name in {
        'bf16_gemm_nt', 'bf16_gemm_nn', 'bf16_gemm_tn', 'bf16_gemm_tt',
        'm_grouped_bf16_gemm_nt_contiguous', 'm_grouped_bf16_gemm_nn_contiguous',
        'm_grouped_bf16_gemm_nt_masked', 'k_grouped_bf16_gemm_tn_contiguous', 'einsum',
    }})

    # Einsum, hyperconnection, and attention metadata
    _bind_guarded_ops(
        'tf32_hc_prenorm_gemm',           # hyperconnection.hpp
        'get_paged_mqa_logits_metadata',  # attention.hpp
    )

    # Layout helpers
    _bind_guarded_ops(
        'transform_sf_into_required_layout',
        'get_tma_aligned_size',
        'get_mn_major_tma_aligned_tensor',
        'get_mn_major_tma_aligned_packed_ue8m0_tensor',
        'get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor',
    )


_register_deep_gemm_kernels()


def get_mqa_logits_metadata(cu_seq_len_k_start, cu_seq_len_k_end, num_kv_tokens, num_heads):
    return _torch_ops.get_mqa_logits_metadata(cu_seq_len_k_start, cu_seq_len_k_end, num_kv_tokens, num_heads)


def get_sparse_mqa_logits_metadata(
    cu_seq_len_k_start,
    cu_seq_len_k_end,
    num_kv_tokens,
    sparse_kv_block_indices,
    qk_dtype,
    sparse_block_kv,
    use_unaligned_ks=False,
):
    return _torch_ops.get_sparse_mqa_logits_metadata(
        cu_seq_len_k_start,
        cu_seq_len_k_end,
        num_kv_tokens,
        sparse_kv_block_indices,
        qk_dtype,
        sparse_block_kv,
        use_unaligned_ks,
    )


def get_paged_sparse_mqa_logits_metadata(
    context_lens, block_table, indices, page_kv, sparse_kv_block_indices, qk_dtype, sparse_block_kv
):
    return _torch_ops.get_paged_sparse_mqa_logits_metadata(
        context_lens, block_table, indices, page_kv, sparse_kv_block_indices, qk_dtype, sparse_block_kv
    )


def fp8_fp4_sparse_mqa_logits(q, kv, weights, metadata, num_max_sparse_blocks, sparse_block_kv, use_unaligned_ks=False):
    return _torch_ops.fp8_fp4_sparse_mqa_logits(
        q[0], q[1], kv[0], kv[1], weights, metadata, num_max_sparse_blocks, sparse_block_kv, use_unaligned_ks
    )


def fp8_fp4_paged_sparse_mqa_logits(q, kv_cache, weights, metadata, num_max_sparse_blocks, sparse_block_kv):
    return _torch_ops.fp8_fp4_paged_sparse_mqa_logits(
        q[0], q[1], kv_cache, weights, metadata, num_max_sparse_blocks, sparse_block_kv
    )


def k_grouped_fp4_gemm_nt_contiguous(
    a, b, d, ks_cpu, grouped_layout, c=None, recipe=(1, 1, 32), compiled_dims='mn', use_psum_layout=False, epilogue=None
):
    return _torch_ops.k_grouped_fp4_gemm_nt_contiguous(
        a[0], a[1], b[0], b[1], d, ks_cpu, grouped_layout, c, list(recipe), compiled_dims,
        use_psum_layout, *_unpack_epilogue(epilogue),
    )


def cublaslt_nvfp4_gemm_nt(a, b, d, c=None):
    return _torch_ops.cublaslt_nvfp4_gemm_nt(a[0], a[1], b[0], b[1], d, c)


def batched_syrk(a, d):
    return _torch_ops.batched_syrk(a, d)


def batched_symm(a, b, d):
    return _torch_ops.batched_symm(a, b, d)


def mega_mhc(
    x,
    residual,
    shifted_prev_mix,
    post_mix,
    comb_res_mix,
    fn,
    mix_scales,
    mix_bases,
    hc_mult,
    hc_norm_eps,
    hc_pre_eps,
    hc_post_scale,
    sinkhorn_eps,
    num_sinkhorn_iters,
    rmsnorm_weight,
    rmsnorm_eps,
    rmsnorm_scale,
    new_residual,
    new_prev_mix,
    new_post_mix,
    new_comb_res_mix,
    y_bf16=None,
    y_fp8=None,
    y_gemm_sf=None,
    y_routed_sf=None,
    y_shared_sf=None,
    shared_sf_block_m=0,
):
    return _torch_ops.mega_mhc(
        x,
        residual,
        shifted_prev_mix,
        post_mix,
        comb_res_mix,
        fn,
        mix_scales,
        mix_bases,
        hc_mult,
        hc_norm_eps,
        hc_pre_eps,
        hc_post_scale,
        sinkhorn_eps,
        num_sinkhorn_iters,
        rmsnorm_weight,
        rmsnorm_eps,
        rmsnorm_scale,
        new_residual,
        new_prev_mix,
        new_post_mix,
        new_comb_res_mix,
        y_bf16,
        y_fp8,
        y_gemm_sf,
        y_routed_sf,
        y_shared_sf,
        shared_sf_block_m,
    )


def _is_sm90():
    return torch.cuda.get_device_capability()[0] == 9


def _make_slicer(slice_op, layout_info):
    def slice_input_buffers(buffer):
        return slice_op(buffer, layout_info)
    return slice_input_buffers


# Upstream's Mega MoE names (SM100); the stable ABI returns layout lists instead of slicers
get_token_alignment_for_mega_moe_inference = _torch_ops.get_token_alignment_for_mega_moe_inference
get_block_m_for_mega_moe_inference = _torch_ops.get_block_m_for_mega_moe_inference
bf16_mega_moe_inference = _torch_ops.bf16_mega_moe_inference


def get_symm_buffer_size_for_mega_moe_inference(
    num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
    mma_type, activation, num_shared_experts=0,
):
    num_bytes, layout_info = _torch_ops.get_symm_buffer_size_for_mega_moe_inference(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
        mma_type, activation, num_shared_experts,
    )
    return num_bytes, _make_slicer(_torch_ops._slice_symm_buffer_for_mega_moe_inference, layout_info)


def fp8_fp4_mega_moe_inference(
    y,
    l1_weights_tuple,
    l2_weights_tuple,
    shared_l1_weights_tuple_opt,
    shared_l2_weights_tuple_opt,
    cumulative_local_expert_recv_stats,
    sym_buffer,
    sym_buffer_ptrs,
    rank_idx,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    recipe,
    activation,
    activation_clamp_opt,
    fast_math,
    rms_weights=None,
    rms_eps=None,
    activation_alpha=1.0,
    activation_beta=0.0,
    num_tokens_for_block_m=None,
    split_route_cfg=None,
    max_splits=0,
):
    return _torch_ops.fp8_fp4_mega_moe_inference(
        y,
        l1_weights_tuple[0],
        l1_weights_tuple[1],
        l2_weights_tuple[0],
        l2_weights_tuple[1],
        shared_l1_weights_tuple_opt[0] if shared_l1_weights_tuple_opt is not None else None,
        shared_l1_weights_tuple_opt[1] if shared_l1_weights_tuple_opt is not None else None,
        shared_l2_weights_tuple_opt[0] if shared_l2_weights_tuple_opt is not None else None,
        shared_l2_weights_tuple_opt[1] if shared_l2_weights_tuple_opt is not None else None,
        cumulative_local_expert_recv_stats,
        sym_buffer,
        sym_buffer_ptrs,
        rank_idx,
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        list(recipe),
        activation,
        activation_clamp_opt,
        fast_math,
        rms_weights,
        rms_eps,
        activation_alpha,
        activation_beta,
        num_tokens_for_block_m,
        split_route_cfg,
        max_splits,
    )


def get_symm_buffer_size_for_fp8_fp4_mega_moe_ext(
    num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
    mma_type, activation, num_shared_experts, shared_bf16, with_post_expert_norm,
):
    num_bytes, layout_info = _torch_ops.get_symm_buffer_size_for_fp8_fp4_mega_moe_ext(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
        mma_type, activation, num_shared_experts, shared_bf16, with_post_expert_norm)

    def slice_input_buffers(buffer):
        return _torch_ops._slice_symm_buffer_for_fp8_fp4_mega_moe_ext(buffer, layout_info, shared_bf16)

    return num_bytes, slice_input_buffers


def fp8_fp4_mega_moe_ext(
    y, l1_weights, l2_weights, shared_l1_weights, shared_l2_weights, cumulative_local_expert_recv_stats,
    sym_buffer, sym_buffer_ptrs, rank_idx, num_max_tokens_per_rank, num_experts, num_topk, recipe,
    activation, activation_clamp, fast_math, activation_alpha, activation_beta, rms_weights, rms_eps,
    post_expert_norm_scales, post_expert_norm_eps, x_bf16, weight_layout='native', num_tokens_for_block_m=None,
):
    def split_shared(weights):
        if isinstance(weights, tuple):
            return weights
        return weights, None

    return _torch_ops.fp8_fp4_mega_moe_ext(
        y, *l1_weights, *l2_weights, *split_shared(shared_l1_weights), *split_shared(shared_l2_weights),
        cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs, rank_idx, num_max_tokens_per_rank,
        num_experts, num_topk, list(recipe), activation, activation_clamp, fast_math, activation_alpha,
        activation_beta, rms_weights, rms_eps, post_expert_norm_scales, post_expert_norm_eps, x_bf16, weight_layout,
        num_tokens_for_block_m)


# SM90 uses its own buffer layout (see `AI/mega-moe-fork.md`).
def get_symm_buffer_size_for_sm90_mega_moe(
    num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
    mma_type, activation, num_shared_experts=0, with_post_expert_norm=False,
):
    num_bytes, layout_info = _torch_ops.get_symm_buffer_size_for_sm90_mega_moe(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
        mma_type, activation, num_shared_experts, with_post_expert_norm,
    )
    return num_bytes, _make_slicer(_torch_ops._slice_symm_buffer_for_sm90_mega_moe, layout_info)


def sm90_fp8_fp4_mega_moe(
    y,
    l1_weights_tuple,
    l2_weights_tuple,
    shared_l1_weights_tuple_opt,
    shared_l2_weights_tuple_opt,
    cumulative_local_expert_recv_stats,
    sym_buffer,
    sym_buffer_ptrs,
    rank_idx,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    recipe,
    activation,
    activation_clamp_opt,
    fast_math,
    activation_alpha=1.0,
    activation_beta=0.0,
    num_tokens_for_block_m=None,
    post_expert_norm_scales=None,
    post_expert_norm_eps=0.0,
):
    return _torch_ops.sm90_fp8_fp4_mega_moe(
        y,
        l1_weights_tuple[0],
        l1_weights_tuple[1],
        l2_weights_tuple[0],
        l2_weights_tuple[1],
        shared_l1_weights_tuple_opt[0] if shared_l1_weights_tuple_opt is not None else None,
        shared_l1_weights_tuple_opt[1] if shared_l1_weights_tuple_opt is not None else None,
        shared_l2_weights_tuple_opt[0] if shared_l2_weights_tuple_opt is not None else None,
        shared_l2_weights_tuple_opt[1] if shared_l2_weights_tuple_opt is not None else None,
        cumulative_local_expert_recv_stats,
        sym_buffer,
        sym_buffer_ptrs,
        rank_idx,
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        list(recipe),
        activation,
        activation_clamp_opt,
        fast_math,
        activation_alpha,
        activation_beta,
        num_tokens_for_block_m,
        post_expert_norm_scales,
        post_expert_norm_eps,
    )


# Fork: the legacy names pick a kernel per call (SM90, the NVFP4 kernel for `fp4xfp4`, or upstream's)
def get_token_alignment_for_mega_moe():
    if _is_sm90():
        return _torch_ops.get_token_alignment_for_sm90_mega_moe()
    return _torch_ops.get_token_alignment_for_mega_moe_inference()


def get_block_m_for_mega_moe(num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk, mma_type):
    if _is_sm90():
        return _torch_ops.get_block_m_for_sm90_mega_moe(
            num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk, mma_type)
    if mma_type == 'fp4xfp4':
        return _torch_ops.get_block_m_for_fp4_fp4_mega_moe(
            num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk)
    return _torch_ops.get_block_m_for_mega_moe_inference(
        num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk, mma_type)


def get_token_alignment_for_nvfp4_mega_moe():
    return _torch_ops.get_token_alignment_for_nvfp4_mega_moe()


def get_block_m_for_nvfp4_mega_moe(
    num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk,
):
    return _torch_ops.get_block_m_for_nvfp4_mega_moe(
        num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk
    )


def nvfp4_mega_moe(
    y,
    l1_weights_tuple,
    l2_weights_tuple,
    shared_l1_weights_tuple_opt,
    shared_l2_weights_tuple_opt,
    cumulative_local_expert_recv_stats,
    sym_buffer,
    sym_buffer_ptrs,
    rank_idx,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    activation_clamp_opt,
    fast_math,
    activation_alpha,
    activation_beta,
    l1_alpha=None,
    l2_alpha=None,
    l2_activation_scale=1.0,
    use_x_scales=False,
    activation="swiglu",
    num_tokens_for_block_m=None,
):
    return _torch_ops.nvfp4_mega_moe(
        y,
        l1_weights_tuple[0],
        l1_weights_tuple[1],
        l2_weights_tuple[0],
        l2_weights_tuple[1],
        shared_l1_weights_tuple_opt[0] if shared_l1_weights_tuple_opt is not None else None,
        shared_l1_weights_tuple_opt[1] if shared_l1_weights_tuple_opt is not None else None,
        shared_l2_weights_tuple_opt[0] if shared_l2_weights_tuple_opt is not None else None,
        shared_l2_weights_tuple_opt[1] if shared_l2_weights_tuple_opt is not None else None,
        cumulative_local_expert_recv_stats,
        sym_buffer,
        sym_buffer_ptrs,
        rank_idx,
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        activation_clamp_opt,
        fast_math,
        activation_alpha,
        activation_beta,
        l1_alpha,
        l2_alpha,
        l2_activation_scale,
        use_x_scales,
        activation,
        num_tokens_for_block_m,
    )


def fp8_fp4_mega_moe(
    y,
    l1_weights_tuple,
    l2_weights_tuple,
    shared_l1_weights_tuple_opt,
    shared_l2_weights_tuple_opt,
    cumulative_local_expert_recv_stats,
    sym_buffer,
    sym_buffer_ptrs,
    rank_idx,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    recipe,
    activation,
    activation_clamp_opt,
    fast_math,
    activation_alpha=1.0,
    activation_beta=0.0,
    num_tokens_for_block_m=None,
):
    """The pre-``_inference`` argument order: SwiGLU alpha/beta follow ``fast_math``; SM90 runs its own kernel.

    ``num_tokens_for_block_m`` (default: this rank's tokens) picks BLOCK_M; pass one value on all ranks.
    """
    args = (y, l1_weights_tuple, l2_weights_tuple, shared_l1_weights_tuple_opt, shared_l2_weights_tuple_opt,
            cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs, rank_idx,
            num_max_tokens_per_rank, num_experts, num_topk, recipe, activation, activation_clamp_opt, fast_math)
    if _is_sm90():
        return sm90_fp8_fp4_mega_moe(*args, activation_alpha, activation_beta, num_tokens_for_block_m)
    return fp8_fp4_mega_moe_inference(*args, activation_alpha=activation_alpha, activation_beta=activation_beta,
                                      num_tokens_for_block_m=num_tokens_for_block_m)


def bf16_nvfp4_mega_moe(
    y,
    l1_weights_tuple,
    l2_weights_tuple,
    l1_global_scales,
    l2_global_scales,
    cumulative_local_expert_recv_stats,
    sym_buffer,
    sym_buffer_ptrs,
    rank_idx,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    activation,
    activation_alpha,
    activation_beta,
    num_tokens_for_block_m=None,
):
    return _torch_ops.bf16_nvfp4_mega_moe(
        y,
        l1_weights_tuple[0],
        l1_weights_tuple[1],
        l2_weights_tuple[0],
        l2_weights_tuple[1],
        l1_global_scales,
        l2_global_scales,
        cumulative_local_expert_recv_stats,
        sym_buffer,
        sym_buffer_ptrs,
        rank_idx,
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        activation,
        activation_alpha,
        activation_beta,
        num_tokens_for_block_m,
    )


def bf16_mega_moe(
    y,
    l1_weights,
    l2_weights,
    shared_l1_weights_opt,
    shared_l2_weights_opt,
    cumulative_local_expert_recv_stats,
    sym_buffer,
    sym_buffer_ptrs,
    rank_idx,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    activation,
    activation_clamp_opt,
    fast_math,
    activation_alpha=1.0,
    activation_beta=0.0,
    post_expert_norm_gamma_opt=None,
    post_expert_norm_eps=0.0,
    num_tokens_for_block_m=None,
):
    return bf16_mega_moe_ext(
        y, l1_weights, l2_weights, shared_l1_weights_opt, shared_l2_weights_opt,
        cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs, rank_idx,
        num_max_tokens_per_rank, num_experts, num_topk, activation, activation_clamp_opt, fast_math,
        activation_alpha, activation_beta, post_expert_norm_gamma_opt, post_expert_norm_eps, 'native',
        num_tokens_for_block_m,
    )


def bf16_mega_moe_ext(
    y,
    l1_weights,
    l2_weights,
    shared_l1_weights_opt,
    shared_l2_weights_opt,
    cumulative_local_expert_recv_stats,
    sym_buffer,
    sym_buffer_ptrs,
    rank_idx,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    activation,
    activation_clamp_opt,
    fast_math,
    activation_alpha=1.0,
    activation_beta=0.0,
    post_expert_norm_gamma_opt=None,
    post_expert_norm_eps=0.0,
    weight_layout='native',
    num_tokens_for_block_m=None,
):
    """Fork BF16 kernel (``sm100_bf16_mega_moe_ext``): the post-expert norm and TRT-LLM weights."""
    return _torch_ops.bf16_mega_moe_ext(
        y,
        l1_weights,
        l2_weights,
        shared_l1_weights_opt,
        shared_l2_weights_opt,
        cumulative_local_expert_recv_stats,
        sym_buffer,
        sym_buffer_ptrs,
        rank_idx,
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        activation,
        activation_clamp_opt,
        fast_math,
        activation_alpha,
        activation_beta,
        post_expert_norm_gamma_opt,
        post_expert_norm_eps,
        weight_layout,
        num_tokens_for_block_m,
    )


def bf16_mega_moe_trtllm(
    y,
    l1_weights,
    l2_weights,
    shared_l1_weights_opt,
    shared_l2_weights_opt,
    cumulative_local_expert_recv_stats,
    sym_buffer,
    sym_buffer_ptrs,
    rank_idx,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    activation,
    activation_clamp_opt,
    fast_math,
    activation_alpha,
    activation_beta,
    post_expert_norm_gamma_opt=None,
    post_expert_norm_eps=0.0,
    num_tokens_for_block_m=None,
):
    return bf16_mega_moe_ext(
        y, l1_weights, l2_weights, shared_l1_weights_opt, shared_l2_weights_opt,
        cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs, rank_idx,
        num_max_tokens_per_rank, num_experts, num_topk, activation, activation_clamp_opt, fast_math,
        activation_alpha, activation_beta, post_expert_norm_gamma_opt, post_expert_norm_eps, 'trtllm',
        num_tokens_for_block_m,
    )


def fp4_fp4_mega_moe(
    y,
    l1_weights_tuple,
    l2_weights_tuple,
    shared_l1_weights_opt,
    shared_l2_weights_opt,
    x_bf16_opt,
    cumulative_local_expert_recv_stats,
    sym_buffer,
    sym_buffer_ptrs,
    rank_idx,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    recipe,
    activation,
    activation_clamp_opt,
    fast_math,
    l1_alphas_opt,
    l2_alphas_opt,
    a2_scales_opt,
    post_expert_norm_gamma_opt,
    post_expert_norm_eps,
    weight_layout='native',
    num_tokens_for_block_m=None,
):
    """FP4 x FP4 on the NVFP4 kernel (``sm100_nvfp4_mega_moe``)."""
    return _torch_ops.fp4_fp4_mega_moe(
        y,
        l1_weights_tuple[0],
        l1_weights_tuple[1],
        l2_weights_tuple[0],
        l2_weights_tuple[1],
        shared_l1_weights_opt,
        shared_l2_weights_opt,
        x_bf16_opt,
        cumulative_local_expert_recv_stats,
        sym_buffer,
        sym_buffer_ptrs,
        rank_idx,
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        list(recipe),
        activation,
        activation_clamp_opt,
        fast_math,
        l1_alphas_opt,
        l2_alphas_opt,
        a2_scales_opt,
        post_expert_norm_gamma_opt,
        post_expert_norm_eps,
        weight_layout,
        num_tokens_for_block_m,
    )


def fp4_fp4_mega_moe_trtllm(
    y,
    l1_weights_tuple,
    l2_weights_tuple,
    shared_l1_weights_opt,
    shared_l2_weights_opt,
    x_bf16_opt,
    cumulative_local_expert_recv_stats,
    sym_buffer,
    sym_buffer_ptrs,
    rank_idx,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    recipe,
    activation,
    activation_clamp_opt,
    fast_math,
    l1_alphas_opt,
    l2_alphas_opt,
    a2_scales_opt,
    post_expert_norm_gamma_opt,
    post_expert_norm_eps,
    num_tokens_for_block_m=None,
):
    return fp4_fp4_mega_moe(
        y, l1_weights_tuple, l2_weights_tuple, shared_l1_weights_opt, shared_l2_weights_opt,
        x_bf16_opt, cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs, rank_idx,
        num_max_tokens_per_rank, num_experts, num_topk, recipe, activation, activation_clamp_opt,
        fast_math, l1_alphas_opt, l2_alphas_opt, a2_scales_opt, post_expert_norm_gamma_opt,
        post_expert_norm_eps, weight_layout='trtllm', num_tokens_for_block_m=num_tokens_for_block_m,
    )


use_deterministic_algorithms = _torch_ops.use_deterministic_algorithms
fp4_gemm_nt = fp8_fp4_gemm_nt
m_grouped_fp4_gemm_nt_contiguous = m_grouped_fp8_fp4_gemm_nt_contiguous
m_grouped_fp4_gemm_nt_masked = m_grouped_fp8_fp4_gemm_nt_masked


def bf16_mega_gate(
    x,
    weight,
    num_topk,
    use_shared_as_routed,
    num_shared_experts,
    routed_scaling_factor,
    ep_rank,
    scoring_func='sqrtsoftplus',
    mask=None,
    bias=None,
    image_bias=None,
    image_token_mask=None,
    fix_routing_mask=None,
    to_physical_map=None,
    logical_count=None,
    unmapped_topk_idx=None,
    force_random=None,
    out=None,
):
    if out is None:
        shape = (x.shape[0], num_topk + (num_shared_experts if use_shared_as_routed else 0))
        out = (
            torch.empty(shape, dtype=torch.int64, device=x.device),
            torch.empty(shape, dtype=torch.float32, device=x.device),
        )
    _torch_ops.bf16_mega_gate(
        x,
        weight,
        num_topk,
        use_shared_as_routed,
        num_shared_experts,
        routed_scaling_factor,
        ep_rank,
        scoring_func,
        mask,
        bias,
        image_bias,
        image_token_mask,
        fix_routing_mask,
        to_physical_map,
        logical_count,
        unmapped_topk_idx,
        force_random,
        *out,
    )
    return tuple(out)


def get_symm_buffer_size_for_mega_moe(
    num_ranks,
    num_experts,
    num_max_tokens_per_rank,
    num_topk,
    hidden,
    intermediate_hidden,
    mma_type,
    activation,
    num_shared_experts,
):
    """The buffer of the kernel the legacy names pick: SM90's layout, the NVFP4 kernel's for ``fp4xfp4``, and
    upstream's otherwise, with room for the post-expert norm partials of the fork BF16 kernel for ``bf16xbf16``."""
    args = (num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden)
    if _is_sm90():
        return get_symm_buffer_size_for_sm90_mega_moe(*args, mma_type, activation, num_shared_experts)
    if mma_type == 'fp4xfp4':
        num_bytes, slice_nvfp4_buffers = get_symm_buffer_size_for_fp4_fp4_mega_moe(*args, num_shared_experts)

        def slice_input_buffers(buffer):
            (x, x_sf, topk_idx, topk_weights, _, _, shared_l2_acts, _,
             l1_acts, l1_acts_sf, l2_acts, l2_acts_sf, _) = slice_nvfp4_buffers(buffer)
            return (x.view(torch.uint8), x_sf, topk_idx, topk_weights, None, None, shared_l2_acts, None,
                    l1_acts.view(torch.uint8), l1_acts_sf, l2_acts.view(torch.uint8), l2_acts_sf)
        return num_bytes, slice_input_buffers
    num_bytes, slice_input_buffers = get_symm_buffer_size_for_mega_moe_inference(
        *args, mma_type, activation, num_shared_experts)
    if mma_type == 'bf16xbf16':
        num_bytes += _torch_ops.get_symm_buffer_ext_bytes_for_bf16_mega_moe(num_max_tokens_per_rank, num_topk, hidden)
    return num_bytes, slice_input_buffers


get_symm_buffer_ext_bytes_for_bf16_mega_moe = _torch_ops.get_symm_buffer_ext_bytes_for_bf16_mega_moe
get_block_m_for_fp4_fp4_mega_moe = _torch_ops.get_block_m_for_fp4_fp4_mega_moe


def get_symm_buffer_size_for_nvfp4_mega_moe(
    num_ranks,
    num_experts,
    num_max_tokens_per_rank,
    num_topk,
    hidden,
    intermediate_hidden,
    num_shared_experts=0,
    shared_bf16=False,
):
    num_bytes, layout_info = _torch_ops.get_symm_buffer_size_for_nvfp4_mega_moe(
        num_ranks,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        num_shared_experts,
        shared_bf16,
    )

    def slice_input_buffers(buffer):
        return _torch_ops._slice_symm_buffer_for_nvfp4_mega_moe(buffer, layout_info)

    return num_bytes, slice_input_buffers


def get_symm_buffer_size_for_fp4_fp4_mega_moe(
    num_ranks,
    num_experts,
    num_max_tokens_per_rank,
    num_topk,
    hidden,
    intermediate_hidden,
    num_shared_experts=0,
):
    """The buffer of ``fp4_fp4_mega_moe``: the NVFP4 layout with BF16 shared experts and the post-expert norm partials."""
    num_bytes, layout_info = _torch_ops.get_symm_buffer_size_for_fp4_fp4_mega_moe(
        num_ranks,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        num_shared_experts,
    )

    def slice_input_buffers(buffer):
        return _torch_ops._slice_symm_buffer_for_nvfp4_mega_moe(buffer, layout_info)

    return num_bytes, slice_input_buffers


class Runtime:
    """Opaque compatibility type formerly returned by the pybind custom class."""


def get_jit() -> Runtime:
    """Initialize and return the opaque runtime handle kept by the legacy API."""
    _torch_ops._ensure_jit()
    return Runtime()


# GEMM epilogue classes for the `epilogue` argument, as `deep_gemm.epilogue.X`
# NOTES: `alpha` and the FP8 `(d, sfd)` output pair are the shorthand for `Alpha` and unclamped `FP8CastWithClamp`
epilogue = types.ModuleType(f'{__package__}.epilogue', 'GEMM epilogue classes')
epilogue.Identity = lambda: _EpilogueSpec(1)
epilogue.Alpha = lambda alpha: _EpilogueSpec(2, alpha=float(alpha))


def _fp8_cast_with_clamp(sfd, clamp_value=None, clamped_count=None):
    """Cast BF16-rounded GEMM output to FP8, optionally clamping before scaling.
    `clamped_count` is an optional single-element CUDA uint32 tensor; the kernel writes the total asynchronously
    when provided."""
    return _EpilogueSpec(3, alpha=None if clamp_value is None else float(clamp_value), sfd=sfd, aux=clamped_count)


epilogue.FP8CastWithClamp = _fp8_cast_with_clamp
# NOTES: the name before upstream's 26/11/26 release
epilogue.FP8Quantization = lambda sfd: _fp8_cast_with_clamp(sfd)
epilogue.BF16StochasticRounding = lambda: _EpilogueSpec(4)
epilogue.FP8StochasticRounding = lambda sfd: _EpilogueSpec(5, sfd=sfd)


# Memory homed in the GPU's locality domains, re-exported by `deep_gemm.locality_domain`
locality_domain = types.ModuleType(f'{__name__}.locality_domain', "Memory homed in the GPU's locality domains")
locality_domain.get_num_locality_domains = _torch_ops.locality_domain_get_num_locality_domains
locality_domain.get_granularity = _torch_ops.locality_domain_get_granularity
locality_domain.is_localization_available = _torch_ops.locality_domain_is_localization_available
locality_domain.empty = lambda sizes, dtype, domain_idx: _torch_ops.locality_domain_empty(list(sizes), dtype, domain_idx)
locality_domain.empty_per_domain = lambda sizes, dtype: _torch_ops.locality_domain_empty_per_domain(list(sizes), dtype)
locality_domain.is_localized = _torch_ops.locality_domain_is_localized
locality_domain.get_sm_locality_domains = _torch_ops.locality_domain_get_sm_locality_domains
locality_domain.get_balanced_sm_locality_domains = _torch_ops.locality_domain_get_balanced_sm_locality_domains
locality_domain.release_mlopart = _torch_ops.locality_domain_release_mlopart


# Experimental kernels without stability guarantees, as `deep_gemm.experimental.X`
# NOTES: the ops are registered as `experimental_X`; the wrappers keep the former pybind submodule's signatures
experimental = types.ModuleType(f'{__name__}.experimental', 'Experimental kernels without stability guarantees')


def _register_experimental_kernels():
    # FP8 GEMM with segmented A [M, S, 256] and prepacked per-32 UE8M0 scales.
    def fp8_gemm_nt_segmented_k256(a, b, d):
        a_tensor, sfa, b_tensor, sfb = _unpack_ab_pair(a, b)
        return _torch_ops.experimental_fp8_gemm_nt_segmented_k256(a_tensor, sfa, b_tensor, sfb, d)

    # torch: d = (F.silu(a @ b[:2816].T) * (a @ b[2816:].T)).bfloat16()
    def bf16_gemm_nt_with_swiglu_n5632_k1024(a, b, d):
        return _torch_ops.experimental_bf16_gemm_nt_with_swiglu_n5632_k1024(a, b, d)

    # torch: residual += a @ b.T (bf16); d = (residual.float() * rsqrt(residual.float().pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).bfloat16()
    def bf16_gemm_nt_with_add_norm_n1024_k2816(a, b, gamma, residual, d):
        return _torch_ops.experimental_bf16_gemm_nt_with_add_norm_n1024_k2816(a, b, gamma, residual, d)

    # torch: residual += a @ b.T + bias (bf16); d = (residual.float() * rsqrt(residual.float().pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).bfloat16()
    def bf16_gemm_nt_with_bias_add_norm_n1024_k1024(a, b, bias, gamma, residual, d):
        return _torch_ops.experimental_bf16_gemm_nt_with_bias_add_norm_n1024_k1024(a, b, bias, gamma, residual, d)

    def batched_bf16_newton_schulz(x, out, a, b, c):
        return _torch_ops.experimental_batched_bf16_newton_schulz(x, out, a, b, c)

    def v41f_qkv_lora(x, qkv_weight, q_b_weight, q_norm_weight, kv_norm_weight,
                      positions, cos_sin, slots, q, cache, eps):
        x_tensor, x_sf = x
        qkv_weight_tensor, qkv_weight_sf = qkv_weight
        q_b_weight_tensor, q_b_weight_sf = q_b_weight
        return _torch_ops.experimental_v41f_qkv_lora(
            x_tensor, x_sf, qkv_weight_tensor, qkv_weight_sf, q_b_weight_tensor, q_b_weight_sf,
            q_norm_weight, kv_norm_weight, positions, cos_sin, slots, q, cache, eps,
        )

    def v41f_wv_o_proj(x, wv_weight, o_weight, y):
        x_tensor, x_sf = x
        wv_weight_tensor, wv_weight_sf = wv_weight
        o_weight_tensor, o_weight_sf = o_weight
        return _torch_ops.experimental_v41f_wv_o_proj(
            x_tensor, x_sf, wv_weight_tensor, wv_weight_sf, o_weight_tensor, o_weight_sf, y,
        )

    for func in (fp8_gemm_nt_segmented_k256,
                 bf16_gemm_nt_with_swiglu_n5632_k1024,
                 bf16_gemm_nt_with_add_norm_n1024_k2816,
                 bf16_gemm_nt_with_bias_add_norm_n1024_k1024,
                 batched_bf16_newton_schulz,
                 v41f_qkv_lora, v41f_wv_o_proj):
        func.__module__, func.__qualname__ = experimental.__name__, func.__name__
        setattr(experimental, func.__name__, func)


_register_experimental_kernels()

_cpp_init = init


def init(library_root_path):
    _cpp_init(library_root_path, __package__)


# NOTES: registered so that `from ._C.locality_domain import ...` resolves as with the former pybind submodule,
#        named after this module so the import also resolves when the package is vendored under another name
sys.modules[locality_domain.__name__] = locality_domain
sys.modules[experimental.__name__] = experimental


_PUBLIC_API = [
    # Runtime and configuration
    'Runtime', 'get_jit', 'init', 'shutdown',
    'epilogue', 'locality_domain', 'experimental',
    'set_num_sms', 'get_num_sms',
    'set_tc_util', 'get_tc_util',
    'set_pdl', 'get_pdl',
    'use_deterministic_algorithms',
    'set_ignore_compile_dims',
    'set_block_size_multiple_of',
    'set_mk_alignment_for_contiguous_layout',
    'get_mk_alignment_for_contiguous_layout',
    'get_theoretical_mk_alignment_for_contiguous_layout',
    # cuBLASLt kernels
    'cublaslt_gemm_nt', 'cublaslt_gemm_nn',
    'cublaslt_gemm_tn', 'cublaslt_gemm_tt',
    'cublaslt_nvfp4_gemm_nt',
    'batched_syrk', 'batched_symm',
    # Mega kernels
    'mega_mhc',
    'get_token_alignment_for_mega_moe', 'get_token_alignment_for_mega_moe_inference',
    'get_block_m_for_mega_moe', 'get_block_m_for_mega_moe_inference',
    'get_symm_buffer_size_for_mega_moe', 'get_symm_buffer_size_for_mega_moe_inference',
    'fp8_fp4_mega_moe', 'fp8_fp4_mega_moe_inference',
    'bf16_mega_moe', 'bf16_mega_moe_inference', 'bf16_mega_moe_trtllm',
    'bf16_mega_moe_ext', 'get_symm_buffer_ext_bytes_for_bf16_mega_moe',
    'get_symm_buffer_size_for_sm90_mega_moe', 'sm90_fp8_fp4_mega_moe',
    'fp4_fp4_mega_moe', 'fp4_fp4_mega_moe_trtllm',
    'bf16_nvfp4_mega_moe',
    'get_token_alignment_for_nvfp4_mega_moe',
    'get_block_m_for_nvfp4_mega_moe',
    'get_symm_buffer_size_for_nvfp4_mega_moe',
    'get_symm_buffer_size_for_fp4_fp4_mega_moe', 'get_block_m_for_fp4_fp4_mega_moe',
    'nvfp4_mega_moe',
    'bf16_mega_gate',
    # FP8/FP4 GEMMs
    'fp8_fp4_gemm_nt', 'fp8_fp4_gemm_nn',
    'fp8_fp4_gemm_tn', 'fp8_fp4_gemm_tt',
    'fp8_gemm_nt', 'fp8_gemm_nn',
    'fp8_gemm_tn', 'fp8_gemm_tt',
    'fp4_gemm_nt',
    'm_grouped_fp8_fp4_gemm_nt_contiguous',
    'm_grouped_fp8_fp4_gemm_nn_contiguous',
    'm_grouped_fp8_fp4_gemm_nt_masked',
    'm_grouped_fp8_gemm_nt_contiguous',
    'm_grouped_fp8_gemm_nn_contiguous',
    'm_grouped_fp8_gemm_nt_masked',
    'm_grouped_fp4_gemm_nt_contiguous',
    'm_grouped_fp4_gemm_nt_masked',
    'k_grouped_fp8_gemm_tn_contiguous',
    'k_grouped_fp8_gemm_nt_contiguous',
    'k_grouped_fp4_gemm_nt_contiguous',
    # BF16 GEMMs
    'bf16_gemm_nt', 'bf16_gemm_nn',
    'bf16_gemm_tn', 'bf16_gemm_tt',
    'm_grouped_bf16_gemm_nt_contiguous',
    'm_grouped_bf16_gemm_nn_contiguous',
    'm_grouped_bf16_gemm_nt_masked',
    'k_grouped_bf16_gemm_tn_contiguous',
    # Einsum
    'einsum', 'fp8_einsum',
    # Attention
    'fp8_fp4_mqa_logits',
    'get_mqa_logits_metadata',
    'get_paged_mqa_logits_metadata',
    'get_sparse_mqa_logits_metadata',
    'get_paged_sparse_mqa_logits_metadata',
    'fp8_fp4_sparse_mqa_logits',
    'fp8_fp4_paged_sparse_mqa_logits',
    'fp8_fp4_paged_mqa_logits',
    # Hyperconnection
    'tf32_hc_prenorm_gemm',
    # Layout
    'transform_sf_into_required_layout',
    'get_tma_aligned_size',
    'get_mn_major_tma_aligned_tensor',
    'get_mn_major_tma_aligned_packed_ue8m0_tensor',
    'get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor',
]

__all__ = _PUBLIC_API
