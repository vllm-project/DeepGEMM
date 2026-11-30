"""Fork-only API checks of the legacy Mega MoE names (see `AI/mega-moe-fork.md`); runs on the CPU.

1. vLLM calls the legacy names and feature-detects some arguments with `inspect.signature` (e.g. Muse Spark checks
   `weight_layout` and `post_expert_norm_gamma`), so every legacy name keeps the parameters, order, kinds and defaults
   it had on `dev` (recorded below from `dev` c59885a; annotations may differ).
2. The legacy names pick the kernel: upstream's for plain calls, the fork BF16 kernel for the post-expert norm or
   TRT-LLM weights, and the SM90 kernel on SM90. Checked with the `_C` ops mocked, without launching kernels.

    python -I tests/test_mega_moe_api_compat.py
"""
import importlib
import inspect
import types
from unittest import mock

import torch

import deep_gemm

# `name[=default]` per parameter, `*name` for keyword-only parameters
EXPECTED_SIGNATURES = {
    'deep_gemm': {
        'SymmBuffer': ['group', 'num_experts', 'num_max_tokens_per_rank', 'num_topk', 'hidden', 'intermediate_hidden', 'num_shared_experts=0', "mma_type='fp8xfp4'", "activation='swiglu'", 'base=None'],
        'get_symm_buffer_for_mega_moe': ['group', 'num_experts', 'num_max_tokens_per_rank', 'num_topk', 'hidden', 'intermediate_hidden', 'num_shared_experts=0', 'use_fp8_dispatch=None', "mma_type='fp8xfp4'", "activation='swiglu'", 'base=None'],
        'get_block_m_for_mega_moe': ['num_ranks', 'num_experts', 'num_max_tokens_per_rank', 'num_tokens', 'num_topk', 'mma_type'],
        'transform_weights_for_mega_moe': ['l1_weights', 'l2_weights', "activation='swiglu'", 'arch_major=None'],
        'fp8_fp4_mega_moe': ['y', 'l1_weights', 'l2_weights', 'sym_buffer', 'shared_l1_weights=None', 'shared_l2_weights=None', 'cumulative_local_expert_recv_stats=None', 'recipe=None', "activation='swiglu'", 'activation_clamp=None', 'fast_math=True', 'rms_weights=None', 'rms_eps=None', 'activation_alpha=1.0', 'activation_beta=0.0', 'num_tokens_for_block_m=None'],
        'bf16_mega_moe': ['y', 'l1_weights', 'l2_weights', 'sym_buffer', 'shared_l1_weights=None', 'shared_l2_weights=None', 'cumulative_local_expert_recv_stats=None', "activation='swiglu'", 'activation_clamp=None', 'fast_math=True', 'activation_alpha=1.0', 'activation_beta=0.0', 'post_expert_norm_gamma=None', 'post_expert_norm_eps=0.0', "weight_layout='native'"],
        'fp4_fp4_mega_moe': ['y', 'l1_weights', 'l2_weights', 'sym_buffer', 'shared_l1_weights=None', 'shared_l2_weights=None', 'x_bf16=None', 'cumulative_local_expert_recv_stats=None', 'recipe=(1, 1, 16)', "activation='swiglu'", 'activation_clamp=None', 'fast_math=True', 'l1_alphas=None', 'l2_alphas=None', 'a2_scales=None', 'post_expert_norm_gamma=None', 'post_expert_norm_eps=0.0', "weight_layout='native'"],
        'nvfp4_mega_moe': ['y', 'l1_weights', 'l2_weights', 'sym_buffer', 'shared_l1_weights=None', 'shared_l2_weights=None', 'cumulative_local_expert_recv_stats=None', 'activation_clamp=None', 'fast_math=True', 'activation_alpha=1.0', 'activation_beta=0.0', 'l1_alpha=None', 'l2_alpha=None', 'l2_activation_scale=1.0', 'use_x_scales=False', "activation='swiglu'"],
        'NVFP4SymmBuffer': ['group', 'num_experts', 'num_max_tokens_per_rank', 'num_topk', 'hidden', 'intermediate_hidden', 'num_shared_experts=0', 'base=None', 'shared_dtype=torch.float8_e4m3fn'],
        'get_block_m_for_nvfp4_mega_moe': ['num_ranks', 'num_experts', 'num_max_tokens_per_rank', 'num_tokens', 'num_topk'],
    },
    'deep_gemm.mega': {
        'SymmBuffer': ['group', 'num_experts', 'num_max_tokens_per_rank', 'num_topk', 'hidden', 'intermediate_hidden', 'num_shared_experts=0', "mma_type='fp8xfp4'", "activation='swiglu'", 'base=None'],
        'get_symm_buffer_for_mega_moe': ['group', 'num_experts', 'num_max_tokens_per_rank', 'num_topk', 'hidden', 'intermediate_hidden', 'num_shared_experts=0', 'use_fp8_dispatch=None', "mma_type='fp8xfp4'", "activation='swiglu'", 'base=None'],
        'transform_weights_for_mega_moe': ['l1_weights', 'l2_weights', "activation='swiglu'", 'arch_major=None'],
        'fp8_fp4_mega_moe': ['y', 'l1_weights', 'l2_weights', 'sym_buffer', 'shared_l1_weights=None', 'shared_l2_weights=None', 'cumulative_local_expert_recv_stats=None', 'recipe=None', "activation='swiglu'", 'activation_clamp=None', 'fast_math=True', 'rms_weights=None', 'rms_eps=None', 'activation_alpha=1.0', 'activation_beta=0.0', 'num_tokens_for_block_m=None'],
        'bf16_mega_moe': ['y', 'l1_weights', 'l2_weights', 'sym_buffer', 'shared_l1_weights=None', 'shared_l2_weights=None', 'cumulative_local_expert_recv_stats=None', "activation='swiglu'", 'activation_clamp=None', 'fast_math=True', 'activation_alpha=1.0', 'activation_beta=0.0', 'post_expert_norm_gamma=None', 'post_expert_norm_eps=0.0', "weight_layout='native'"],
        'fp4_fp4_mega_moe': ['y', 'l1_weights', 'l2_weights', 'sym_buffer', 'shared_l1_weights=None', 'shared_l2_weights=None', 'x_bf16=None', 'cumulative_local_expert_recv_stats=None', 'recipe=(1, 1, 16)', "activation='swiglu'", 'activation_clamp=None', 'fast_math=True', 'l1_alphas=None', 'l2_alphas=None', 'a2_scales=None', 'post_expert_norm_gamma=None', 'post_expert_norm_eps=0.0', "weight_layout='native'"],
    },
    'deep_gemm.mega.nvfp4': {
        'NVFP4SymmBuffer': ['group', 'num_experts', 'num_max_tokens_per_rank', 'num_topk', 'hidden', 'intermediate_hidden', 'num_shared_experts=0', 'base=None', 'shared_dtype=torch.float8_e4m3fn'],
        'nvfp4_mega_moe': ['y', 'l1_weights', 'l2_weights', 'sym_buffer', 'shared_l1_weights=None', 'shared_l2_weights=None', 'cumulative_local_expert_recv_stats=None', 'activation_clamp=None', 'fast_math=True', 'activation_alpha=1.0', 'activation_beta=0.0', 'l1_alpha=None', 'l2_alpha=None', 'l2_activation_scale=1.0', 'use_x_scales=False', "activation='swiglu'"],
    },
    'deep_gemm._C': {
        'get_symm_buffer_size_for_mega_moe': ['num_ranks', 'num_experts', 'num_max_tokens_per_rank', 'num_topk', 'hidden', 'intermediate_hidden', 'mma_type', 'activation', 'num_shared_experts'],
        'get_symm_buffer_size_for_nvfp4_mega_moe': ['num_ranks', 'num_experts', 'num_max_tokens_per_rank', 'num_topk', 'hidden', 'intermediate_hidden', 'num_shared_experts=0', 'shared_bf16=False'],
        'get_token_alignment_for_mega_moe': [],
    },
}


def format_signature(obj):
    kinds = {inspect.Parameter.POSITIONAL_OR_KEYWORD: '', inspect.Parameter.KEYWORD_ONLY: '*',
             inspect.Parameter.VAR_POSITIONAL: '*args:', inspect.Parameter.VAR_KEYWORD: '**kwargs:'}
    return [kinds[p.kind] + p.name + ('' if p.default is inspect.Parameter.empty else f'={p.default!r}')
            for p in inspect.signature(obj).parameters.values()]


def test_signatures():
    for module_name, names in EXPECTED_SIGNATURES.items():
        module = importlib.import_module(module_name)
        for name, expected in names.items():
            actual = format_signature(getattr(module, name))
            assert actual == expected, f'{module_name}.{name}: {actual} != {expected}'
    print(f' > {sum(len(v) for v in EXPECTED_SIGNATURES.values())} signatures match dev')


def make_buffer(**kwargs):
    return types.SimpleNamespace(buffer=torch.empty(0), handle=types.SimpleNamespace(buffer_ptrs=[0]),
                                 group=types.SimpleNamespace(rank=lambda: 0), num_max_tokens_per_rank=1920,
                                 num_experts=8, num_topk=2, **kwargs)


def test_dispatch():
    ext = importlib.import_module('deep_gemm.mega_moe.ext')
    y, w, buf = torch.empty(1, 128), torch.empty(0), make_buffer()
    gamma = torch.empty(128)
    with mock.patch.object(deep_gemm._C, 'bf16_mega_moe_inference') as upstream, \
         mock.patch.object(deep_gemm._C, 'bf16_mega_moe_ext') as fork:
        # Every legacy BF16 call runs the fork BF16 kernel (dev's barrier-free dispatch), with or without its features
        deep_gemm.bf16_mega_moe(y, w, w, buf)
        deep_gemm.bf16_mega_moe(y, w, w, buf, post_expert_norm_gamma=gamma, post_expert_norm_eps=1e-6)
        deep_gemm.bf16_mega_moe(y, w, w, buf, weight_layout='trtllm')
        assert [c.args[-1] for c in fork.call_args_list] == ['native', 'native', 'trtllm']
        assert [c.args[-3] is gamma for c in fork.call_args_list] == [False, True, False]
        upstream.assert_not_called()
    with mock.patch.object(deep_gemm._C, 'fp8_fp4_mega_moe_inference') as upstream, \
         mock.patch.object(deep_gemm._C, 'sm90_fp8_fp4_mega_moe') as sm90, \
         mock.patch.object(ext, '_is_sm90', return_value=False):
        deep_gemm.fp8_fp4_mega_moe(y, (w, w), (w, w), buf, activation_alpha=1.5)
        upstream.assert_called_once()
        assert tuple(upstream.call_args.args[12]) == (1, 1, 32) and upstream.call_args.args[-2:] == (1.5, 0.0)
        sm90.assert_not_called()
    with mock.patch.object(deep_gemm._C, 'fp8_fp4_mega_moe_inference') as upstream, \
         mock.patch.object(deep_gemm._C, 'sm90_fp8_fp4_mega_moe') as sm90, \
         mock.patch.object(ext, '_is_sm90', return_value=True):
        deep_gemm.fp8_fp4_mega_moe(y, (w, w), (w, w), make_buffer(is_sm90_layout=True), num_tokens_for_block_m=64)
        sm90.assert_called_once()
        assert tuple(sm90.call_args.args[12]) == (1, 1, 128) and sm90.call_args.args[-1] == 64
        upstream.assert_not_called()
        # A buffer with the SM100 layout (e.g. from `get_symm_buffer_for_mega_moe_inference`) must not reach the SM90 kernel
        try:
            deep_gemm.fp8_fp4_mega_moe(y, (w, w), (w, w), buf)
        except AssertionError:
            pass
        else:
            raise AssertionError('The SM90 kernel accepted a buffer without the SM90 layout')
        sm90.assert_called_once()
    for name in ('bf16_mega_moe', 'fp4_fp4_mega_moe'):
        try:
            getattr(deep_gemm, name)(y, w, w, buf, weight_layout='other')
        except (ValueError, AssertionError):
            pass
        else:
            raise AssertionError(f'{name} accepted an unknown weight layout')
    print(' > Legacy names dispatch to the expected kernels')


if __name__ == '__main__':
    test_signatures()
    test_dispatch()
