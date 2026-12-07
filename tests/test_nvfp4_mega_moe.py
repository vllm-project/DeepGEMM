"""Numeric test of the NVFP4 kernel behind `nvfp4_mega_moe` and `fp4_fp4_mega_moe` (see `AI/mega-moe-fork.md`),
laid out as `test_mega_moe_inference.py`.

- `--mma-type nvfp4`: `nvfp4_mega_moe` on `NVFP4SymmBuffer`, with MXFP8 or BF16 shared experts, per-expert alphas, an
  L2 activation scale and per-token input scales.
- `--mma-type fp4xfp4`: `fp4_fp4_mega_moe` on `SymmBuffer(mma_type='fp4xfp4')`, with per-expert gate/up alphas,
  per-expert L2 input scales, BF16 shared experts, the post-expert norm and TRT-LLM weights prepared by FlashInfer.

Every rank checks its output against a PyTorch reference on the dequantized values: the experts of each rank run on
every rank's tokens, and the combine weights each BF16 expert output in FP32.
"""
import argparse
import random
import torch
import torch.distributed as dist
from typing import Tuple

import deep_gemm
from deep_gemm.utils import align, cast_back_from_fp8, ceil_div, per_token_cast_to_fp8
from deep_gemm.utils.nvfp4 import cast_back_from_nvfp4, per_token_cast_to_nvfp4
from deep_gemm.utils.dist import dist_print, init_dist, uneven_all_gather


def _to_shared_mega_moe_inference_sf_layout(sf: torch.Tensor, block_m: int, num_max_sf_tokens: int) -> torch.Tensor:
    num_tokens, packed_sf_k = sf.shape
    aligned_block_m = align(block_m, 128)
    num_m_blocks = (num_tokens + block_m - 1) // block_m
    result = torch.empty_strided(
        (num_max_sf_tokens, packed_sf_k),
        (1, num_max_sf_tokens),
        dtype=sf.dtype, device=sf.device)
    result.zero_()
    for block_idx in range(num_m_blocks):
        num_block_tokens = min(block_m, num_tokens - block_idx * block_m)
        for m_idx in range(num_block_tokens):
            transposed_m_idx = (m_idx // 128) * 128 + (m_idx % 32) * 4 + (m_idx % 128) // 32
            result[block_idx * aligned_block_m + transposed_m_idx].copy_(sf[block_idx * block_m + m_idx])
    return result


def _to_mn_major_sf(sf: torch.Tensor) -> torch.Tensor:
    return sf.transpose(-1, -2).contiguous().transpose(-1, -2)


def _cast_to_mxfp8(x: torch.Tensor) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    # E4M3 with per-32 UE8M0 exponents packed 4 per word, and the dequantized values
    x_fp8, x_sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    return (x_fp8, x_sf), cast_back_from_fp8(x_fp8, x_sf, gran_k=32, use_packed_ue8m0=True)


def _apply_activation(l1_y: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    # SwiGLU clamps the gate before SiLU, SwiGLU-step the SiLU output (with alpha 1 and beta 0)
    gate, up = l1_y.chunk(2, dim=-1)
    is_step = args.activation == 'swiglustep'
    if args.activation_clamp is not None:
        gate, up = gate if is_step else gate.clamp(max=args.activation_clamp), up.clamp(-args.activation_clamp, args.activation_clamp)
    gated = gate / (1 + torch.exp(-args.activation_alpha * gate))
    if is_step and args.activation_clamp is not None:
        gated = gated.clamp(max=args.activation_clamp)
    return gated * (up + args.activation_beta)


def _routed_expert(x: torch.Tensor, l1_weights: torch.Tensor, l2_weights: torch.Tensor,
                   l1_alphas: torch.Tensor, l2_input_scale: float, l2_alpha: float,
                   args: argparse.Namespace) -> torch.Tensor:
    # BF16 gate/up after their alphas, the activation requantized into NVFP4 with the L2 input scale, and a BF16 output
    # after the L2 alpha (which includes that scale)
    l1_y = x @ l1_weights.T
    l1_y = (l1_y * l1_alphas.repeat_interleave(l1_y.size(1) // 2)).bfloat16().float()
    l2_x = cast_back_from_nvfp4(*per_token_cast_to_nvfp4(_apply_activation(l1_y, args), l2_input_scale))
    return ((l2_x @ l2_weights.T) * l2_alpha).bfloat16()


def _shared_expert(x: torch.Tensor, l1_weights: torch.Tensor, l2_weights: torch.Tensor,
                   is_mxfp8: bool, args: argparse.Namespace) -> torch.Tensor:
    # BF16 gate/up, the activation requantized into MXFP8 or rounded to BF16, and a BF16 output
    l2_x = _apply_activation((x @ l1_weights.T).bfloat16().float(), args)
    l2_x = _cast_to_mxfp8(l2_x)[1] if is_mxfp8 else l2_x.bfloat16().float()
    return (l2_x @ l2_weights.T).bfloat16()


def _to_trtllm_fp4_weights(l1_weights: Tuple[torch.Tensor, torch.Tensor], l2_weights: Tuple[torch.Tensor, torch.Tensor],
                           hidden: int, intermediate_hidden: int):
    """FlashInfer's TRT-LLM MoE weight preparation (vLLM's `prepare_static_weights_for_trtllm_fp4_moe`), from packed
    E2M1 weights and packed E4M3 scales with L1 rows in `[gate; up]` order"""
    from flashinfer import nvfp4_block_scale_interleave
    from flashinfer.fused_moe.core import _maybe_get_cached_w3_w1_permute_indices, get_w2_permute_indices_with_cache
    (w1, w1_sf), (w2, w2_sf) = l1_weights, l2_weights
    num_experts = w1.size(0)
    # `[w1; w3]` -> `[w3; w1]`
    w1, w1_sf = (torch.cat(t.chunk(2, dim=-2)[::-1], dim=-2).contiguous() for t in (w1, w1_sf.contiguous()))
    w1, w2 = w1.view(torch.uint8), w2.view(torch.uint8)
    w1_sf = w1_sf.view(torch.uint8).view(num_experts, 2 * intermediate_hidden, hidden // 16)
    w2_sf = w2_sf.contiguous().view(torch.uint8).view(num_experts, hidden, intermediate_hidden // 16)
    cache = {}
    indices = (_maybe_get_cached_w3_w1_permute_indices(cache, w1[0], 128, is_gated_act_gemm=True),
               _maybe_get_cached_w3_w1_permute_indices(cache, w1_sf[0], 128, num_elts_per_sf=16, is_gated_act_gemm=True),
               get_w2_permute_indices_with_cache(cache, w2[0], 128),
               get_w2_permute_indices_with_cache(cache, w2_sf[0], 128, num_elts_per_sf=16))
    out = [torch.empty_like(t) for t in (w1, w1_sf, w2, w2_sf)]
    for i in range(num_experts):
        out[0][i] = w1[i][indices[0]]
        out[1][i].view(-1).copy_(nvfp4_block_scale_interleave(w1_sf[i][indices[1]].contiguous()))
        out[2][i] = w2[i][indices[2]]
        out[3][i].view(-1).copy_(nvfp4_block_scale_interleave(w2_sf[i][indices[3]].contiguous()))
    return ((out[0].view(torch.int8), out[1].view(torch.int32).view(num_experts, 2 * intermediate_hidden, hidden // 64)),
            (out[2].view(torch.int8), out[3].view(torch.int32).view(num_experts, hidden, intermediate_hidden // 64)))


# noinspection PyUnboundLocalVariable,PyShadowingNames
def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    deep_gemm.use_deterministic_algorithms(True)
    torch.manual_seed(rank_idx)
    random.seed(rank_idx)

    # Settings
    is_nvfp4 = args.mma_type == 'nvfp4'
    num_max_tokens_per_rank = args.num_max_tokens_per_rank
    num_tokens = max(0, args.num_max_tokens_per_rank - random.randint(0, args.num_max_removed_tokens)) \
        if args.num_tokens == 0 else args.num_tokens
    if rank_idx == args.empty_rank:
        num_tokens = 0
    num_shared_experts = args.num_shared_experts
    num_experts, num_topk = args.num_experts, args.num_topk
    num_experts_per_rank = num_experts // num_ranks
    hidden, intermediate_hidden = args.hidden, args.intermediate_hidden
    shared_intermediate_hidden = intermediate_hidden * num_shared_experts
    assert num_tokens <= num_max_tokens_per_rank
    use_trtllm_weights = args.weight_layout == 'trtllm'
    is_mxfp8_shared = is_nvfp4 and args.shared_dtype == 'mxfp8'
    assert is_nvfp4 or not args.x_scales, 'Per-token input scales are `nvfp4_mega_moe` only'
    assert not is_nvfp4 or not (args.post_expert_norm or use_trtllm_weights), \
        'The post-expert norm and TRT-LLM weights are `fp4_fp4_mega_moe` only'
    assert is_nvfp4 or (args.activation == 'swiglu' and args.activation_alpha == 1.0 and args.activation_beta == 0.0), \
        '`fp4_fp4_mega_moe` runs SwiGLU without alpha and beta'
    assert args.activation == 'swiglu' or (num_shared_experts == 0 and args.activation_alpha == 1.0 and args.activation_beta == 0.0)
    assert not args.post_expert_norm or num_shared_experts == 0, 'The post-expert norm takes no shared experts'
    assert not use_trtllm_weights or (args.post_expert_norm and hidden % 256 == 0), \
        'TRT-LLM weights require the post-expert norm and hidden sizes divisible by 256'
    # The same gain on every rank, as a model weight
    post_expert_norm_gamma = 1.0 + 0.1 * torch.randn(
        (hidden, ), dtype=torch.float, device='cuda', generator=torch.Generator(device='cuda').manual_seed(0))
    post_expert_norm_eps = 1e-6

    # Allocate symmetric memory
    if is_nvfp4:
        buffer = deep_gemm.NVFP4SymmBuffer(
            group, num_experts,
            num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden,
            num_shared_experts=num_shared_experts,
            shared_dtype=torch.float8_e4m3fn if is_mxfp8_shared else torch.bfloat16)
    else:
        buffer = deep_gemm.get_symm_buffer_for_mega_moe(
            group, num_experts,
            num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden,
            num_shared_experts=num_shared_experts,
            mma_type='fp4xfp4')

    # With `--block-m-hint`, ranks choose one BLOCK_M from the mean tokens per rank. A launch keyed on this rank's tokens
    # (MXFP8 shared input SFs laid out by that BLOCK_M) must give the same output. With MXFP8 shared experts, a kernel
    # ignoring the hint would read the hinted SF layout with another BLOCK_M and fail the reference; other paths need
    # `DG_PRINT_CONFIGS=1` to show the config follows the hint
    num_tokens_for_block_m = None
    if args.block_m_hint:
        num_total_tokens = torch.tensor([num_tokens], device='cuda')
        dist.all_reduce(num_total_tokens, group=group)
        num_tokens_for_block_m = ceil_div(num_total_tokens.item(), num_ranks)
    get_block_m = (lambda n: deep_gemm.get_block_m_for_nvfp4_mega_moe(
        num_ranks, num_experts, buffer.num_max_tokens_per_rank, n, num_topk)) if is_nvfp4 else \
        (lambda n: deep_gemm.get_block_m_for_mega_moe(
            num_ranks, num_experts, buffer.num_max_tokens_per_rank, n, num_topk, 'fp4xfp4'))
    local_block_m = get_block_m(num_tokens)
    block_m = local_block_m if num_tokens_for_block_m is None else get_block_m(num_tokens_for_block_m)
    num_block_m_changes = torch.tensor([int(local_block_m != block_m)], device='cuda')
    dist.all_reduce(num_block_m_changes, group=group)
    assert not args.check_block_m_hint or num_block_m_changes.item() > 0, \
        '`--check-block-m-hint` needs shapes where the hint changes some rank\'s BLOCK_M'

    # Cast weights into packed E2M1 with per-16 E4M3 scales packed 4 per word: `((values, MN-major scales), dequantized)`
    def _cast_weights_to_nvfp4(bf16_weights: torch.Tensor) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        num_groups, n, k = bf16_weights.shape
        w = torch.empty((num_groups, n, k // 2), device='cuda', dtype=torch.int8)
        w_sf = torch.empty((num_groups, n, k // 64), device='cuda', dtype=torch.int32)
        w_dq = torch.empty((num_groups, n, k), device='cuda', dtype=torch.float)
        for i in range(num_groups):
            w[i], w_sf[i] = per_token_cast_to_nvfp4(bf16_weights[i])
            w_dq[i] = cast_back_from_nvfp4(w[i], w_sf[i])
        return (w, _to_mn_major_sf(w_sf)), w_dq

    # Create inputs
    # noinspection PyGlobalUndefined
    def create_inputs():
        global x, x_q, x_scales, ref_x, shared_x, shared_l1_x_sf, topk_idx, topk_weights
        global l1_weights, l2_weights, ref_l1_weights, ref_l2_weights, transformed_l1_weights, transformed_l2_weights
        global trtllm_l1_weights, trtllm_l2_weights, l1_alphas, l2_alphas, l2_input_scales, l2_activation_scale
        global ref_shared_weights, transformed_shared_l1_weights, transformed_shared_l2_weights
        global cumulative_local_expert_recv_stats_fused, initial_cumulative_local_expert_recv_stats_fused
        global local_shared_l1_x_sf
        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
        # Weights scaled to unit-variance outputs
        l1_weights, ref_l1_weights = _cast_weights_to_nvfp4(torch.randn(
            (num_experts_per_rank, intermediate_hidden * 2, hidden), dtype=torch.bfloat16, device='cuda') * hidden ** -0.5)
        l2_weights, ref_l2_weights = _cast_weights_to_nvfp4(torch.randn(
            (num_experts_per_rank, hidden, intermediate_hidden), dtype=torch.bfloat16, device='cuda') * intermediate_hidden ** -0.5)
        scores = torch.randn((num_tokens, num_experts), dtype=torch.float, device='cuda')
        topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
        cumulative_local_expert_recv_stats_fused = torch.randint(
            0, 100, (num_experts_per_rank, ), dtype=torch.int, device='cuda')
        initial_cumulative_local_expert_recv_stats_fused = cumulative_local_expert_recv_stats_fused.clone()
        if args.post_expert_norm:
            topk_weights = topk_weights.softmax(dim=-1)
        if args.masked_ratio > 0:
            rand_mask = torch.rand_like(topk_idx, dtype=torch.float)
            topk_idx.masked_fill_(rand_mask < args.masked_ratio, -1)
            topk_weights.masked_fill_(topk_idx < 0, 0)

        # Routed inputs: one tensor-wide scale, or one FP32 scale per token (rows over four decades)
        x_scales = None
        if args.x_scales:
            x = (x.float() * torch.logspace(-3, 1, num_tokens, device='cuda')[:, None]).bfloat16()
            x_scales = x.float().abs().amax(dim=-1).clamp_min(1e-12) / (6 * 448)
            x_q = per_token_cast_to_nvfp4(x.float() / x_scales[:, None])
            ref_x = cast_back_from_nvfp4(*x_q) * x_scales[:, None]
        else:
            x_q = per_token_cast_to_nvfp4(x)
            ref_x = cast_back_from_nvfp4(*x_q)

        # Per-expert L1 (gate, up) and L2 alphas; L2 input scales per expert (FP4 x FP4), or one (NVFP4)
        l1_alphas = torch.rand((num_experts_per_rank, 2), device='cuda') + 0.5 if args.alphas else \
            torch.ones((num_experts_per_rank, 2), device='cuda')
        if is_nvfp4:
            # `nvfp4_mega_moe` takes one L1 alpha for gate and up
            l1_alphas[:, 1] = l1_alphas[:, 0]
        l2_alphas = torch.rand(num_experts_per_rank, device='cuda') + 0.5 if args.alphas else \
            torch.ones(num_experts_per_rank, device='cuda')
        l2_activation_scale = 0.5 if is_nvfp4 and args.l2_input_scales else 1.0
        l2_input_scales = torch.rand(num_experts_per_rank, device='cuda') * 0.5 + 0.25 if args.l2_input_scales and not is_nvfp4 else \
            torch.full((num_experts_per_rank, ), l2_activation_scale, device='cuda')

        transformed_l1_weights, transformed_l2_weights = deep_gemm.transform_weights_for_mega_moe(l1_weights, l2_weights)
        if use_trtllm_weights:
            trtllm_l1_weights, trtllm_l2_weights = _to_trtllm_fp4_weights(l1_weights, l2_weights, hidden, intermediate_hidden)

        # Shared experts: MXFP8 from the buffer's own input views, or BF16 (`x_bf16` for FP4 x FP4)
        if num_shared_experts > 0:
            shared_weights = [torch.randn((n, k), dtype=torch.bfloat16, device='cuda') * k ** -0.5 for n, k in (
                (shared_intermediate_hidden * 2, hidden), (hidden, shared_intermediate_hidden))]
            if is_mxfp8_shared:
                (shared_x, shared_x_sf), ref_shared_x = _cast_to_mxfp8(x)
                shared_l1_x_sf = _to_shared_mega_moe_inference_sf_layout(shared_x_sf, block_m, buffer.shared_l1_acts_sf.shape[0])
                local_shared_l1_x_sf = shared_l1_x_sf if local_block_m == block_m else \
                    _to_shared_mega_moe_inference_sf_layout(shared_x_sf, local_block_m, buffer.shared_l1_acts_sf.shape[0])
                shared_weights = [_cast_to_mxfp8(w) for w in shared_weights]
                ref_shared_weights = [dq for _, dq in shared_weights]
                shared_weights = [(w, _to_mn_major_sf(w_sf)) for (w, w_sf), _ in shared_weights]
            else:
                shared_x = ref_shared_x = x
                ref_shared_weights = [w.float() for w in shared_weights]
            ref_shared_weights = (ref_shared_x.float(), *ref_shared_weights)
            transformed_shared_l1_weights, transformed_shared_l2_weights = \
                deep_gemm.transform_weights_for_mega_moe(*shared_weights)
        else:
            ref_shared_weights = transformed_shared_l1_weights = transformed_shared_l2_weights = None

    # Run fused mega MoE
    # NOTES: copy x into buffer before each call because debug mode zeros the entire buffer
    def copy_inputs_to_buffer(with_block_m_hint: bool):
        buffer.x[:num_tokens].copy_(x_q[0].view(buffer.x.dtype))
        buffer.x_sf[:num_tokens].copy_(x_q[1])
        if x_scales is not None:
            buffer.x_scales[:num_tokens].copy_(x_scales)
        if is_nvfp4 and num_shared_experts > 0:
            buffer.shared_l1_acts[:num_tokens].copy_(shared_x)
            if is_mxfp8_shared:
                buffer.shared_l1_acts_sf.copy_(shared_l1_x_sf if with_block_m_hint else local_shared_l1_x_sf)
        buffer.topk_idx[:num_tokens].copy_(topk_idx)
        buffer.topk_weights[:num_tokens].copy_(topk_weights)

    def run_fused(weight_layout: str = args.weight_layout, with_block_m_hint: bool = True):
        cumulative_local_expert_recv_stats_fused.copy_(initial_cumulative_local_expert_recv_stats_fused)
        copy_inputs_to_buffer(with_block_m_hint)

        y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
        is_trtllm = weight_layout == 'trtllm'
        kernel_kwargs = dict(
            y=y,
            l1_weights=trtllm_l1_weights if is_trtllm else transformed_l1_weights,
            l2_weights=trtllm_l2_weights if is_trtllm else transformed_l2_weights,
            sym_buffer=buffer,
            shared_l1_weights=transformed_shared_l1_weights,
            shared_l2_weights=transformed_shared_l2_weights,
            cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats_fused,
            activation=args.activation,
            activation_clamp=args.activation_clamp,
            fast_math=bool(args.fast_math))
        if num_tokens_for_block_m is not None and with_block_m_hint:
            kernel_kwargs.update(num_tokens_for_block_m=num_tokens_for_block_m)
        if is_nvfp4:
            # The caller folds the L2 activation scale into the L2 alphas
            kernel_kwargs.update(
                activation_alpha=args.activation_alpha, activation_beta=args.activation_beta,
                l1_alpha=l1_alphas[:, 0].contiguous(), l2_alpha=l2_alphas * l2_activation_scale,
                l2_activation_scale=l2_activation_scale, use_x_scales=bool(args.x_scales))
        else:
            # The kernel folds the L2 input scales into the L2 alphas
            kernel_kwargs.update(
                x_bf16=x if num_shared_experts > 0 else None,
                l1_alphas=l1_alphas, l2_alphas=l2_alphas,
                a2_scales=l2_input_scales if args.l2_input_scales else None,
                post_expert_norm_gamma=post_expert_norm_gamma if args.post_expert_norm else None,
                post_expert_norm_eps=post_expert_norm_eps, weight_layout=weight_layout)
        (deep_gemm.nvfp4_mega_moe if is_nvfp4 else deep_gemm.fp4_fp4_mega_moe)(**kernel_kwargs)
        return y, cumulative_local_expert_recv_stats_fused

    # PyTorch reference
    def run_reference():
        # Every rank's tokens, and the outputs of this rank's experts on them: the other slots stay zero, so an
        # all-reduce gathers each (token, slot) output exactly
        num_tokens_per_rank = uneven_all_gather(torch.tensor([num_tokens], device='cuda'), group=group).tolist()
        begin = sum(num_tokens_per_rank[:rank_idx])
        all_x = uneven_all_gather(ref_x, group=group)
        all_topk_idx = uneven_all_gather(topk_idx, group=group)
        slot_y = torch.zeros((all_topk_idx.size(0), num_topk, hidden), dtype=torch.bfloat16, device='cuda')
        for i in range(num_experts_per_rank):
            tokens, slots = torch.where(all_topk_idx == rank_idx * num_experts_per_rank + i)
            if tokens.numel() > 0:
                slot_y[tokens, slots] = _routed_expert(
                    all_x[tokens], ref_l1_weights[i], ref_l2_weights[i], l1_alphas[i],
                    l2_input_scales[i].item(), (l2_alphas[i] * l2_input_scales[i]).item(), args)
        dist.all_reduce(slot_y, group=group)
        slot_y = slot_y[begin:begin + num_tokens].float()

        # The combine weights each expert output (normalized first with the post-expert norm) in FP32
        if args.post_expert_norm:
            scaled = slot_y * post_expert_norm_gamma
            slot_y = scaled * torch.rsqrt(scaled.square().mean(dim=-1, keepdim=True) + post_expert_norm_eps)
        y = (slot_y * topk_weights[..., None]).sum(dim=1)
        if num_shared_experts > 0:
            y += _shared_expert(*ref_shared_weights, is_mxfp8_shared, args).float()

        # Tokens received by each local expert
        local_topk_idx = all_topk_idx - rank_idx * num_experts_per_rank
        num_recv_tokens_per_expert = torch.bincount(
            local_topk_idx[(local_topk_idx >= 0) & (local_topk_idx < num_experts_per_rank)], minlength=num_experts_per_rank)
        return y.bfloat16(), num_recv_tokens_per_expert.int()

    dist_print('Config:', once_in_node=True)
    dist_print(f' > MMA: {args.mma_type} ({"nvfp4_mega_moe" if is_nvfp4 else "fp4_fp4_mega_moe"})', once_in_node=True)
    dist_print(f' > Activation: type={args.activation}, limit={args.activation_clamp}, '
               f'alpha={args.activation_alpha}, beta={args.activation_beta}', once_in_node=True)
    dist_print(f' > Alphas: {bool(args.alphas)}, L2 input scales: {bool(args.l2_input_scales)}, '
               f'per-token input scales: {bool(args.x_scales)}', once_in_node=True)
    dist_print(f' > Post-expert norm: {bool(args.post_expert_norm)}, weight layout: {args.weight_layout}', once_in_node=True)
    dist_print(f' > Tokens: {num_tokens}/{num_max_tokens_per_rank}', once_in_node=True)
    if num_tokens_for_block_m is not None:
        dist_print(f' > BLOCK_M: {block_m} for the mean of {num_tokens_for_block_m} tokens per rank '
                   f'({num_block_m_changes.item()} rank(s) differ from their own count)', once_in_node=True)
    dist_print(f' > Hidden: {hidden}', once_in_node=True)
    dist_print(f' > Intermediate: {intermediate_hidden}', once_in_node=True)
    dist_print(f' > Shared experts: {num_shared_experts} ({"MXFP8" if is_mxfp8_shared else "BF16"})', once_in_node=True)
    dist_print(f' > Experts: {num_topk}/{num_experts}', once_in_node=True)
    dist_print(f' > Buffer: {buffer.buffer.nbytes / 2 ** 30:.3f} GiB', once_in_node=True)
    dist_print(once_in_node=True)

    # Check correctness
    num_correctness_tests = 1 if args.num_correctness_tests is None else args.num_correctness_tests
    dist_print('Running correctness tests:', once_in_node=True)
    for i in range(num_correctness_tests):
        create_inputs()
        fused_y, fused_stats = (t.clone() for t in run_fused())
        assert torch.equal(run_fused()[0], fused_y), 'Relaunch is not bit-identical'
        if use_trtllm_weights:
            assert torch.equal(run_fused('native')[0], fused_y), 'TRT-LLM weights differ from native weights'
        if num_tokens_for_block_m is not None:
            assert torch.equal(run_fused(with_block_m_hint=False)[0], fused_y), 'The BLOCK_M hint changes the output'
        ref_y, num_recv_tokens_per_expert = run_reference()
        assert torch.equal(fused_stats, initial_cumulative_local_expert_recv_stats_fused + num_recv_tokens_per_expert)
        assert torch.isfinite(fused_y).all()
        error = ((fused_y.float() - ref_y.float()).norm() / ref_y.float().norm().clamp_min(1e-12)).item()
        # The smallest rows would be invisible in the tensor-wide error
        max_row_error = max(((fused_y.float() - ref_y.float()).norm(dim=-1) /
                             ref_y.float().norm(dim=-1).clamp_min(1e-12)).tolist(), default=0)
        dist_print(f' > Accuracy (rank {rank_idx}): relative L2 error={error:.3e}, max row error={max_row_error:.3e}')
        assert error < 5e-3 and max_row_error < 2e-2, f'relative L2 error={error}, max row error={max_row_error}'
        if (i + 1) % 100 == 0 or i == num_correctness_tests - 1:
            dist_print(f' > Correctness test #{i + 1}/{num_correctness_tests} passed', once_in_node=True)
    if args.check_block_m_hint:
        # The hinted launch under CUDA graph replay, while the same token changes destination rank
        original = topk_idx.clone()
        shift = num_experts_per_rank if num_ranks > 1 else 1
        rotated = torch.where(original >= 0, (original + shift) % num_experts, original)
        inputs = (original, rotated)
        eager = []
        for routes in inputs:
            topk_idx.copy_(routes)
            eager.append(run_fused()[0].clone())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual, _ = run_fused()
        for i in range(4):
            topk_idx.copy_(inputs[i % 2])
            graph.replay()
            assert torch.equal(actual, eager[i % 2]), f'CUDA graph replay {i} differs from eager'
        dist_print('CUDA graph replay with changing expert IDs passed', once_in_node=True)
    dist_print(once_in_node=True)

    # Exit
    dist.barrier()
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test the NVFP4 Mega MoE kernel')

    # Resource settings
    parser.add_argument('--num-processes', type=int, default=8, help='Number of processes to spawn (default: 8)')

    # Model settings
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=8192, help='Number of maximum tokens per rank')
    parser.add_argument('--num-tokens', type=int, default=0, help='Number of tokens per rank (follow max minus removed if 0)')
    parser.add_argument('--num-max-removed-tokens', type=int, default=0, help='Maximum number of tokens to remove')
    parser.add_argument('--empty-rank', type=int, default=-1, help='Give this rank no tokens')
    parser.add_argument('--block-m-hint', type=int, default=1, choices=(0, 1),
                        help='Pass the mean tokens per rank as `num_tokens_for_block_m` and compare against a launch '
                             'without it (0 or 1, default: 1)')
    parser.add_argument('--check-block-m-hint', action='store_true',
                        help='Require the hint to change some rank\'s BLOCK_M, and replay the hinted launch in a CUDA graph')
    parser.add_argument('--hidden', type=int, default=6144, help='Hidden size')
    parser.add_argument('--intermediate-hidden', type=int, default=2048, help='Intermediate hidden size')
    parser.add_argument('--num-shared-experts', type=int, default=0, help='Number of shared experts (use 0 to disable)')
    parser.add_argument('--shared-dtype', type=str, default='mxfp8', choices=('mxfp8', 'bf16'),
                        help='NVFP4: shared expert inputs and weights (FP4 x FP4: always BF16)')
    parser.add_argument('--activation', type=str, default='swiglu', choices=('swiglu', 'swiglustep'),
                        help='Activation: SwiGLU, or SwiGLU with the clamp after SiLU (NVFP4)')
    parser.add_argument('--activation-clamp', type=float, default=10, help='Clamp value for activation')
    parser.add_argument('--activation-alpha', type=float, default=1.0, help='NVFP4 SwiGLU: gate * sigmoid(alpha * gate)')
    parser.add_argument('--activation-beta', type=float, default=0.0, help='NVFP4 SwiGLU: (up + beta)')
    parser.add_argument('--num-experts', type=int, default=256, help='Number of experts')
    parser.add_argument('--num-topk', type=int, default=8, help='Number of expert selections')
    parser.add_argument('--masked-ratio', type=float, default=0.0, help='Mask some expert selections')
    parser.add_argument('--fast-math', type=int, default=1, help='Enable fast math (0 or 1, default: 1)')
    parser.add_argument('--mma-type', type=str, default='nvfp4', choices=('nvfp4', 'fp4xfp4'),
                        help='`nvfp4_mega_moe` or `fp4_fp4_mega_moe`')
    parser.add_argument('--alphas', type=int, default=0, choices=(0, 1), help='Random per-expert L1 and L2 alphas (0 or 1)')
    parser.add_argument('--l2-input-scales', type=int, default=0, choices=(0, 1),
                        help='Quantize the L2 input with a scale: one (NVFP4) or one per expert (FP4 x FP4) (0 or 1)')
    parser.add_argument('--x-scales', type=int, default=0, choices=(0, 1), help='NVFP4: per-token FP32 input scales (0 or 1)')
    parser.add_argument('--post-expert-norm', type=int, default=0, choices=(0, 1),
                        help='FP4 x FP4: RMS-normalize every expert output before the top-k reduction (0 or 1)')
    parser.add_argument('--weight-layout', type=str, default='native', choices=('native', 'trtllm'),
                        help='FP4 x FP4: weights as `transform_weights_for_mega_moe` or TensorRT-LLM (via FlashInfer) leaves them')

    # Test settings
    parser.add_argument('--num-correctness-tests', type=int, default=None, help='Pressure test')
    parser.add_argument('--local-rank-idx', type=int, default=None, help='Run as single process with this local rank')
    args = parser.parse_args()

    if args.local_rank_idx is not None:
        # Single-process mode: each process is launched separately
        test(args.local_rank_idx, args.num_processes, args)
    else:
        # Launch tests
        num_processes = args.num_processes
        torch.multiprocessing.spawn(test, args=(num_processes, args), nprocs=num_processes)
