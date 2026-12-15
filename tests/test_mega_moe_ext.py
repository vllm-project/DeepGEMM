"""Numeric test of the legacy Mega MoE names (see `AI/mega-moe-fork.md`), laid out as `test_mega_moe_inference.py`.

The legacy names run FP8 on upstream's SM100 kernels or the SM90 kernel, and BF16 on the fork BF16 kernel (with the
post-expert norm and TRT-LLM weights). Every rank checks its output against a PyTorch reference with the kernel's
roundings: the experts of each rank run on every rank's tokens, and the combine sums the shared expert, then the
top-k slots in order, in FP32.
"""
import argparse
import random
import torch
import torch.distributed as dist
from typing import Tuple

import deep_gemm
from deep_gemm.utils import align, ceil_div, per_block_cast_to_fp8, per_token_cast_to_fp4, per_token_cast_to_fp8, cast_back_from_fp4
from deep_gemm.utils.dist import dist_print, init_dist, uneven_all_gather
from deep_gemm.testing import calc_diff, get_arch_major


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


def _copy_fp8_sf(dst: torch.Tensor, src: torch.Tensor, num_tokens: int) -> None:
    if num_tokens == 0:
        return
    if dst.shape == src.shape:
        dst.copy_(src)
        return
    dst[:num_tokens].copy_(src)
    if num_tokens < dst.shape[0]:
        dst[num_tokens:].copy_(src[-1:].expand(dst.shape[0] - num_tokens, -1))


def _rms_norm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    num_tokens, hidden = x.shape
    # Match the combine layout selected by the FP8/FP4 heuristic with eight epilogue warps.
    num_chunks = 1 if hidden <= 4096 else 2
    x = x.float()
    values = x.reshape(num_tokens, num_chunks, hidden // (num_chunks * 256), 32, 4, 2)
    sum_sq = torch.zeros_like(values[:, :, 0])
    for value in values.unbind(2):
        sum_sq = torch.addcmul(sum_sq, value, value)
    sum_sq = (sum_sq[..., 0, :] + sum_sq[..., 1, :]) + (sum_sq[..., 2, :] + sum_sq[..., 3, :])
    sum_sq = sum_sq[..., 0] + sum_sq[..., 1]
    # Reproduce lane 0 of the XOR warp reduction, then combine the chunks.
    for offset in (16, 8, 4, 2, 1):
        sum_sq = sum_sq[..., :offset] + sum_sq[..., offset:]
    sum_sq = sum_sq[:, :, 0]
    sum_sq = sum_sq[:, 0] if num_chunks == 1 else sum_sq[:, 0] + sum_sq[:, 1]
    # Match the FP32 reciprocal and fused multiply-add used before CUDA rsqrtf.
    inv_rms = torch.rsqrt(torch.addcmul(torch.full_like(sum_sq, eps), sum_sq, torch.full_like(sum_sq, 1.0 / hidden)))
    return (x * inv_rms[:, None] * weight.float()).to(weight.dtype)


def _to_mn_major_sf(sf: torch.Tensor) -> torch.Tensor:
    # MN-major and TMA-aligned, group-contiguous for 3D
    *num_groups, mn, packed_sf_k = sf.shape
    sf_tma = torch.empty((*num_groups, packed_sf_k, align(mn, 4)), dtype=sf.dtype, device=sf.device)[..., :mn]
    sf_tma.copy_(sf.transpose(-1, -2))
    return sf_tma.transpose(-1, -2)


def _exp2(exps: torch.Tensor) -> torch.Tensor:
    # Exact `2 ** (e - 127)` from the exponent bits (e in [1, 254])
    return (exps.int() << 23).view(torch.float)


def _emu_weights(w: torch.Tensor, exps: torch.Tensor, gran_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    # MMA operand and per-(row, `gran_k`) promotion scale of weights with per-32 UE8M0 exponents,
    # or of FP8 weights with FP32 scales per 128x128 block (`exps` is then float32 `[n / 128, k / 128]`)
    if exps.dtype == torch.float:
        return w.float(), exps.repeat_interleave(128, dim=0)
    n, num_sf = exps.shape
    exps = exps.int().view(n, -1, gran_k // 32)
    if w.dtype == torch.int8:
        # FP4 fold: base `max(e) - 6` per row over nonzero groups (zero scale below 7), one RN cast to E4M3
        is_nonzero = ((w.view(torch.uint8) & 0x77).view(n, -1, gran_k // 32, 16).amax(dim=-1) != 0)
        exps = torch.where(is_nonzero, exps, 0)
        max_exps = exps.amax(dim=(1, 2), keepdim=True)
        exps = torch.where(is_nonzero, exps, max_exps).clamp(min=6)
        base = torch.where(max_exps < 7, 0, max_exps - 6).repeat(1, exps.size(1), 1)
        w = cast_back_from_fp4(w, _exp2((exps - base).view(n, num_sf) + 127), gran_k=32).to(torch.float8_e4m3fn)
    else:
        # FP8: the stored values, with the per-32 exponents of a block all equal
        base = exps[:, :, :1]
    return w.float(), _exp2(base).view(n, -1)


def _emu_gemm(a: torch.Tensor, sa: torch.Tensor, b: torch.Tensor, sb: torch.Tensor, gran_k: int) -> torch.Tensor:
    # Each `gran_k` block accumulates unscaled, then promotes as `out += accum * (sa * sb)` in block order
    out = torch.zeros((a.size(0), b.size(0)), dtype=torch.float, device=a.device)
    for i in range(sa.size(1)):
        k = slice(i * gran_k, (i + 1) * gran_k)
        out += (a[:, k] @ b[:, k].T) * (sa[:, i:i + 1] * sb[:, i])
    return out


def _apply_activation(l1_y: torch.Tensor, weights: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    if args.activation == 'relu2':
        return l1_y.relu().square().bfloat16().float() * weights[:, None]
    # SwiGLU clamps the gate before SiLU, SwiGLU-step the SiLU output (with alpha 1 and beta 0)
    # SiTU is `alpha * tanh(gate / alpha) * sigmoid(gate) * up`, with `up` as `beta * tanh(up / beta)` if beta > 0, no clamp
    gate, up = l1_y.chunk(2, dim=-1)
    if args.activation == 'situ':
        gated = torch.tanh(gate / args.activation_alpha) * args.activation_alpha * torch.sigmoid(gate)
        if args.activation_beta > 0:
            up = torch.tanh(up / args.activation_beta) * args.activation_beta
        return gated * up * weights[:, None]
    is_step = args.activation == 'swiglustep'
    if args.activation_clamp is not None:
        gate, up = gate if is_step else gate.clamp(max=args.activation_clamp), up.clamp(-args.activation_clamp, args.activation_clamp)
    gated = gate / (1 + torch.exp(-args.activation_alpha * gate))
    if is_step and args.activation_clamp is not None:
        gated = gated.clamp(max=args.activation_clamp)
    return gated * (up + args.activation_beta) * weights[:, None]


def _fp8_expert(x: torch.Tensor, sx: torch.Tensor, l1_weights: Tuple, l2_weights: Tuple, weights: torch.Tensor,
                gran_k: int, args: argparse.Namespace) -> torch.Tensor:
    # BF16 gate/up and BF16 output rounding, and per-`gran_k` L2 requantization (FP32 scales on SM90)
    l1_y = _emu_gemm(x.float(), sx, *_emu_weights(*l1_weights, gran_k), gran_k)
    l2_x, l2_sx = per_token_cast_to_fp8(
        _apply_activation(l1_y.bfloat16().float(), weights, args), use_ue8m0=gran_k != 128, gran_k=gran_k)
    return _emu_gemm(l2_x.float(), l2_sx, *_emu_weights(*l2_weights, gran_k), gran_k).bfloat16()


def _bf16_expert(x: torch.Tensor, l1_weights: torch.Tensor, l2_weights: torch.Tensor, weights: torch.Tensor,
                 args: argparse.Namespace) -> torch.Tensor:
    # BF16 gate/up, BF16 weighted L2 input and BF16 output rounding
    l1_y = (x.float() @ l1_weights.float().T).bfloat16().float()
    l2_x = _apply_activation(l1_y, weights, args).bfloat16()
    return (l2_x.float() @ l2_weights.float().T).bfloat16()


def _calc_token_diff(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # `calc_diff` per token, zero in both counts as equal
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum(dim=-1)
    return 1 - torch.where(denominator == 0, 1, 2 * (x * y).sum(dim=-1) / denominator)


# TensorRT-LLM row shuffle for an epilogue tile of 128 rows (32-row blocks)
_SHUFFLE_BLOCK_32_ROW_MAP = [0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27,
                             4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31]


def _to_trtllm_block_layout(weights: torch.Tensor, is_l1: bool) -> torch.Tensor:
    # TensorRT-LLM's BF16 MoE weight preparation: `[E, N, K]` with rows permuted, viewed as BlockMajorK
    # `[E, K / 64, N, 64]`; L1 interleaves gate and up, then puts up first
    num_experts, n, k = weights.shape
    old_rows = torch.arange(n)
    indices = torch.empty(n, dtype=torch.long)
    indices[old_rows // 32 * 32 + torch.tensor(_SHUFFLE_BLOCK_32_ROW_MAP)[old_rows % 32]] = old_rows
    if is_l1:
        gated = torch.empty(n, dtype=torch.long)
        gated[0::2] = torch.arange(n // 2)
        gated[1::2] = torch.arange(n // 2, n)
        indices = (gated[indices] + n // 2) % n
    permuted = weights[:, indices.to(weights.device)]
    return permuted.view(num_experts, n, k // 64, 64).permute(0, 2, 1, 3).contiguous()


def _to_trtllm_mxfp4_layout(weights: torch.Tensor, exps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # TensorRT-LLM's MXFP4 ReLU^2 weight preparation: packed `[E, N, K / 2]` and UE8M0 `[E, N, K / 32]` with rows
    # permuted, the SFs block-swizzled to `[N / 128][K / 128][32 rows][4 row groups][4 SFs]`
    num_experts, n, num_sf = exps.shape
    old_rows = torch.arange(n)
    indices = torch.empty(n, dtype=torch.long)
    indices[old_rows // 32 * 32 + torch.tensor(_SHUFFLE_BLOCK_32_ROW_MAP)[old_rows % 32]] = old_rows
    indices = indices.to(weights.device)
    exps = exps[:, indices].view(num_experts, n // 128, 4, 32, num_sf // 4, 4).permute(0, 1, 4, 3, 2, 5)
    return weights[:, indices].contiguous(), exps.contiguous().view(num_experts, n, num_sf)


# noinspection PyUnboundLocalVariable,PyShadowingNames
def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    deep_gemm.use_deterministic_algorithms(True)
    torch.manual_seed(rank_idx)
    random.seed(rank_idx)

    # Settings
    arch_major = get_arch_major()
    is_bf16xbf16 = args.mma_type == 'bf16xbf16'
    num_max_tokens_per_rank = args.num_max_tokens_per_rank
    num_tokens = max(0, args.num_max_tokens_per_rank - random.randint(0, args.num_max_removed_tokens)) \
        if args.num_tokens == 0 else args.num_tokens
    if rank_idx == args.empty_rank:
        num_tokens = 0
    num_shared_experts = args.num_shared_experts
    is_relu2 = args.activation == 'relu2'
    shared_bf16 = args.shared_dtype == 'bf16'
    # A latent-MoE (cross-width) shared expert reads its own input width and
    # returns its output beside `y`; FP8 only, no post-expert norm
    shared_hidden_size = args.shared_hidden_size
    cross_width = shared_hidden_size > 0
    assert not cross_width or (num_shared_experts > 0 and not shared_bf16
                               and not args.post_expert_norm and not args.rms_norm
                               and arch_major == 10 and args.activation in ('swiglu', 'situ'))
    with_per_expert_norm = not is_bf16xbf16 and bool(args.post_expert_norm)
    is_fp8_ext = is_relu2 or with_per_expert_norm
    l1_factor = 1 if is_relu2 else 2
    num_experts, num_topk = args.num_experts, args.num_topk
    num_experts_per_rank = num_experts // num_ranks
    hidden, intermediate_hidden = args.hidden, args.intermediate_hidden
    shared_intermediate_hidden = intermediate_hidden * num_shared_experts
    assert num_tokens <= num_max_tokens_per_rank
    assert not (args.rms_norm and is_bf16xbf16), 'RMSNorm requires FP8/FP4 Mega MoE'
    assert not args.rms_norm or (args.rms_eps is not None and args.rms_eps > 0)
    output_dtype = torch.float32 if args.output_dtype == 'fp32' else torch.bfloat16
    fp32_output = output_dtype == torch.float32
    assert not (fp32_output and is_bf16xbf16), 'FP32 output requires FP8/FP4 Mega MoE'
    use_trtllm_weights = args.weight_layout == 'trtllm'
    assert not use_trtllm_weights or is_bf16xbf16 or (args.mma_type == 'fp8xfp4' and is_relu2)
    assert not (is_bf16xbf16 and (args.post_expert_norm or use_trtllm_weights)) or num_shared_experts == 0
    assert not is_fp8_ext or (arch_major == 10 and not is_bf16xbf16)
    assert not shared_bf16 or (is_relu2 and num_shared_experts > 0)
    assert args.activation != 'situ' or not is_bf16xbf16, 'SiTU requires FP8/FP4 Mega MoE'
    assert arch_major != 9 or not (is_bf16xbf16 or args.activation == 'situ' or args.rms_norm or fp32_output), \
        'BF16, SiTU, RMSNorm and FP32 output are SM100-only'

    # SM90 quantizes activations per 128 channels with FP32 scales, and gives FP8 x FP8 weights FP32 128x128 block scales
    gran_k = 128 if arch_major == 9 else 32
    is_block_sf = arch_major == 9 and args.mma_type == 'fp8xfp8'
    post_expert_norm_gamma = 0.5 + torch.arange(hidden, device='cuda', dtype=torch.float) / hidden
    post_expert_norm_eps = 1e-6
    if with_per_expert_norm:
        rows = num_experts + int(num_shared_experts > 0)
        all_scales = post_expert_norm_gamma[None, :] * torch.linspace(0.75, 1.25, rows, device='cuda')[:, None]
        begin = rank_idx * num_experts_per_rank
        local_scales = all_scales[begin:begin + num_experts_per_rank]
        if num_shared_experts > 0:
            local_scales = torch.cat((local_scales, all_scales[-1:]))
        local_scales = local_scales.contiguous()

    # Allocate symmetric memory
    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        num_shared_experts=num_shared_experts,
        mma_type=args.mma_type,
        activation=args.activation,
        shared_dtype=torch.bfloat16 if shared_bf16 else None,
        with_post_expert_norm=with_per_expert_norm,
        shared_hidden_size=shared_hidden_size,
    )
    # Ranks choose one BLOCK_M from the mean tokens per rank: always on SM90, with `--block-m-hint` on SM100
    num_tokens_for_block_m = None
    if arch_major == 9 or args.block_m_hint:
        num_total_tokens = torch.tensor([num_tokens], device='cuda')
        dist.all_reduce(num_total_tokens, group=group)
        num_tokens_for_block_m = ceil_div(num_total_tokens.item(), num_ranks)
    get_block_m = lambda n: deep_gemm.get_block_m_for_mega_moe(
        num_ranks, num_experts, buffer.num_max_tokens_per_rank, n, num_topk, args.mma_type)
    block_m = get_block_m(num_tokens if num_tokens_for_block_m is None else num_tokens_for_block_m)
    # SM100 also launches keyed on this rank's tokens (FP8 shared input SFs laid out by that BLOCK_M): the output must
    # not change. With FP8 shared experts, a kernel ignoring the hint would read the hinted SF layout with another
    # BLOCK_M and fail the reference; other paths need `DG_PRINT_CONFIGS=1` to show the config follows the hint
    check_local_block_m = arch_major == 10 and num_tokens_for_block_m is not None
    local_block_m = get_block_m(num_tokens) if check_local_block_m else block_m
    num_block_m_changes = torch.tensor([int(local_block_m != block_m)], device='cuda')
    dist.all_reduce(num_block_m_changes, group=group)
    assert not args.check_block_m_hint or (check_local_block_m and num_block_m_changes.item() > 0), \
        '`--check-block-m-hint` needs SM100 and shapes where the hint changes some rank\'s BLOCK_M'
    if args.hot_routing:
        total = torch.tensor([num_tokens], device='cuda')
        dist.all_reduce(total, group=group)
        assert total.item() > buffer.l1_acts.size(0), 'The hot expert must wrap the routed ring'

    # Cast weights into FP4 or FP8 values with per-`gran_k` UE8M0 exponents, or FP8 with FP32 128x128 block scales
    def _cast_weights(bf16_weights: torch.Tensor, is_fp8: bool, gran_k_w: int) -> Tuple[torch.Tensor, torch.Tensor]:
        num_groups, n, k = bf16_weights.shape
        if is_block_sf:
            # Block magnitudes over 2^-3 to 2^3, so that the scales differ between blocks (and gate/up halves)
            bf16_weights = (bf16_weights.view(num_groups, n // 128, 128, k // 128, 128) * torch.exp2(
                torch.rand((num_groups, n // 128, 1, k // 128, 1), device='cuda') * 6 - 3)).view(num_groups, n, k).bfloat16()
            w = torch.empty((num_groups, n, k), device='cuda', dtype=torch.float8_e4m3fn)
            w_sf = torch.empty((num_groups, n // 128, k // 128), device='cuda', dtype=torch.float)
            for i in range(num_groups):
                w[i], w_sf[i] = per_block_cast_to_fp8(bf16_weights[i], use_ue8m0=False)
            return w, w_sf
        w = torch.empty((num_groups, n, k if is_fp8 else k // 2), device='cuda',
                        dtype=torch.float8_e4m3fn if is_fp8 else torch.int8)
        w_exps = torch.empty((num_groups, n, k // 32), device='cuda', dtype=torch.uint8)
        for i in range(num_groups):
            w[i], sf = (per_token_cast_to_fp8 if is_fp8 else per_token_cast_to_fp4)(
                bf16_weights[i], use_ue8m0=True, gran_k=gran_k_w)
            w_exps[i] = (sf.view(torch.int) >> 23).repeat_interleave(gran_k_w // 32, dim=1)
        return w, w_exps

    # The kernels take block scales as is, and UE8M0 exponents packed 4 per word, MN-major
    def _to_kernel_sf(w_sf: torch.Tensor) -> torch.Tensor:
        return w_sf if is_block_sf else _to_mn_major_sf(w_sf.view(torch.int))

    # Create inputs
    # noinspection PyGlobalUndefined
    def create_inputs():
        global x, ref_x, shared_l1_x_sf, topk_idx, topk_weights, l1_weights, l2_weights, ref_l1_weights, ref_l2_weights
        global transformed_l1_weights, transformed_l2_weights, trtllm_l1_weights, trtllm_l2_weights, rms_weights
        global ref_shared_weights, transformed_shared_l1_weights, transformed_shared_l2_weights
        global cumulative_local_expert_recv_stats_fused, initial_cumulative_local_expert_recv_stats_fused, x_bf16
        global local_shared_l1_x_sf, shared_x_fp8, ref_shared_x
        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
        if shared_bf16:
            x_bf16 = torch.randn_like(x)
        # Weights scaled to unit-variance outputs
        l1_weights = torch.randn(
            (num_experts_per_rank, intermediate_hidden * l1_factor, hidden), dtype=torch.bfloat16, device='cuda') * hidden ** -0.5
        l2_weights = torch.randn(
            (num_experts_per_rank, hidden, intermediate_hidden), dtype=torch.bfloat16, device='cuda') * intermediate_hidden ** -0.5
        scores = torch.randn((num_tokens, num_experts), dtype=torch.float, device='cuda')
        topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
        cumulative_local_expert_recv_stats_fused = torch.randint(
            0, 100, (num_experts_per_rank, ), dtype=torch.int, device='cuda')
        initial_cumulative_local_expert_recv_stats_fused = cumulative_local_expert_recv_stats_fused.clone()
        if args.post_expert_norm:
            # Small outputs make the epsilon count
            topk_weights = topk_weights.softmax(dim=-1)
            l2_weights *= 1e-3
        if args.hot_routing:
            topk_idx[:, 0] = 0
            topk_idx[:, 1:] = -1
            topk_weights[:, 1:] = 0
        if args.masked_ratio > 0:
            rand_mask = torch.rand_like(topk_idx, dtype=torch.float)
            topk_idx.masked_fill_(rand_mask < args.masked_ratio, -1)
            topk_weights.masked_fill_(topk_idx < 0, 0)

        shared_input_width = shared_hidden_size if cross_width else hidden
        if cross_width:
            shared_x_bf16 = torch.randn((num_tokens, shared_hidden_size), dtype=torch.bfloat16, device='cuda')
            shared_x_fp8, shared_x_scales = per_token_cast_to_fp8(shared_x_bf16, use_ue8m0=True, gran_k=32)
            shared_x_sf = (shared_x_scales.view(torch.int) >> 23).to(torch.uint8).view(torch.int)
            ref_shared_x = (shared_x_fp8, shared_x_scales)
        if num_shared_experts > 0:
            shared_l1_weights = torch.randn(
                (1, shared_intermediate_hidden * l1_factor, shared_input_width), dtype=torch.bfloat16, device='cuda') * shared_input_width ** -0.5
            shared_l2_weights = torch.randn(
                (1, shared_input_width, shared_intermediate_hidden), dtype=torch.bfloat16, device='cuda') * shared_intermediate_hidden ** -0.5

        if is_bf16xbf16:
            ref_x = (x, )
            ref_l1_weights, ref_l2_weights = l1_weights, l2_weights
            if num_shared_experts > 0:
                shared_l1_weights, shared_l2_weights = shared_l1_weights[0], shared_l2_weights[0]
                ref_shared_weights = (shared_l1_weights, shared_l2_weights)
        else:
            # FP8 path: activations with one UE8M0 exponent per 32 channels (SM100), or one FP32 scale per 128 (SM90)
            assert hidden % 128 == 0 and intermediate_hidden % 128 == 0 and shared_intermediate_hidden % 128 == 0
            x_fp8, x_scales = per_token_cast_to_fp8(x, use_ue8m0=arch_major != 9, gran_k=gran_k)
            # SM90 SF words hold the FP32 scales, SM100 ones the UE8M0 exponents of 4 groups
            x_sf = x_scales.contiguous() if arch_major == 9 else (x_scales.view(torch.int) >> 23).to(torch.uint8).view(torch.int)
            x, ref_x = (x_fp8, x_sf), (x_fp8, x_scales)
            if num_shared_experts > 0 and not shared_bf16:
                staged_sf = shared_x_sf if cross_width else x_sf
                shared_l1_x_sf = _to_shared_mega_moe_inference_sf_layout(staged_sf, block_m, buffer.shared_l1_acts_sf.shape[0])
                local_shared_l1_x_sf = shared_l1_x_sf if local_block_m == block_m else \
                    _to_shared_mega_moe_inference_sf_layout(staged_sf, local_block_m, buffer.shared_l1_acts_sf.shape[0])

            # Routed weights with per-32 scales, the shared expert's per `gran_k`
            is_fp8 = args.mma_type == 'fp8xfp8'
            ref_l1_weights = _cast_weights(l1_weights, is_fp8, 32)
            ref_l2_weights = _cast_weights(l2_weights, is_fp8, 32)
            if use_trtllm_weights:
                trtllm_l1_weights = _to_trtllm_mxfp4_layout(*ref_l1_weights)
                trtllm_l2_weights = _to_trtllm_mxfp4_layout(*ref_l2_weights)
            l1_weights, l2_weights = ((w, _to_kernel_sf(w_sf)) for w, w_sf in (ref_l1_weights, ref_l2_weights))
            ref_l1_weights, ref_l2_weights = (tuple(zip(*w)) for w in (ref_l1_weights, ref_l2_weights))
            if shared_bf16:
                shared_l1_weights, shared_l2_weights = shared_l1_weights[0], shared_l2_weights[0]
                ref_shared_weights = (shared_l1_weights, shared_l2_weights)
            elif num_shared_experts > 0:
                ref_shared_weights = tuple((w[0], w_sf[0]) for w, w_sf in (
                    _cast_weights(shared_l1_weights, True, gran_k), _cast_weights(shared_l2_weights, True, gran_k)))
                shared_l1_weights, shared_l2_weights = ((w, _to_kernel_sf(w_sf)) for w, w_sf in ref_shared_weights)
                if arch_major == 9 and not is_block_sf:
                    # The SM90 kernel takes the shared weights requantized by `transform_weights_for_mega_moe`
                    ref_shared_weights = tuple(
                        (w, sf.view(torch.uint8)) for w, sf in (deep_gemm.requantize_fp8_weights_for_sm90_mega_moe(
                            (w, w_sf.view(torch.int))) for w, w_sf in ref_shared_weights))

        transformed_l1_weights, transformed_l2_weights = (
            deep_gemm.transform_weights_for_mega_moe(l1_weights, l2_weights, activation=args.activation))
        if use_trtllm_weights and is_bf16xbf16:
            trtllm_l1_weights = _to_trtllm_block_layout(l1_weights, is_l1=True)
            trtllm_l2_weights = _to_trtllm_block_layout(l2_weights, is_l1=False)
        if num_shared_experts > 0:
            transformed_shared_l1_weights, transformed_shared_l2_weights = (
                deep_gemm.transform_weights_for_mega_moe(shared_l1_weights, shared_l2_weights, activation=args.activation))
        else:
            ref_shared_weights = transformed_shared_l1_weights = transformed_shared_l2_weights = None

        # Generate in both modes to keep the same inputs across ON/OFF runs.
        rms_weights = torch.randn((hidden, ), dtype=output_dtype, device='cuda')

    # Run fused mega MoE
    # NOTES: copy x into buffer before each call because debug mode zeros the entire buffer
    def copy_inputs_to_buffer(with_block_m_hint: bool):
        if is_bf16xbf16:
            buffer.x[:num_tokens].copy_(x)
        else:
            buffer.x[:num_tokens].copy_(x[0])
            buffer.x_sf[:num_tokens].copy_(x[1])
            if num_shared_experts > 0 and not shared_bf16:
                if cross_width:
                    buffer.shared_l1_acts[:num_tokens].copy_(shared_x_fp8)
                _copy_fp8_sf(buffer.shared_l1_acts_sf, shared_l1_x_sf if with_block_m_hint else local_shared_l1_x_sf,
                             num_tokens)
        buffer.topk_idx[:num_tokens].copy_(topk_idx)
        buffer.topk_weights[:num_tokens].copy_(topk_weights)

    def run_fused(weight_layout: str = args.weight_layout, with_block_m_hint: bool = True):
        cumulative_local_expert_recv_stats_fused.copy_(initial_cumulative_local_expert_recv_stats_fused)
        copy_inputs_to_buffer(with_block_m_hint)

        y = torch.empty((num_tokens, hidden), dtype=output_dtype, device='cuda')
        shared_y = torch.empty((num_tokens, shared_hidden_size), dtype=torch.bfloat16, device='cuda') \
            if cross_width else None
        is_trtllm = weight_layout == 'trtllm'
        kernel_kwargs = dict(
            y=y,
            l1_weights=trtllm_l1_weights if is_trtllm else transformed_l1_weights,
            l2_weights=trtllm_l2_weights if is_trtllm else transformed_l2_weights,
            sym_buffer=buffer,
            cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats_fused,
            activation=args.activation,
            activation_clamp=args.activation_clamp,
            activation_alpha=args.activation_alpha,
            activation_beta=args.activation_beta,
            fast_math=bool(args.fast_math))
        if is_bf16xbf16 or use_trtllm_weights:
            kernel_kwargs.update(weight_layout=weight_layout)
        if is_bf16xbf16:
            if args.post_expert_norm:
                kernel_kwargs.update(post_expert_norm_gamma=post_expert_norm_gamma, post_expert_norm_eps=post_expert_norm_eps)
        else:
            kernel_kwargs.update(rms_weights=rms_weights if args.rms_norm else None, rms_eps=args.rms_eps)
        if with_per_expert_norm:
            kernel_kwargs.update(post_expert_norm_scales=local_scales, post_expert_norm_eps=post_expert_norm_eps)
        if shared_bf16:
            kernel_kwargs.update(x_bf16=x_bf16)
        if num_tokens_for_block_m is not None and with_block_m_hint:
            kernel_kwargs.update(num_tokens_for_block_m=num_tokens_for_block_m)
        if num_shared_experts > 0:
            kernel_kwargs.update(
                shared_l1_weights=transformed_shared_l1_weights,
                shared_l2_weights=transformed_shared_l2_weights
            )
        if cross_width:
            kernel_kwargs.update(shared_hidden_size=shared_hidden_size, shared_y=shared_y)
        (deep_gemm.bf16_mega_moe if is_bf16xbf16 else deep_gemm.fp8_fp4_mega_moe)(**kernel_kwargs)
        return (y, shared_y), cumulative_local_expert_recv_stats_fused

    def post_expert_norm(y, scales, weights):
        y = y.float()
        gain = torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + post_expert_norm_eps) * weights[..., None]
        return (y * scales).bfloat16().float() * gain

    # PyTorch reference
    def run_reference():
        if is_bf16xbf16:
            expert = lambda x, l1, l2, weights: _bf16_expert(x, l1, l2, weights, args)
        else:
            expert = lambda x, sx, l1, l2, weights: _fp8_expert(x, sx, l1, l2, weights, gran_k, args)

        # Every rank's tokens, and the outputs of this rank's experts on them: the other slots stay zero, so an
        # all-reduce gathers each (token, slot) output exactly
        num_tokens_per_rank = uneven_all_gather(torch.tensor([num_tokens], device='cuda'), group=group).tolist()
        begin = sum(num_tokens_per_rank[:rank_idx])
        # NCCL has no FP8 type: gather the bytes
        all_x = tuple(uneven_all_gather(t.view(torch.uint8), group=group).view(t.dtype) if t.element_size() == 1 else
                      uneven_all_gather(t, group=group) for t in ref_x)
        all_topk_idx = uneven_all_gather(topk_idx, group=group)
        all_topk_weights = uneven_all_gather(topk_weights, group=group)
        slot_y = torch.zeros((all_topk_idx.size(0), num_topk, hidden), dtype=torch.bfloat16, device='cuda')
        for i in range(num_experts_per_rank):
            tokens, slots = torch.where(all_topk_idx == rank_idx * num_experts_per_rank + i)
            if tokens.numel() > 0:
                # With the post-expert norm, the combine weights the normalized outputs
                weights = torch.ones_like(tokens, dtype=torch.float) if args.post_expert_norm else all_topk_weights[tokens, slots]
                slot_y[tokens, slots] = expert(*(t[tokens] for t in all_x), ref_l1_weights[i], ref_l2_weights[i], weights)
        dist.all_reduce(slot_y, group=group)
        slot_y = slot_y[begin:begin + num_tokens].float()
        if with_per_expert_norm:
            slot_y = post_expert_norm(slot_y, all_scales[topk_idx.clamp_min(0)], topk_weights)
        elif args.post_expert_norm:
            scaled = slot_y * post_expert_norm_gamma
            slot_y = scaled * torch.rsqrt(scaled.square().mean(dim=-1, keepdim=True) + post_expert_norm_eps) * topk_weights[..., None]

        # The combine: the shared expert, then the slots in top-k order, in FP32; RMSNorm normalizes the output-dtype sum.
        # A cross-width shared expert's output is a separate unreduced tensor beside `y`
        y = torch.zeros((num_tokens, hidden), dtype=torch.float, device='cuda')
        ref_shared_y = None
        if num_shared_experts > 0:
            weights = torch.ones(num_tokens, device='cuda')
            shared_in = ref_shared_x if cross_width else (x_bf16 if shared_bf16 else ref_x)
            shared_out = (_bf16_expert(x_bf16, *ref_shared_weights, weights, args)
                          if shared_bf16 else expert(*shared_in, *ref_shared_weights, weights))
            if cross_width:
                ref_shared_y = shared_out
            else:
                if with_per_expert_norm:
                    shared_out = post_expert_norm(shared_out, all_scales[-1], weights)
                y += shared_out.float()
        for i in range(num_topk):
            y += slot_y[:, i]
        y = y.to(output_dtype)
        if args.rms_norm:
            y = _rms_norm_reference(y, rms_weights, args.rms_eps)

        # Tokens received by each local expert
        local_topk_idx = all_topk_idx - rank_idx * num_experts_per_rank
        num_recv_tokens_per_expert = torch.bincount(
            local_topk_idx[(local_topk_idx >= 0) & (local_topk_idx < num_experts_per_rank)], minlength=num_experts_per_rank)
        return y, ref_shared_y, num_recv_tokens_per_expert.int()

    dist_print('Config:', once_in_node=True)
    dist_print(f' > MMA: {args.mma_type} (SM{arch_major}0)', once_in_node=True)
    dist_print(f' > Activation: type={args.activation}, limit={args.activation_clamp}, '
               f'alpha={args.activation_alpha}, beta={args.activation_beta}', once_in_node=True)
    dist_print(f' > Output: {args.output_dtype}, RMSNorm: {bool(args.rms_norm)}, eps: {args.rms_eps}', once_in_node=True)
    dist_print(f' > Post-expert norm: {bool(args.post_expert_norm)}, weight layout: {args.weight_layout}', once_in_node=True)
    dist_print(f' > Tokens: {num_tokens}/{num_max_tokens_per_rank}', once_in_node=True)
    if num_tokens_for_block_m is not None:
        dist_print(f' > BLOCK_M: {block_m} for the mean of {num_tokens_for_block_m} tokens per rank '
                   f'({num_block_m_changes.item()} rank(s) differ from their own count)', once_in_node=True)
    dist_print(f' > Hidden: {hidden}', once_in_node=True)
    dist_print(f' > Intermediate: {intermediate_hidden}', once_in_node=True)
    dist_print(f' > Shared experts: {num_shared_experts}', once_in_node=True)
    dist_print(f' > Experts: {num_topk}/{num_experts}', once_in_node=True)
    dist_print(f' > Buffer: {buffer.buffer.nbytes / 2 ** 30:.3f} GiB', once_in_node=True)
    dist_print(once_in_node=True)

    # Check correctness
    num_correctness_tests = 1 if args.num_correctness_tests is None else args.num_correctness_tests
    dist_print('Running correctness tests:', once_in_node=True)
    for i in range(num_correctness_tests):
        create_inputs()
        fused_out, fused_stats = run_fused()
        fused_y, fused_shared_y = (t.clone() if t is not None else None for t in fused_out)
        relaunch = run_fused()[0]
        assert torch.equal(relaunch[0], fused_y), 'Relaunch is not bit-identical'
        if cross_width:
            assert torch.equal(relaunch[1], fused_shared_y), 'Relaunch is not bit-identical'
        if use_trtllm_weights:
            assert torch.equal(run_fused('native')[0][0], fused_y), 'TRT-LLM weights differ from native weights'
        if check_local_block_m:
            assert torch.equal(run_fused(with_block_m_hint=False)[0][0], fused_y), 'The BLOCK_M hint changes the output'
        ref_y, ref_shared_y, num_recv_tokens_per_expert = run_reference()
        assert torch.equal(fused_stats, initial_cumulative_local_expert_recv_stats_fused + num_recv_tokens_per_expert)
        # Hopper FP8 WGMMA accumulates with less than FP32 precision, so SM90 gets looser limits
        max_diff, max_token_diff_limit = (1e-4, 3e-3) if arch_major == 9 else (1e-5, 1e-4)
        diff = calc_diff(fused_y, ref_y)
        max_token_diff = max(_calc_token_diff(fused_y, ref_y).tolist(), default=0)
        dist_print(f' > Accuracy (rank {rank_idx}): calc_diff={diff:.3e}, max_token_diff={max_token_diff:.3e}')
        assert diff < max_diff and max_token_diff < max_token_diff_limit, f'calc_diff={diff}, max_token_diff={max_token_diff}'
        if cross_width:
            shared_diff = calc_diff(fused_shared_y, ref_shared_y.float())
            shared_max_token = max(_calc_token_diff(fused_shared_y, ref_shared_y).tolist(), default=0)
            dist_print(f' > Shared expert accuracy (rank {rank_idx}): calc_diff={shared_diff:.3e}, '
                       f'max_token_diff={shared_max_token:.3e}')
            assert shared_diff < max_diff and shared_max_token < max_token_diff_limit, \
                f'shared calc_diff={shared_diff}, shared max_token_diff={shared_max_token}'
        if (i + 1) % 100 == 0 or i == num_correctness_tests - 1:
            dist_print(f' > Correctness test #{i + 1}/{num_correctness_tests} passed', once_in_node=True)
    if is_fp8_ext or args.check_block_m_hint:
        # Keep graph addresses fixed while the same token changes destination rank.
        original = topk_idx.clone()
        shift = num_experts_per_rank if num_ranks > 1 else 1
        rotated = torch.where(original >= 0, (original + shift) % num_experts, original)
        inputs = (original, rotated)
        eager = []
        for routes in inputs:
            topk_idx.copy_(routes)
            eager.append(run_fused()[0])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual, _ = run_fused()
        # NOTES: `run_fused` always returns `(y, shared_y)` (shared_y is None unless cross-width)
        for i in range(4):
            topk_idx.copy_(inputs[i % 2])
            graph.replay()
            assert torch.equal(actual[0], eager[i % 2][0]), \
                f'CUDA graph replay {i} differs from eager'
            if cross_width:
                assert torch.equal(actual[1], eager[i % 2][1]), \
                    f'CUDA graph replay {i} shared output differs from eager'
        dist_print('CUDA graph replay with changing expert IDs passed', once_in_node=True)
    dist_print(once_in_node=True)

    # Exit
    dist.barrier()
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test the legacy Mega MoE names')

    # Resource settings
    parser.add_argument('--num-processes', type=int, default=8, help='Number of processes to spawn (default: 8)')

    # Model settings
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=8192, help='Number of maximum tokens per rank')
    parser.add_argument('--num-tokens', type=int, default=0, help='Number of tokens per rank (follow max minus removed if 0)')
    parser.add_argument('--num-max-removed-tokens', type=int, default=0, help='Maximum number of tokens to remove')
    parser.add_argument('--hidden', type=int, default=7168, help='Hidden size')
    parser.add_argument('--intermediate-hidden', type=int, default=3072, help='Intermediate hidden size')
    parser.add_argument('--num-shared-experts', type=int, default=1, help='Number of shared experts (use 0 to disable)')
    parser.add_argument('--shared-hidden-size', type=int, default=0,
                        help='Cross-width (latent-MoE) shared expert: its own input width (0 = same space)')
    parser.add_argument('--activation', type=str, default='swiglu', choices=('swiglu', 'swiglustep', 'situ', 'relu2'))
    parser.add_argument('--activation-clamp', type=float, default=10, help='Clamp value for activation')
    parser.add_argument('--activation-alpha', type=float, default=1.0, help='SwiGLU: gate * sigmoid(alpha * gate); SiTU alpha')
    parser.add_argument('--activation-beta', type=float, default=0.0, help='SwiGLU: (up + beta); SiTU beta')
    parser.add_argument('--num-experts', type=int, default=384, help='Number of experts')
    parser.add_argument('--num-topk', type=int, default=6, help='Number of expert selections')
    parser.add_argument('--masked-ratio', type=float, default=0.0, help='Mask some expert selections')
    parser.add_argument('--fast-math', type=int, default=1, help='Enable fast math (0 or 1, default: 1)')
    parser.add_argument('--rms-norm', type=int, default=0, choices=(0, 1), help='Enable RMSNorm after combine (0 or 1, default: 0)')
    parser.add_argument('--rms-eps', type=float, default=None, help='RMSNorm epsilon (required when --rms-norm=1)')
    parser.add_argument('--output-dtype', choices=('bf16', 'fp32'), default='bf16', help='Output y (and RMSNorm weight) dtype')
    parser.add_argument('--mma-type', type=str, default='fp8xfp4', choices=('fp8xfp4', 'fp8xfp8', 'bf16xbf16'))
    parser.add_argument('--post-expert-norm', type=int, default=0, choices=(0, 1),
                        help='RMS-normalize every expert output before the top-k reduction')
    parser.add_argument('--shared-dtype', default='fp8', choices=('fp8', 'bf16'))
    parser.add_argument('--empty-rank', type=int, default=-1)
    parser.add_argument('--block-m-hint', type=int, default=1, choices=(0, 1),
                        help='SM100: pass the mean tokens per rank as `num_tokens_for_block_m` and compare against a '
                             'launch without it (SM90 always passes it)')
    parser.add_argument('--check-block-m-hint', action='store_true',
                        help='SM100: require the hint to change some rank\'s BLOCK_M, and replay the hinted launch in a '
                             'CUDA graph')
    parser.add_argument('--hot-routing', action='store_true', help='Route an entire batch to one expert and require ring wrap')
    parser.add_argument('--weight-layout', type=str, default='native', choices=('native', 'trtllm'),
                        help='BF16 or MXFP4 ReLU^2: weights as `transform_weights_for_mega_moe` or TensorRT-LLM leaves them')

    # Test settings
    parser.add_argument('--num-correctness-tests', type=int, default=None, help='Pressure test')
    parser.add_argument('--local-rank-idx', type=int, default=None, help='Run as single process with this local rank')
    args = parser.parse_args()
    if args.activation == 'relu2':
        args.activation_clamp = None

    if args.local_rank_idx is not None:
        # Single-process mode: each process is launched separately
        test(args.local_rank_idx, args.num_processes, args)
    else:
        # Launch tests
        num_processes = args.num_processes
        torch.multiprocessing.spawn(test, args=(num_processes, args), nprocs=num_processes)
