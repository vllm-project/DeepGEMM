"""Fork-only NVFP4 MegaMoE APIs (see ``AI/mega-moe-fork.md``): ``nvfp4_mega_moe`` and ``fp4_fp4_mega_moe`` run one
kernel, ``sm100_nvfp4_mega_moe``; the upstream MegaMoE interfaces are unchanged."""
from typing import Optional, Tuple, Union

import torch
import torch.distributed as dist

from .. import _C
from ..utils.math import align
from .symmetric_buffer import SymmetricBuffer
from .trtllm import validate_weight_layout


class NVFP4SymmBuffer(SymmetricBuffer):
    """NVFP4 MegaMoE tensor views over shared symmetric storage.

    The layout starts with the same workspace as ``MegaMoEInferenceSymmetricBuffer``, so either can be created
    with ``base=`` the other to share one allocation (callers must finish earlier uses before reusing it).
    """

    def __init__(self, group: dist.ProcessGroup,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 base: Optional[SymmetricBuffer] = None,
                 shared_dtype: torch.dtype = torch.float8_e4m3fn):
        # Align token count
        num_max_tokens_per_rank = align(num_max_tokens_per_rank, _C.get_token_alignment_for_nvfp4_mega_moe())

        # Init
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = 'nvfp4'
        self.activation = 'swiglu'
        self.shared_dtype = shared_dtype
        assert self.shared_dtype in (torch.bfloat16, torch.float8_e4m3fn)

        # Allocate or reuse a symmetric buffer
        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_nvfp4_mega_moe(
            group.size(), num_experts,
            num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden,
            num_shared_experts, self.shared_dtype == torch.bfloat16
        )
        super().__init__(group, num_bytes, base=base)

        # Create input buffer views
        (self.x, self.x_sf,
         self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf,
         self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf,
         self.l2_acts, self.l2_acts_sf,
         self.x_scales) = slice_input_buffers(self.buffer)

    def destroy(self) -> None:
        self.x = self.x_sf = self.x_scales = None
        self.topk_idx = self.topk_weights = None
        self.shared_l1_acts = self.shared_l1_acts_sf = None
        self.shared_l2_acts = self.shared_l2_acts_sf = None
        self.l1_acts = self.l1_acts_sf = None
        self.l2_acts = self.l2_acts_sf = None
        super().destroy()


def nvfp4_mega_moe(y: torch.Tensor,
                  l1_weights: Tuple[torch.Tensor, torch.Tensor],
                  l2_weights: Tuple[torch.Tensor, torch.Tensor],
                  sym_buffer: NVFP4SymmBuffer,
                  shared_l1_weights: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
                  shared_l2_weights: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
                  cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                  activation_clamp: Optional[float] = None,
                  fast_math: bool = True,
                  activation_alpha: float = 1.0,
                  activation_beta: float = 0.0,
                  l1_alpha: Optional[torch.Tensor] = None,
                  l2_alpha: Optional[torch.Tensor] = None,
                  l2_activation_scale: float = 1.0,
                  use_x_scales: bool = False,
                  activation: str = 'swiglu',
                  num_tokens_for_block_m: Optional[int] = None):
    """Fused NVFP4 routed experts and MXFP8 or BF16 shared experts (SM100/SM103).

    Routed inputs/weights are packed E2M1 with one E4M3 scale per 16 values;
    four scale bytes are packed into each int32. Shared inputs/weights use
    E4M3 with per-32 UE8M0 scales. Use ``transform_weights_for_mega_moe`` on
    both weight pairs and populate the separate shared input views.
    For BF16 shared experts, create the buffer with ``shared_dtype=torch.bfloat16``
    and pass transformed BF16 weight tensors directly, without scale tensors.

    Optional CUDA float32 vectors ``l1_alpha`` and ``l2_alpha`` (one entry per
    local expert) multiply GEMM accumulators before BF16 rounding. They contain
    the products of activation and weight global dequantization scales.
    ``l2_activation_scale`` is the positive global dequantization scale used
    when quantizing routed SwiGLU outputs; include it in ``l2_alpha``.
    ``activation='swiglustep'`` clips the gate after SiLU and supports routed
    experts only, with alpha=1 and beta=0. The default clips before SiLU.
    Defaults use unit global scales. The routed L2 input is the unweighted
    SwiGLU output, so calibrate ``l2_activation_scale`` on it (as for a
    checkpoint's down-projection input scale). Combine multiplies each routed
    BF16 output by its top-k weight and accumulates in FP32; the shared expert
    output has unit weight.
    With ``use_x_scales``, ``sym_buffer.x_scales`` holds one FP32 dequantization
    scale per routed input token; it multiplies that token's L1 accumulator
    together with ``l1_alpha``, before BF16 rounding and the activation.
    ``num_tokens_for_block_m`` (default: this rank's tokens) picks BLOCK_M
    and the launch variants. A rank receives the tokens of every rank, so
    with uneven token counts pass one value on all ranks, e.g. the mean
    tokens per rank, and lay out MXFP8 shared input SFs with
    ``get_block_m_for_nvfp4_mega_moe`` of that value.
    """
    assert activation in ('swiglu', 'swiglustep'), f'Unsupported activation: {activation}'
    if activation == 'swiglustep':
        assert activation_alpha == 1.0 and activation_beta == 0.0
        assert sym_buffer.num_shared_experts == 0, 'swiglustep supports routed experts only'
    assert isinstance(sym_buffer, NVFP4SymmBuffer), 'NVFP4 requires NVFP4SymmBuffer'
    assert (shared_l1_weights is not None) == (sym_buffer.num_shared_experts > 0)
    assert (shared_l2_weights is not None) == (sym_buffer.num_shared_experts > 0)
    if isinstance(shared_l1_weights, torch.Tensor):
        assert sym_buffer.shared_dtype == torch.bfloat16
        assert isinstance(shared_l2_weights, torch.Tensor)
        shared_l1_weights = (shared_l1_weights, None)
        shared_l2_weights = (shared_l2_weights, None)
    if shared_l2_weights is not None:
        assert shared_l1_weights[0].dtype == shared_l2_weights[0].dtype == sym_buffer.shared_dtype
        assert shared_l2_weights[0].shape == (sym_buffer.hidden,
                                             sym_buffer.intermediate_hidden * sym_buffer.num_shared_experts)
    _C.nvfp4_mega_moe(
        y,
        l1_weights, l2_weights,
        shared_l1_weights, shared_l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        activation_clamp, fast_math,
        activation_alpha, activation_beta,
        l1_alpha, l2_alpha, l2_activation_scale, use_x_scales, activation,
        num_tokens_for_block_m
    )


class FP4SymmBuffer(SymmetricBuffer):
    """The buffer of ``fp4_fp4_mega_moe``, as built by ``SymmBuffer(mma_type='fp4xfp4')``.

    The merged NVFP4 kernel's layout, with BF16 shared experts and room for the post-expert norm partials.
    Views: ``x`` (packed E2M1 as ``uint8``, ``[T, hidden / 2]``), ``x_sf`` (4 E4M3 per ``int``, K-major),
    ``topk_idx``, ``topk_weights``, and the ring views ``l1_acts``, ``l1_acts_sf``, ``l2_acts``, ``l2_acts_sf``.
    The layout starts with the shared workspace, so it can alias the other MegaMoE buffers with ``base=``.
    """

    def __init__(self, group: dist.ProcessGroup,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 activation: str = 'swiglu',
                 base: Optional[SymmetricBuffer] = None):
        assert activation == 'swiglu', f'FP4 x FP4 supports `swiglu` only, got `{activation}`'
        num_max_tokens_per_rank = align(num_max_tokens_per_rank, _C.get_token_alignment_for_nvfp4_mega_moe())
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = 'fp4xfp4'
        self.activation = activation

        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_fp4_fp4_mega_moe(
            group.size(), num_experts, num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden, num_shared_experts)
        super().__init__(group, num_bytes, base=base)

        (x, self.x_sf,
         self.topk_idx, self.topk_weights,
         _, _, self.shared_l2_acts, _,
         l1_acts, self.l1_acts_sf,
         l2_acts, self.l2_acts_sf, _) = slice_input_buffers(self.buffer)
        self.x, self.l1_acts, self.l2_acts = (t.view(torch.uint8) for t in (x, l1_acts, l2_acts))
        self.shared_l1_acts = self.shared_l1_acts_sf = self.shared_l2_acts_sf = None

    def destroy(self) -> None:
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        self.shared_l2_acts = None
        self.l1_acts = self.l1_acts_sf = self.l2_acts = self.l2_acts_sf = None
        super().destroy()


def get_block_m_for_fp4_fp4_mega_moe(num_ranks: int, num_experts: int, num_max_tokens_per_rank: int,
                                     num_tokens: int, num_topk: int) -> int:
    """The BLOCK_M of ``fp4_fp4_mega_moe``: ``nvfp4_mega_moe``'s, except for dev's B300 EP4 decode tuning."""
    return _C.get_block_m_for_fp4_fp4_mega_moe(
        num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk)


def fp4_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: Tuple[torch.Tensor, torch.Tensor],
                     l2_weights: Tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: 'FP4SymmBuffer',
                     shared_l1_weights: Optional[torch.Tensor] = None,
                     shared_l2_weights: Optional[torch.Tensor] = None,
                     x_bf16: Optional[torch.Tensor] = None,
                     cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                     recipe: Tuple[int, int, int] = (1, 1, 16),
                     activation: str = 'swiglu',
                     activation_clamp: Optional[float] = None,
                     fast_math: bool = True,
                     l1_alphas: Optional[torch.Tensor] = None,
                     l2_alphas: Optional[torch.Tensor] = None,
                     a2_scales: Optional[torch.Tensor] = None,
                     post_expert_norm_gamma: Optional[torch.Tensor] = None,
                     post_expert_norm_eps: float = 0.0,
                     weight_layout: str = "native",
                     num_tokens_for_block_m: Optional[int] = None):
    """Run NVFP4 MegaMoE with native or explicitly prepared TRT-LLM weights (``mega_moe/trtllm.py``).

    The same kernel as ``nvfp4_mega_moe``, with per-expert gate/up L1 alphas, per-expert L2 input scales folded
    in by the kernel, BF16 shared experts reading the caller's ``x_bf16``, and the post-expert norm.

    ``trtllm`` expects the shuffled SwiGLU [up; gate] weights and block-swizzled
    packed E4M3 scales produced by TRT-LLM weight preparation, not plain tensors
    with the same shape. L1 alphas remain in [gate, up] order. This path requires
    SM100-family GPUs, hidden sizes divisible by 256, and no fused shared experts.
    Currently scoped to Muse Spark, it requires ``post_expert_norm_gamma`` for
    per-expert RMSNorm before the routing-weighted reduction. The gain must be
    gain-centered by the caller. Tensor metadata cannot verify packed contents
    or gate/up ordering. Native layout retains optional post-expert norm.
    ``num_tokens_for_block_m``: as in ``nvfp4_mega_moe``.
    """
    validate_weight_layout(weight_layout)
    assert isinstance(sym_buffer, FP4SymmBuffer), 'FP4 x FP4 requires the buffer of `SymmBuffer(mma_type="fp4xfp4")`'
    # NVFP4 x NVFP4 fused MoE: weights and activations are packed E2M1 with
    # per-16-element E4M3 SFs. `l1_alphas`/`l2_alphas` are optional per-local-expert
    # scales (e.g. modelopt's `weight_scale_2`), applied before the activation
    # function (L1) and before the combine write-back (L2). `l1_alphas` is FP32 with
    # shape `(num_local_experts, 2)` holding separate gate/up factors; `l2_alphas`
    # is FP32 with shape `(num_local_experts, )`.
    # `a2_scales` is an optional FP32 `(num_local_experts, )` per-expert down-proj
    # input scale (modelopt's `input_scale`): the kernel normalizes the in-kernel
    # intermediate NVFP4 requant block SFs by `1 / a2_scale` (keeping them in E4M3's
    # well-represented range) and folds `a2_scale` back into the L2 alpha. Matches
    # flashinfer/TRT-LLM's recipe; omit (or `None`) for the plain unit-scale recipe.
    # Shared experts run in BF16 (no quantization): `shared_l1_weights` is
    # `(2 * shared_intermediate, hidden)`, `shared_l2_weights` is
    # `(hidden, shared_intermediate)`, and `x_bf16` provides the BF16 activations of
    # the local tokens (the buffer's `x` is packed FP4 and cannot be reused).
    # Under CUDA graphs, `x_bf16` must have a stable address, like `y`
    # `post_expert_norm_gamma` turns on the post-expert norm: every expert's
    # output is RMS-normalized before the top-k weighted reduction, instead of the
    # routing weight being applied in the L2 epilogue. It is an FP32 `(hidden, )` gain
    # applied *before* the RMS, so a zero-centered gamma must already have its gain
    # center added in. Incompatible with fused shared experts, whose contribution
    # would bypass the norm.
    assert (shared_l1_weights is None) == (shared_l2_weights is None) == (x_bf16 is None)
    assert post_expert_norm_gamma is None or shared_l1_weights is None, \
        'Post-expert norm cannot be combined with fused shared experts'
    _C.fp4_fp4_mega_moe(
        y,
        l1_weights, l2_weights,
        shared_l1_weights, shared_l2_weights, x_bf16,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        recipe,
        activation, activation_clamp,
        fast_math,
        l1_alphas, l2_alphas, a2_scales,
        post_expert_norm_gamma, post_expert_norm_eps,
        weight_layout,
        num_tokens_for_block_m
    )
