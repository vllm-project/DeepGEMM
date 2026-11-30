"""Fork-only legacy Mega MoE names (see ``AI/mega-moe-fork.md``).

``deep_gemm.{SymmBuffer, get_symm_buffer_for_mega_moe, get_block_m_for_mega_moe, transform_weights_for_mega_moe,
fp8_fp4_mega_moe, bf16_mega_moe, fp4_fp4_mega_moe}`` keep the signatures vLLM uses, and pick a kernel per call:

- SM90: the SM90 kernel (``sm90_fp8_fp4_mega_moe``) on its frozen layout
- ``mma_type='fp4xfp4'``: the NVFP4 kernel (``mega_moe.nvfp4``)
- BF16 with the post-expert norm or ``weight_layout='trtllm'``: the fork BF16 kernel (``sm100_bf16_mega_moe_ext``)
- otherwise: upstream's kernels, through the ``*_inference`` names

Upstream's ``mega_moe.compat`` maps these names onto the ``*_inference`` names; the package exports these instead.
"""
import warnings
from typing import Optional, Tuple, Union

import torch
import torch.distributed as dist

from .. import _C
from ..utils.math import align
from .inference import (
    MegaMoEInferenceSymmetricBuffer,
    _interleave_weights,
    _validate_activation,
    bf16_mega_moe_inference,
    fp8_fp4_mega_moe_inference,
    transform_weights_for_mega_moe_inference,
)
from .nvfp4 import FP4SymmBuffer, fp4_fp4_mega_moe
from .sm90 import (
    _get_weights_arch_major,
    clamp_fp4_exponent_span_for_sm90_mega_moe,
    relayout_fp4_weights_for_sm90_mega_moe,
    requantize_fp8_weights_for_sm90_mega_moe,
    transform_fp4_sf_for_sm90_mega_moe,
    transform_fp8_block_sf_for_sm90_mega_moe,
)
from .symmetric_buffer import SymmetricBuffer
from .trtllm import validate_weight_layout

__all__ = [
    'SymmBuffer', 'get_symm_buffer_for_mega_moe', 'get_block_m_for_mega_moe', 'transform_weights_for_mega_moe',
    'fp8_fp4_mega_moe', 'bf16_mega_moe', 'fp4_fp4_mega_moe',
]


def _is_sm90(device: Optional[torch.device] = None) -> bool:
    return torch.cuda.get_device_capability(device)[0] == 9


class SymmBuffer(MegaMoEInferenceSymmetricBuffer):
    """Mega MoE tensor views over shared symmetric storage, for every kernel behind the legacy names.

    The layout is upstream's, sized for the kernel the legacy names pick: the SM90 layout on SM90, room for the
    post-expert norm partials for ``bf16xbf16``, and ``FP4SymmBuffer`` (the NVFP4 kernel's) for ``fp4xfp4``.
    Every layout starts with the shared workspace, so buffers can alias one allocation with ``base=``.
    """

    def __new__(cls, group: dist.ProcessGroup,
                num_experts: int,
                num_max_tokens_per_rank: int, num_topk: int,
                hidden: int, intermediate_hidden: int,
                num_shared_experts: int = 0,
                mma_type: str = 'fp8xfp4',
                activation: str = 'swiglu',
                base: Optional[SymmetricBuffer] = None):
        if mma_type == 'fp4xfp4':
            return FP4SymmBuffer(group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
                                 num_shared_experts, activation=activation, base=base)
        return super().__new__(cls)

    def __init__(self, group: dist.ProcessGroup,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 mma_type: str = 'fp8xfp4',
                 activation: str = 'swiglu',
                 base: Optional[SymmetricBuffer] = None) -> None:
        # Align token count
        num_max_tokens_per_rank = align(num_max_tokens_per_rank, _C.get_token_alignment_for_mega_moe())

        # Init
        _validate_activation(activation)
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.activation = activation
        # The SM90 kernel reads the SM90 layout, which `MegaMoEInferenceSymmetricBuffer` does not have
        self.is_sm90_layout = _is_sm90()

        # Allocate or reuse a symmetric buffer
        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(
            group.size(), num_experts,
            num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden,
            mma_type, activation,
            num_shared_experts
        )
        SymmetricBuffer.__init__(self, group, num_bytes, base=base)

        # Create input buffer views
        (self.x, self.x_sf,
         self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf,
         self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf,
         self.l2_acts, self.l2_acts_sf) = slice_input_buffers(self.buffer)


def get_symm_buffer_for_mega_moe(
    group: dist.ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int, num_topk: int,
    hidden: int, intermediate_hidden: int,
    num_shared_experts: int = 0,
    use_fp8_dispatch: Optional[bool] = None,
    mma_type: str = 'fp8xfp4',
    activation: str = 'swiglu',
    base: Optional[SymmetricBuffer] = None
) -> Union[SymmBuffer, FP4SymmBuffer]:
    # Check the legacy dispatch flag against the explicit MMA type.
    if use_fp8_dispatch is not None:
        assert use_fp8_dispatch == (mma_type.split('x')[0] == 'fp8')
        warnings.warn(
            f'`use_fp8_dispatch` will be deprecated in the future, please use `mma_type`',
            DeprecationWarning, stacklevel=3
        )

    return SymmBuffer(
        group, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        num_shared_experts,
        mma_type=mma_type, activation=activation, base=base
    )


get_block_m_for_mega_moe = _C.get_block_m_for_mega_moe


def transform_weights_for_mega_moe(
    l1_weights: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    l2_weights: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    activation: str = 'swiglu',
    arch_major: Optional[int] = None
) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
           Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
    """``transform_weights_for_mega_moe_inference``, plus the SM90 weight transforms (``mega_moe.sm90``).

    ``arch_major`` defaults to the weights' GPU, e.g. pass 9 to prepare SM90 weights on the CPU.
    """
    _validate_activation(activation)
    if isinstance(l1_weights, tuple) and arch_major is None:
        arch_major = _get_weights_arch_major(l1_weights[0])
    if isinstance(l1_weights, tuple) and arch_major == 9 and l1_weights[1].dtype == torch.float:
        # FP8 with FP32 128x128 block scales: no requantization
        return ((_interleave_weights(l1_weights[0]), transform_fp8_block_sf_for_sm90_mega_moe(*l1_weights, is_l1=True)),
                (l2_weights[0], transform_fp8_block_sf_for_sm90_mega_moe(*l2_weights, is_l1=False)))
    if isinstance(l1_weights, tuple) and arch_major == 9:
        if l1_weights[0].dtype == torch.float8_e4m3fn:
            l1_weights, l2_weights = (requantize_fp8_weights_for_sm90_mega_moe(w) for w in (l1_weights, l2_weights))
        else:
            l1_weights, l2_weights = (clamp_fp4_exponent_span_for_sm90_mega_moe(*w) for w in (l1_weights, l2_weights))
            l1_weights, l2_weights = ((relayout_fp4_weights_for_sm90_mega_moe(w), transform_fp4_sf_for_sm90_mega_moe(sf, w))
                                      for w, sf in (l1_weights, l2_weights))
    return transform_weights_for_mega_moe_inference(l1_weights, l2_weights, activation)


def fp8_fp4_mega_moe(
    y: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    sym_buffer: MegaMoEInferenceSymmetricBuffer,
    shared_l1_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    shared_l2_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    recipe: Optional[Tuple[int, int, int]] = None,
    activation: str = 'swiglu',
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    rms_weights: Optional[torch.Tensor] = None,
    rms_eps: Optional[float] = None,
    activation_alpha: float = 1.0,
    activation_beta: float = 0.0,
    num_tokens_for_block_m: Optional[int] = None
) -> None:
    """``fp8_fp4_mega_moe_inference`` on SM100, and the SM90 kernel on SM90.

    ``activation`` is ``swiglu`` (``gate * sigmoid(alpha * gate) * (up + beta)``), ``swiglustep``
    (SwiGLU with the clamp applied after SiLU, no shared experts) or ``situ`` (SM100 only).
    The recipe defaults to ``(1, 1, 128)`` on SM90 and ``(1, 1, 32)`` elsewhere. RMSNorm and FP32 ``y`` are SM100-only.
    SM90: ``num_tokens_for_block_m`` (default: this rank's tokens) picks BLOCK_M; pass one value on all ranks.
    """
    _validate_activation(activation)
    if not _is_sm90(y.device):
        assert num_tokens_for_block_m is None, '`num_tokens_for_block_m` is SM90-only'
        return fp8_fp4_mega_moe_inference(
            y, l1_weights, l2_weights, sym_buffer,
            shared_l1_weights, shared_l2_weights, cumulative_local_expert_recv_stats,
            recipe or (1, 1, 32), activation, activation_clamp, fast_math, rms_weights, rms_eps,
            activation_alpha, activation_beta)
    assert rms_weights is None, 'RMSNorm is SM100-only'
    assert getattr(sym_buffer, 'is_sm90_layout', False), \
        'SM90 needs the buffer of `SymmBuffer` / `get_symm_buffer_for_mega_moe`, the `_inference` buffers have the SM100 layout'
    _C.sm90_fp8_fp4_mega_moe(
        y,
        l1_weights, l2_weights,
        shared_l1_weights, shared_l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        recipe or (1, 1, 128),
        activation, activation_clamp,
        fast_math,
        activation_alpha, activation_beta,
        num_tokens_for_block_m
    )


def bf16_mega_moe(
    y: torch.Tensor,
    l1_weights: torch.Tensor,
    l2_weights: torch.Tensor,
    sym_buffer: MegaMoEInferenceSymmetricBuffer,
    shared_l1_weights: Optional[torch.Tensor] = None,
    shared_l2_weights: Optional[torch.Tensor] = None,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    activation: str = 'swiglu',
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    activation_alpha: float = 1.0,
    activation_beta: float = 0.0,
    post_expert_norm_gamma: Optional[torch.Tensor] = None,
    post_expert_norm_eps: float = 0.0,
    weight_layout: str = "native"
) -> None:
    """``bf16_mega_moe_inference``, or the fork BF16 kernel for the post-expert norm or TRT-LLM weights.

    ``weight_layout="trtllm"`` takes TRT-LLM's BF16 MoE weights as is (no shared experts, see ``mega_moe.trtllm``).
    ``post_expert_norm_gamma`` (FP32, ``hidden``) RMS-normalizes every routed expert's output before the top-k
    weighted reduction; it is applied before the RMS, so a zero-centered gain must already have its center added.
    The buffer must come from ``SymmBuffer(mma_type='bf16xbf16')``, which has room for the norm partials.
    """
    assert activation in ('swiglu', 'swiglustep'), \
        f'BF16 Mega MoE supports `swiglu` or `swiglustep`, got `{activation}`'
    validate_weight_layout(weight_layout)
    if post_expert_norm_gamma is None and weight_layout == 'native':
        return bf16_mega_moe_inference(
            y, l1_weights, l2_weights, sym_buffer,
            shared_l1_weights, shared_l2_weights, cumulative_local_expert_recv_stats,
            activation, activation_clamp, fast_math, activation_alpha, activation_beta)
    _C.bf16_mega_moe_ext(
        y,
        l1_weights,
        l2_weights,
        shared_l1_weights,
        shared_l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs,
        sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts,
        sym_buffer.num_topk,
        activation, activation_clamp,
        fast_math,
        activation_alpha, activation_beta,
        post_expert_norm_gamma, post_expert_norm_eps,
        weight_layout
    )
