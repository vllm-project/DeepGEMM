"""Fork-only legacy Mega MoE names (see ``AI/mega-moe-fork.md``).

``deep_gemm.{SymmBuffer, get_symm_buffer_for_mega_moe, get_block_m_for_mega_moe, transform_weights_for_mega_moe,
fp8_fp4_mega_moe, bf16_mega_moe, fp4_fp4_mega_moe}`` keep the signatures vLLM uses, and pick a kernel per call:

- SM90: the SM90 kernel (``sm90_fp8_fp4_mega_moe``) on its frozen layout
- ``mma_type='fp4xfp4'``: the NVFP4 kernel (``mega_moe.nvfp4``)
- BF16: the fork BF16 kernel (``sm100_bf16_mega_moe_ext``), whose barrier-free dispatch upstream's lacks
- SM100 FP8/FP4 with ReLU² or per-expert output norm: the fork FP8/FP4 kernel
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
    _SUPPORTED_ACTIVATIONS,
    _interleave_weights,
    _validate_activation,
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
from .utils import _transpose_sf_for_utccp

__all__ = [
    'FP8_FP4_MEGA_MOE_ACTIVATIONS',
    'SymmBuffer', 'get_symm_buffer_for_mega_moe', 'get_block_m_for_mega_moe', 'transform_weights_for_mega_moe',
    'fp8_fp4_mega_moe', 'bf16_mega_moe', 'fp4_fp4_mega_moe',
]

FP8_FP4_MEGA_MOE_ACTIVATIONS = (*_SUPPORTED_ACTIVATIONS, 'relu2')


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
                base: Optional[SymmetricBuffer] = None,
                shared_dtype: Optional[torch.dtype] = None,
                with_post_expert_norm: bool = False,
                split_stages: bool = False):
        if split_stages and (mma_type != 'fp8xfp8' or num_shared_experts not in (0, 1) or not _is_sm90()):
            raise ValueError('split_stages requires SM90 FP8 x FP8 with zero or one shared expert')
        if mma_type == 'fp4xfp4':
            assert shared_dtype is None and not with_post_expert_norm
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
                 base: Optional[SymmetricBuffer] = None,
                 shared_dtype: Optional[torch.dtype] = None,
                 with_post_expert_norm: bool = False,
                 split_stages: bool = False) -> None:
        # Align token count
        num_max_tokens_per_rank = align(num_max_tokens_per_rank, _C.get_token_alignment_for_mega_moe())

        # Init
        if mma_type in ('fp8xfp4', 'fp8xfp8'):
            assert activation in FP8_FP4_MEGA_MOE_ACTIVATIONS, \
                f'Activation must be one of {FP8_FP4_MEGA_MOE_ACTIVATIONS}, got `{activation}`'
        else:
            _validate_activation(activation)
        if shared_dtype is not None:
            assert mma_type in ('fp8xfp4', 'fp8xfp8')
            assert shared_dtype in (torch.bfloat16, torch.float8_e4m3fn)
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
        self.shared_dtype = shared_dtype or torch.float8_e4m3fn
        self.with_post_expert_norm = with_post_expert_norm
        shared_bf16 = self.shared_dtype == torch.bfloat16
        self.is_fp8_fp4_ext = activation == 'relu2' or shared_bf16 or with_post_expert_norm

        # Allocate or reuse a symmetric buffer
        layout_args = (group.size(), num_experts, num_max_tokens_per_rank, num_topk,
                       hidden, intermediate_hidden, mma_type, activation, num_shared_experts)
        if self.is_fp8_fp4_ext:
            assert not self.is_sm90_layout, 'The FP8/FP4 Mega MoE extension requires SM100'
            num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_fp8_fp4_mega_moe_ext(
                *layout_args, shared_bf16, with_post_expert_norm)
        else:
            num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(*layout_args)
        SymmetricBuffer.__init__(self, group, num_bytes, base=base)

        # Create input buffer views
        (self.x, self.x_sf,
         self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf,
         self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf,
         self.l2_acts, self.l2_acts_sf) = slice_input_buffers(self.buffer)

        # Only the routed FC1 outputs need to survive across launches. Keep dispatch in its symmetric ring.
        self.split_stage_workspace = None
        if split_stages:
            local_experts = num_experts // group.size()
            max_routes = num_max_tokens_per_rank * group.size() * min(num_topk, local_experts)
            # Each local expert starts on its own 128-row tile. Scales are M-major, one per 128 channels.
            rows = align(max_routes + local_experts * 127, 128)
            self.split_stage_workspace = (
                torch.empty((rows, intermediate_hidden), dtype=torch.float8_e4m3fn, device=self.buffer.device),
                torch.empty_strided((rows, intermediate_hidden // 128), (1, rows), dtype=torch.float32, device=self.buffer.device),
            )

    def destroy(self) -> None:
        self.split_stage_workspace = None
        super().destroy()


def get_symm_buffer_for_mega_moe(
    group: dist.ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int, num_topk: int,
    hidden: int, intermediate_hidden: int,
    num_shared_experts: int = 0,
    use_fp8_dispatch: Optional[bool] = None,
    mma_type: str = 'fp8xfp4',
    activation: str = 'swiglu',
    base: Optional[SymmetricBuffer] = None,
    shared_dtype: Optional[torch.dtype] = None,
    with_post_expert_norm: bool = False,
    split_stages: bool = False
) -> Union[SymmBuffer, FP4SymmBuffer]:
    """Allocate a Mega MoE buffer, optionally with a local, full-size FP8 intermediate pool.

    On SM90 with FP8 routed weights and at most one shared expert, ``split_stages=True`` runs
    routed FC1 and FC2 in separate kernels for BLOCK_M=128. Smaller tiles use the fused kernel.
    All ranks must agree on this flag and the token count used to choose BLOCK_M.
    """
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
        mma_type=mma_type, activation=activation, base=base, shared_dtype=shared_dtype,
        with_post_expert_norm=with_post_expert_norm, split_stages=split_stages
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
    if activation == 'relu2':
        if arch_major is None:
            arch_major = _get_weights_arch_major(l1_weights[0] if isinstance(l1_weights, tuple) else l1_weights)
        assert arch_major == 10, 'ReLU² Mega MoE requires SM100'
        if isinstance(l1_weights, tuple):
            assert isinstance(l2_weights, tuple)
            return ((l1_weights[0], _transpose_sf_for_utccp(l1_weights[1])),
                    (l2_weights[0], _transpose_sf_for_utccp(l2_weights[1])))
        assert isinstance(l2_weights, torch.Tensor)
        return l1_weights, l2_weights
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
    shared_l1_weights: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
    shared_l2_weights: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    recipe: Optional[Tuple[int, int, int]] = None,
    activation: str = 'swiglu',
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    rms_weights: Optional[torch.Tensor] = None,
    rms_eps: Optional[float] = None,
    activation_alpha: float = 1.0,
    activation_beta: float = 0.0,
    num_tokens_for_block_m: Optional[int] = None,
    post_expert_norm_scales: Optional[torch.Tensor] = None,
    post_expert_norm_eps: float = 0.0,
    x_bf16: Optional[torch.Tensor] = None,
    weight_layout: str = "native"
) -> None:
    """Launch the default kernel, or the SM100 extension for ReLU² and per-expert output RMSNorm.

    ``weight_layout="trtllm"`` (extension only) takes TRT-LLM's MXFP4 ReLU² MoE weights as is: packed E2M1
    ``[E, N, K / 2]`` and UE8M0 ``[E, N, K / 32]`` SFs, both 32-row shuffled, the SFs block-swizzled; shared
    experts keep the native layout.

    ``activation`` is ``swiglu`` (``gate * sigmoid(alpha * gate) * (up + beta)``), ``swiglustep``
    (SwiGLU with the clamp applied after SiLU, no shared experts) or ``situ`` (SM100 only).
    The recipe defaults to ``(1, 1, 128)`` on SM90 and ``(1, 1, 32)`` elsewhere. RMSNorm and FP32 ``y`` are SM100-only.
    ``num_tokens_for_block_m`` (default: this rank's tokens) picks BLOCK_M. A rank receives the tokens of every rank, so
    with uneven token counts pass one value on all ranks, e.g. the mean tokens per rank, and lay out the FP8 shared
    expert's input SF with ``get_block_m_for_mega_moe`` of that value.
    """
    validate_weight_layout(weight_layout)
    if getattr(sym_buffer, 'is_fp8_fp4_ext', False):
        assert activation == sym_buffer.activation, 'The launch and buffer must use the same activation'
        assert post_expert_norm_scales is None or sym_buffer.with_post_expert_norm, \
            'Allocate the buffer with `with_post_expert_norm=True`'
        assert (shared_l1_weights is None) == (shared_l2_weights is None) == (sym_buffer.num_shared_experts == 0), \
            'Pass both shared weights when the buffer has shared experts'
        bf16 = isinstance(shared_l1_weights, torch.Tensor)
        assert bf16 == isinstance(shared_l2_weights, torch.Tensor) == (x_bf16 is not None), \
            'Pass x_bf16 with BF16 shared weights'
        assert shared_l1_weights is None or bf16 == (sym_buffer.shared_dtype == torch.bfloat16), \
            f'Shared weights must match the buffer dtype {sym_buffer.shared_dtype}'
        return _C.fp8_fp4_mega_moe_ext(
            y, l1_weights, l2_weights, shared_l1_weights, shared_l2_weights, cumulative_local_expert_recv_stats,
            sym_buffer.buffer, sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(), sym_buffer.num_max_tokens_per_rank,
            sym_buffer.num_experts, sym_buffer.num_topk, recipe or (1, 1, 32), activation, activation_clamp,
            fast_math, activation_alpha, activation_beta, rms_weights, rms_eps, post_expert_norm_scales,
            post_expert_norm_eps, x_bf16, weight_layout, num_tokens_for_block_m)
    assert post_expert_norm_scales is None and x_bf16 is None, 'Use an FP8/FP4 Mega MoE extension buffer'
    assert weight_layout == 'native', 'TRT-LLM weights need an FP8/FP4 Mega MoE extension buffer'
    _validate_activation(activation)
    if not _is_sm90(y.device):
        return fp8_fp4_mega_moe_inference(
            y, l1_weights, l2_weights, sym_buffer,
            shared_l1_weights, shared_l2_weights, cumulative_local_expert_recv_stats,
            recipe or (1, 1, 32), activation, activation_clamp, fast_math, rms_weights, rms_eps,
            activation_alpha, activation_beta, num_tokens_for_block_m)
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
        num_tokens_for_block_m, sym_buffer.split_stage_workspace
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
    weight_layout: str = "native",
    num_tokens_for_block_m: Optional[int] = None
) -> None:
    """The fork BF16 kernel: upstream's BF16 kernel with barrier-free dispatch, the post-expert norm and TRT-LLM weights.

    ``weight_layout="trtllm"`` takes TRT-LLM's BF16 MoE weights as is (no shared experts, see ``mega_moe.trtllm``).
    ``post_expert_norm_gamma`` (FP32, ``hidden``) RMS-normalizes every routed expert's output before the top-k
    weighted reduction; it is applied before the RMS, so a zero-centered gain must already have its center added.
    The buffer must come from ``SymmBuffer(mma_type='bf16xbf16')``, which has room for the norm partials.
    ``num_tokens_for_block_m`` (default: this rank's tokens) picks BLOCK_M; pass one value on all ranks.
    """
    assert activation in ('swiglu', 'swiglustep'), \
        f'BF16 Mega MoE supports `swiglu` or `swiglustep`, got `{activation}`'
    validate_weight_layout(weight_layout)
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
        weight_layout,
        num_tokens_for_block_m
    )
