"""TRT-LLM MoE weight layouts (fork-only, see ``AI/mega-moe-fork.md``).

``weight_layout="trtllm"`` makes a fork Mega MoE kernel read weights exactly as TRT-LLM's MoE weight preparation
leaves them, instead of the layout of ``transform_weights_for_mega_moe``:

- BF16 (``bf16_mega_moe``): ``[num_experts, K / 64, N, 64]`` tensors, L1 rows SwiGLU ``[up; gate]`` with TRT's row
  shuffle and L2 rows shuffled in groups of 32; no fused shared experts.
- NVFP4 (``fp4_fp4_mega_moe``): the shuffled SwiGLU ``[up; gate]`` weights and block-swizzled packed E4M3 scales;
  L1 alphas stay in ``[gate, up]`` order. Requires hidden sizes divisible by 256, the post-expert norm, and no fused
  shared experts.

Tensor metadata cannot verify packed contents or the gate/up order, so pass only weights prepared by TRT-LLM.
"""

WEIGHT_LAYOUTS = ('native', 'trtllm')


def validate_weight_layout(weight_layout: str) -> None:
    if weight_layout not in WEIGHT_LAYOUTS:
        raise ValueError(f'Unsupported weight layout: {weight_layout}')
