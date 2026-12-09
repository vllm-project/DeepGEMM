"""Fork-only SM90 Mega MoE weight transforms (see ``AI/mega-moe-fork.md``).

The SM90 kernel (``sm90_fp8_fp4_mega_moe``) keeps the layout from before the inference rework: FP8 weights with one
UE8M0 exponent per 128 K (or FP32 128x128 block scales), and FP4 weights relayouted for its E4M3 table lookups.
``transform_weights_for_mega_moe`` (``mega_moe.ext``) applies these for ``arch_major == 9``.
"""
from typing import Optional, Tuple

import torch

from ..utils.math import align
from .inference import _interleave_weights


def requantize_fp8_weights_for_sm90_mega_moe(weights: Tuple[torch.Tensor, torch.Tensor],
                                              is_sf_transposed_for_utccp: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    # One UE8M0 exponent per (row, 128 K) in all 4 bytes of each SF word, the largest of the 4 per-32 exponents
    # With `is_sf_transposed_for_utccp`, the SF rows are in the UTCCP order of `transform_weights_for_mega_moe`
    w, sf = weights
    assert w.dtype == torch.float8_e4m3fn and sf.dtype == torch.int
    exps = torch.stack([(sf >> (8 * i)) & 0xff for i in range(4)], dim=-1)
    base_exps = exps.amax(dim=-1, keepdim=True)
    shifts = exps - base_exps
    if is_sf_transposed_for_utccp:
        # Undo `_transpose_sf_for_utccp`: SF row `4 * j + i` of each 128 rows belongs to weight row `32 * i + j`
        *dims, mn, num_sf, _ = shifts.shape
        shifts = shifts.reshape(*dims, mn // 128, 32, 4, num_sf, 4).transpose(-4, -3).reshape(*dims, mn, num_sf, 4)
    shifts = shifts.repeat_interleave(32, dim=-1).flatten(-2)
    uniform_sf = base_exps.to(torch.uint8).expand(*base_exps.shape[:-1], 4).contiguous().view(torch.int).squeeze(-1)
    return torch.ldexp(w.float(), shifts).to(torch.float8_e4m3fn), sf.clone().copy_(uniform_sf)


def transform_fp8_block_sf_for_sm90_mega_moe(w: torch.Tensor, sf: torch.Tensor, is_l1: bool) -> torch.Tensor:
    # FP32 scales `[..., N / 128, K / 128]` of the 128x128 blocks of FP8 E4M3 weights `[..., N, K]` (L1 gate blocks before up blocks)
    # to the SM90 kernel layout: the same shape, MN-major and TMA-aligned, with L1 block rows interleaved as gate 0, up 0, gate 1, up 1, ...
    assert w.dtype == torch.float8_e4m3fn and sf.dtype == torch.float and w.dim() in (2, 3) and sf.dim() == w.dim()
    assert sf.shape == (*w.shape[:-2], w.shape[-2] // 128, w.shape[-1] // 128)
    if is_l1:
        sf = _interleave_weights(sf, gran=1)
    # MN-major with the MN stride aligned to 16 bytes (zero padding), groups contiguous
    *dims, mn, num_k_sf = sf.shape
    result = torch.zeros((*dims, num_k_sf, align(mn, 4)), dtype=sf.dtype, device=sf.device)[..., :mn]
    result.copy_(sf.transpose(-1, -2))
    return result.transpose(-1, -2)


def relayout_fp4_weights_for_sm90_mega_moe(w: torch.Tensor) -> torch.Tensor:
    # Within each 64-byte K block of a row, 16-byte chunk `q` holds one word per 32-element group `g`: K `32g + 4q + i` with
    # the magnitude in bits `4i` and the sign in bit `8i + 7`, and K `32g + 16 + 4q + i` in bits `16 + 4i` and `8i + 3`
    assert w.dtype == torch.int8 and w.shape[-1] % 64 == 0
    pairs = w.view(torch.uint8).unflatten(-1, (-1, 4, 2, 4, 2))
    codes = torch.stack((pairs & 0xf, pairs >> 4), dim=-1).flatten(-2)
    first, second = codes[..., 0, :, :], codes[..., 1, :, :]
    magnitudes = torch.cat((first, second), dim=-1) & 0x7
    words = (magnitudes[..., 0::2] | (second & 0x8)) | ((magnitudes[..., 1::2] | (first & 0x8)) << 4)
    return words.transpose(-3, -2).flatten(-4).contiguous().view(torch.int8)


# The SM90 kernel's E4M3 tables cover FP4 group exponents at most 11 below their row maximum
_SM90_FP4_MAX_EXP_SPAN = 11


def clamp_fp4_exponent_span_for_sm90_mega_moe(w: torch.Tensor, sf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # Raise nonzero 32-element groups more than `_SM90_FP4_MAX_EXP_SPAN` exponents below their row maximum to that span,
    # re-rounding their FP4 codes to nearest even; `w` is packed, not relayouted
    assert w.dtype == torch.int8 and sf.dtype == torch.int and w.shape[-1] == sf.shape[-1] * 64
    exps = torch.stack([(sf >> (8 * i)) & 0xff for i in range(4)], dim=-1).flatten(-2)
    codes = w.view(torch.uint8).unflatten(-1, (-1, 16))
    is_nonzero = (codes & 0x77).amax(dim=-1) != 0
    max_exps = torch.where(is_nonzero, exps, 0).amax(dim=-1, keepdim=True)
    shifts = torch.where(is_nonzero, (max_exps - _SM90_FP4_MAX_EXP_SPAN - exps).clamp(min=0), 0)
    is_clamped = shifts > 0
    if not bool(is_clamped.any()):
        return w, sf
    # `table[d][c]`: E2M1 magnitude code `c` times `2 ^ -d`, rounded to nearest even (all zero from `d = 5`)
    table = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 0, 1, 2, 2, 3, 4, 5], [0, 0, 0, 1, 1, 2, 2, 3],
                          [0, 0, 0, 0, 0, 1, 1, 2], [0, 0, 0, 0, 0, 0, 0, 1], [0] * 8], dtype=torch.uint8, device=w.device)
    # Gather, re-round and scatter only the clamped groups
    clamped_codes = codes[is_clamped]
    d = shifts[is_clamped].clamp(max=5).to(torch.long)[:, None]
    rerounded = []
    for nibble in (clamped_codes & 0xf, clamped_codes >> 4):
        mag = table[d, (nibble & 0x7).to(torch.long)]
        rerounded.append(torch.where(mag != 0, mag | (nibble & 0x8), 0))
    new_codes = codes.clone()
    new_codes[is_clamped] = rerounded[0] | (rerounded[1] << 4)
    new_w = new_codes.flatten(-2).view(torch.int8)
    new_exps = (exps + shifts).to(torch.uint8).unflatten(-1, (-1, 4)).contiguous().view(torch.int).squeeze(-1)
    return new_w, sf.clone().copy_(new_exps)


def transform_fp4_weights_for_sm90_mega_moe(w: torch.Tensor, sf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # Packed FP4 weights and their packed UE8M0 SF to the SM90 kernel layout (before any gate/up interleave)
    w, sf = clamp_fp4_exponent_span_for_sm90_mega_moe(w, sf)
    return relayout_fp4_weights_for_sm90_mega_moe(w), transform_fp4_sf_for_sm90_mega_moe(sf, w)


def transform_fp4_sf_for_sm90_mega_moe(sf: torch.Tensor, w: Optional[torch.Tensor] = None) -> torch.Tensor:
    # Per row, the base `max(e) - 6` in bits 7..0 of every SF word, and the 4 per-32 table shifts `e - base + 5` in bits 31..16
    # All-zero groups of `w` (packed) or, without `w`, all-zero SF words are exempt; rows with a maximum below 7 get a zero scale
    assert sf.dtype == torch.int
    exps = torch.stack([(sf >> (8 * i)) & 0xff for i in range(4)], dim=-1)
    if w is not None:
        assert w.dtype == torch.int8 and w.shape[:-1] == sf.shape[:-1] and w.shape[-1] == sf.shape[-1] * 64
        is_nonzero = ((w.view(torch.uint8) & 0x77).unflatten(-1, (-1, 16)).amax(dim=-1) != 0).unflatten(-1, (-1, 4)).to(exps.device)
    else:
        is_nonzero = (exps != 0).any(dim=-1, keepdim=True).expand_as(exps)
    exps = torch.where(is_nonzero, exps, 0)
    max_exps = exps.amax(dim=(-2, -1), keepdim=True)
    is_zero_row = max_exps < 7
    exps = torch.where(is_nonzero, exps, max_exps)
    max_span = torch.where(is_zero_row, 0, max_exps - exps).amax().item()
    assert max_span <= _SM90_FP4_MAX_EXP_SPAN, \
        (f'SM90 Mega MoE needs the UE8M0 exponents of each FP4 weight row to span at most {_SM90_FP4_MAX_EXP_SPAN}, got {max_span}'
         f'{"" if w is not None else " (pass `w`, so that all-zero 32-element groups are exempt)"}')
    shifts = torch.where(is_zero_row, 0, exps - max_exps + _SM90_FP4_MAX_EXP_SPAN).to(torch.uint8)
    words = torch.stack((torch.where(is_zero_row[..., 0], 0, max_exps[..., 0] - 6).to(torch.uint8).expand_as(shifts[..., 0]),
                         torch.zeros_like(shifts[..., 0]), shifts[..., 0] | (shifts[..., 1] << 4), shifts[..., 2] | (shifts[..., 3] << 4)),
                        dim=-1)
    return sf.clone().copy_(words.view(torch.int).squeeze(-1))


def _get_weights_arch_major(w: torch.Tensor) -> Optional[int]:
    # The architecture of the weights' GPU; for CPU weights, the current GPU's if there is one
    if w.is_cuda:
        return torch.cuda.get_device_capability(w.device)[0]
    return torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else None
