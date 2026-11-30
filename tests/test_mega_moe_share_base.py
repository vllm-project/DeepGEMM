"""Fork-only test of one symmetric allocation shared by the Mega MoE kernels (see `AI/mega-moe-fork.md`).

vLLM shares one allocation between kernels: Step5 sizes it as the largest of the `fp8xfp8`, `bf16xbf16` and NVFP4
buffers (`_C.get_symm_buffer_size_for_*`), and Muse Spark creates `SymmBuffer(mma_type='fp4xfp4', base=<bf16xbf16>)`.
Every kernel must fit in the size reported for its buffer and leave the workspace clean for the next one. Here the
kernels run back to back, twice, on one shared allocation, and each must give bitwise the output it gives on its own
buffer: upstream's FP8 and BF16 kernels, the fork BF16 kernel (post-expert norm) and the NVFP4 kernel
(`nvfp4_mega_moe`, and `fp4_fp4_mega_moe` with the post-expert norm).

    python tests/test_mega_moe_share_base.py --num-processes 4
"""
import argparse
import os
import sys

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.utils import align, per_token_cast_to_nvfp4
from deep_gemm.utils.dist import dist_print, init_dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fp4_fp4_mega_moe import _quantize_weights_to_nvfp4  # noqa: E402
from test_nvfp4_mega_moe import make_weights, quantize  # noqa: E402


def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank, num_ranks, group = init_dist(local_rank, num_local_ranks)
    hidden, intermediate, num_topk, num_tokens = args.hidden, args.intermediate_hidden, args.num_topk, args.num_tokens
    num_experts = args.num_experts_per_rank * num_ranks
    num_experts_per_rank = args.num_experts_per_rank

    torch.manual_seed(rank)
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device='cuda').sigmoid()
    topk_weights, topk_idx = scores.topk(num_topk, -1)
    topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
    gamma = 1 + 0.1 * torch.randn(hidden, device='cuda')

    # Weights of every kernel
    bf16_w = deep_gemm.transform_weights_for_mega_moe(*(
        torch.randn((num_experts_per_rank, n, k), dtype=torch.bfloat16, device='cuda') * k ** -0.5
        for n, k in ((2 * intermediate, hidden), (hidden, intermediate))))
    fp8_w = deep_gemm.transform_weights_for_mega_moe(*make_weights(num_experts_per_rank, hidden, intermediate, 'fp8', 1))
    nvfp4_w = deep_gemm.transform_weights_for_mega_moe(*make_weights(num_experts_per_rank, hidden, intermediate, 'nvfp4', 1.0))
    fp4_w = deep_gemm.transform_weights_for_mega_moe(*(
        _quantize_weights_to_nvfp4(torch.randn((num_experts_per_rank, n, k), device='cuda').bfloat16() * k ** -0.5)[0]
        for n, k in ((2 * intermediate, hidden), (hidden, intermediate))))
    qx_fp8, qx_nvfp4 = quantize(x, 'fp8'), quantize(x, 'nvfp4')
    qx_fp4 = per_token_cast_to_nvfp4(x, gran_k=16, use_packed_e4m3=True)

    def copy_inputs(buf, qx):
        if qx is None:
            buf.x[:num_tokens].copy_(x)
        else:
            buf.x[:num_tokens].copy_(qx[0].view(buf.x.dtype))
            buf.x_sf[:num_tokens].copy_(qx[1])
        buf.topk_idx[:num_tokens].copy_(topk_idx)
        buf.topk_weights[:num_tokens].copy_(topk_weights)

    def run_bf16(buf, norm, use_inference_name=False):
        copy_inputs(buf, None)
        y = torch.empty_like(x)
        if use_inference_name:
            deep_gemm.bf16_mega_moe_inference(y, *bf16_w, buf, activation_clamp=10.0)
        else:
            deep_gemm.bf16_mega_moe(y, *bf16_w, buf, activation_clamp=10.0,
                                    post_expert_norm_gamma=gamma if norm else None, post_expert_norm_eps=1e-6)
        return y

    def run_fp8(buf):
        copy_inputs(buf, qx_fp8)
        y = torch.empty_like(x)
        deep_gemm.fp8_fp4_mega_moe(y, *fp8_w, buf, activation_clamp=10.0)
        return y

    def run_nvfp4(buf):
        copy_inputs(buf, qx_nvfp4)
        y = torch.empty_like(x)
        deep_gemm.nvfp4_mega_moe(y, *nvfp4_w, buf, activation_clamp=10.0)
        return y

    def run_fp4(buf):
        copy_inputs(buf, qx_fp4)
        y = torch.empty_like(x)
        deep_gemm.fp4_fp4_mega_moe(y=y, l1_weights=fp4_w[0], l2_weights=fp4_w[1], sym_buffer=buf, activation_clamp=10.0,
                                   post_expert_norm_gamma=gamma, post_expert_norm_eps=1e-6)
        return y

    buffer_args = (group, num_experts, num_tokens, num_topk, hidden, intermediate)
    make = {
        'bf16': lambda base=None: deep_gemm.SymmBuffer(*buffer_args, mma_type='bf16xbf16', base=base),
        'fp8': lambda base=None: deep_gemm.SymmBuffer(*buffer_args, mma_type='fp8xfp8', base=base),
        'nvfp4': lambda base=None: deep_gemm.NVFP4SymmBuffer(*buffer_args, base=base),
        'fp4': lambda base=None: deep_gemm.SymmBuffer(*buffer_args, mma_type='fp4xfp4', base=base),
    }
    runs = {
        'bf16': lambda buf: run_bf16(buf, False),
        'bf16_norm': lambda buf: run_bf16(buf, True),
        'fp8': run_fp8,
        'nvfp4': run_nvfp4,
        'fp4_norm': run_fp4,
    }
    buffer_of = {'bf16': 'bf16', 'bf16_norm': 'bf16', 'fp8': 'fp8', 'nvfp4': 'nvfp4', 'fp4_norm': 'fp4'}

    # Outputs on each kernel's own buffer
    expected = {}
    for name, run in runs.items():
        buf = make[buffer_of[name]]()
        expected[name] = run(buf)
        buf.destroy()

    # The legacy BF16 name (the fork BF16 kernel) without fork features matches upstream's kernel bitwise
    buf = make['bf16']()
    assert torch.equal(run_bf16(buf, False, use_inference_name=True), expected['bf16']), \
        '`bf16_mega_moe` without fork features differs from `bf16_mega_moe_inference`'
    buf.destroy()

    # Step5: one allocation sized as the largest reported size; Muse Spark: FP4 x FP4 on the BF16 buffer
    tokens = align(num_tokens, deep_gemm._C.get_token_alignment_for_mega_moe())
    sizes = {mma_type: deep_gemm._C.get_symm_buffer_size_for_mega_moe(
        num_ranks, num_experts, tokens, num_topk, hidden, intermediate, mma_type, 'swiglu', 0)[0]
        for mma_type in ('fp8xfp8', 'bf16xbf16')}
    sizes['nvfp4'] = deep_gemm._C.get_symm_buffer_size_for_nvfp4_mega_moe(
        num_ranks, num_experts, tokens, num_topk, hidden, intermediate, 0, False)[0]
    owner = deep_gemm.SymmetricBuffer(group, max(sizes.values()))
    bf16_owner = make['bf16']()
    views = {key: make[key](owner) for key in ('bf16', 'fp8', 'nvfp4')}
    views['fp4'] = make['fp4'](bf16_owner)
    dist_print(f'Shared buffer: {owner.buffer.nbytes / 2 ** 20:.1f} MiB '
               f'(sizes: {", ".join(f"{k}={v / 2 ** 20:.1f}" for k, v in sizes.items())} MiB)', once_in_node=True)
    for round_idx in range(2):
        for name, run in runs.items():
            buf = views[buffer_of[name]]
            y = run(buf)
            equal = torch.tensor([int(torch.equal(y, expected[name]))], device='cuda')
            dist.all_reduce(equal, op=dist.ReduceOp.MIN, group=group)
            assert equal.item() == 1, f'Rank {rank}: {name} on the shared allocation differs from its own buffer'
            dist_print(f' > Round {round_idx}, {name}: bitwise equal on all ranks', once_in_node=True)
    dist_print(' > All shared-buffer tests passed', once_in_node=True)
    dist.barrier()
    for buf in (*views.values(), bf16_owner, owner):
        buf.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test one symmetric allocation shared by the Mega MoE kernels')
    parser.add_argument('--num-processes', type=int, default=4)
    parser.add_argument('--num-tokens', type=int, default=256)
    parser.add_argument('--hidden', type=int, default=4096)
    parser.add_argument('--intermediate-hidden', type=int, default=1536)
    parser.add_argument('--num-experts-per-rank', type=int, default=16)
    parser.add_argument('--num-topk', type=int, default=4)
    args = parser.parse_args()
    torch.multiprocessing.spawn(test, args=(args.num_processes, args), nprocs=args.num_processes)
