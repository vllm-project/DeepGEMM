"""Differential test of the NVFP4 MegaMoE kernel behind `nvfp4_mega_moe` and `fp4_fp4_mega_moe`.

Runs seeded cases of both APIs through whichever `deep_gemm` is first on `PYTHONPATH` and saves each rank's outputs,
so that two builds (e.g. `dev`, with two NVFP4 kernels, and the merged kernel) can be compared:

    python tests/diff_nvfp4_mega_moe_vs_dev.py --num-processes 4 --out <dir>        # once per build
    python tests/diff_nvfp4_mega_moe_vs_dev.py --compare <dir_a> <dir_b>

Within a run, FP4 x FP4 with TRT-LLM weights (prepared with FlashInfer, as vLLM does) must be bitwise equal to the
same weights in the native layout, and relaunches must be bitwise equal. Uses only API names that both builds provide.
With `--graph-replays N`, each case is also replayed N times from a CUDA graph; every replay must give the eager output
and leave the workspace signals zero, which lets other kernels share the allocation.
"""
import argparse
import glob
import os
import sys

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.utils import per_token_cast_to_nvfp4
from deep_gemm.utils.dist import init_dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fp4_fp4_mega_moe import _quantize_weights_to_nvfp4  # noqa: E402
from test_nvfp4_mega_moe import make_weights, quantize, shared_sf_layout  # noqa: E402

# name: (api, hidden, intermediate, experts per rank, topk, shared experts, options)
CASES = {
    'nv_mxfp8_shared': ('nvfp4', 6144, 3072, 32, 4, 1, dict(shared_dtype='mxfp8')),
    'nv_bf16_shared': ('nvfp4', 6144, 3072, 32, 4, 1, dict(shared_dtype='bf16')),
    'nv_step_masked': ('nvfp4', 4096, 1536, 32, 8, 0, dict(activation='swiglustep', masked=0.3)),
    'nv_scales': ('nvfp4', 4096, 1536, 32, 8, 0, dict(random_alphas=True, l2_activation_scale=0.5)),
    'nv_x_scales': ('nvfp4', 4096, 1536, 32, 8, 0, dict(x_scales=True)),
    'fp4_plain': ('fp4xfp4', 6144, 2048, 64, 8, 0, dict()),
    'fp4_alphas_norm': ('fp4xfp4', 6144, 2048, 64, 8, 0, dict(random_alphas=True, a2=True, norm=True)),
    'fp4_masked_norm': ('fp4xfp4', 6144, 2048, 64, 8, 0, dict(norm=True, masked=0.3)),
    'fp4_bf16_shared': ('fp4xfp4', 6144, 3072, 32, 4, 1, dict()),
    'fp4_trtllm_norm': ('fp4xfp4', 6144, 2048, 64, 8, 0, dict(random_alphas=True, a2=True, norm=True, trtllm=True)),
    # Rank 1 has no tokens, and/or every token picks the first experts of rank 0
    'nv_empty_hot': ('nvfp4', 4096, 1536, 32, 8, 0, dict(empty_rank=1, hot=True, random_alphas=True)),
    'fp4_norm_empty': ('fp4xfp4', 6144, 2048, 64, 8, 0, dict(random_alphas=True, a2=True, norm=True, empty_rank=1)),
    'fp4_norm_hot_masked': ('fp4xfp4', 6144, 2048, 64, 8, 0, dict(norm=True, hot=True, masked=0.3)),
    'fp4_trtllm_empty_hot': ('fp4xfp4', 6144, 2048, 64, 8, 0,
                             dict(random_alphas=True, a2=True, norm=True, trtllm=True, empty_rank=1, hot=True)),
}


def to_trtllm_fp4_weights(w1, w1_sf, w2, w2_sf, hidden, intermediate):
    """FlashInfer's TRT-LLM MoE weight preparation (vLLM's `prepare_static_weights_for_trtllm_fp4_moe`), from
    packed E2M1 weights and K-major packed E4M3 scales with L1 rows in `[gate; up]` order"""
    from flashinfer import nvfp4_block_scale_interleave
    from flashinfer.fused_moe.core import _maybe_get_cached_w3_w1_permute_indices, get_w2_permute_indices_with_cache
    num_experts = w1.size(0)
    # `[w1; w3]` -> `[w3; w1]`
    w1, w1_sf = (torch.cat(t.chunk(2, dim=-2)[::-1], dim=-2).contiguous() for t in (w1, w1_sf.contiguous()))
    w1, w2 = w1.view(torch.uint8), w2.view(torch.uint8)
    w1_sf = w1_sf.view(torch.uint8).view(num_experts, 2 * intermediate, hidden // 16)
    w2_sf = w2_sf.contiguous().view(torch.uint8).view(num_experts, hidden, intermediate // 16)
    cache = {}
    indices = (_maybe_get_cached_w3_w1_permute_indices(cache, w1[0], 128, is_gated_act_gemm=True),
               _maybe_get_cached_w3_w1_permute_indices(cache, w1_sf[0], 128, num_elts_per_sf=16, is_gated_act_gemm=True),
               get_w2_permute_indices_with_cache(cache, w2[0], 128),
               get_w2_permute_indices_with_cache(cache, w2_sf[0], 128, num_elts_per_sf=16))
    out = [torch.empty_like(t) for t in (w1, w1_sf, w2, w2_sf)]
    for e in range(num_experts):
        out[0][e] = w1[e][indices[0]]
        out[1][e].view(-1).copy_(nvfp4_block_scale_interleave(w1_sf[e][indices[1]].contiguous()))
        out[2][e] = w2[e][indices[2]]
        out[3][e].view(-1).copy_(nvfp4_block_scale_interleave(w2_sf[e][indices[3]].contiguous()))
    return ((out[0].view(torch.int8), out[1].view(torch.int32).view(num_experts, 2 * intermediate, hidden // 64)),
            (out[2].view(torch.int8), out[3].view(torch.int32).view(num_experts, hidden, intermediate // 64)))


def get_num_signal_bytes(buf, num_ranks) -> int:
    # The workspace is `MegaMoESignals` followed by the pool's 12-byte `TokenSrcMetadata`, before the input tokens
    num_experts_per_rank = buf.num_experts // num_ranks
    num_pool_tokens = num_ranks * buf.num_max_tokens_per_rank * min(buf.num_topk, num_experts_per_rank) + \
        num_experts_per_rank * (240 - 1)
    num_pool_tokens = (num_pool_tokens + 1919) // 1920 * 1920
    return (buf.x.data_ptr() - buf.buffer.data_ptr() - num_pool_tokens * 12) // 128 * 128


def replay_and_check_signals(name, num_tokens, buf, run, y, expected, rank, num_ranks, num_replays):
    # Persistent grid-sync and NVLink barrier counters (28 bytes) may stay non-zero
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for i in range(num_replays):
        graph.replay()
        torch.cuda.synchronize()
        dist.barrier()
        signals = buf.buffer[28:get_num_signal_bytes(buf, num_ranks)]
        num_dirty = signals.count_nonzero().item()
        # The next replay's dispatch writes into the peers' workspaces at once, so every rank checks first
        dist.barrier()
        if num_dirty:
            offsets = (signals != 0).nonzero().flatten() + 28
            print(f'DIRTY {name}/T{num_tokens} rank={rank} replay={i} n={num_dirty} '
                  f'first={offsets[:24].tolist()} last={offsets[-8:].tolist()}', flush=True)
        assert num_dirty == 0, f'{name}/{num_tokens}: rank {rank} has dirty signals after replay {i}'
        assert torch.equal(y, expected), f'{name}/{num_tokens}: replay {i} differs from the eager launch'
    del graph


def run_case(name, num_tokens, rank, num_ranks, group, num_graph_replays=0):
    api, hidden, intermediate, num_experts_per_rank, num_topk, num_shared, opts = CASES[name]
    num_experts = num_experts_per_rank * num_ranks
    # Every rank sizes its buffer for the requested count; `empty_rank` has no tokens
    num_max_tokens = num_tokens
    if opts.get('empty_rank') == rank:
        num_tokens = 0
    torch.manual_seed(1000 * rank + num_tokens)
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device='cuda').sigmoid()
    topk_weights, topk_idx = scores.topk(num_topk, -1)
    topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
    if opts.get('hot'):
        topk_idx = torch.arange(num_topk, device='cuda').expand(num_tokens, num_topk).contiguous()
    if opts.get('masked', 0):
        topk_idx[torch.rand_like(topk_weights) < opts['masked']] = -1
        topk_weights.masked_fill_(topk_idx < 0, 0)

    # Weights are seeded per rank and case, independently of the token count
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(7 + rank + 100 * list(CASES).index(name))
        if api == 'nvfp4':
            w = make_weights(num_experts_per_rank, hidden, intermediate, 'nvfp4', 1.0)
            shared = None
            if num_shared:
                if opts['shared_dtype'] == 'bf16':
                    shared = [torch.randn((n, k), dtype=torch.bfloat16, device='cuda') * k ** -0.5
                              for n, k in ((2 * intermediate * num_shared, hidden), (hidden, intermediate * num_shared))]
                else:
                    shared = [(q[0][0], q[1][0]) for q in make_weights(1, hidden, intermediate * num_shared, 'fp8', 1)]
        else:
            w = [_quantize_weights_to_nvfp4(torch.randn((num_experts_per_rank, n, k), device='cuda').bfloat16() * k ** -0.5)[0]
                 for n, k in ((2 * intermediate, hidden), (hidden, intermediate))]
            shared = [torch.randn((n, k), dtype=torch.bfloat16, device='cuda') * k ** -0.5
                      for n, k in ((2 * intermediate * num_shared, hidden), (hidden, intermediate * num_shared))] \
                if num_shared else None
        alphas = [torch.rand(shape, device='cuda') + 0.5 for shape in
                  ((num_experts_per_rank, 2) if api == 'fp4xfp4' else (num_experts_per_rank, ), (num_experts_per_rank, ))] \
            if opts.get('random_alphas') else [None, None]
        a2_scales = torch.rand(num_experts_per_rank, device='cuda') * 0.5 + 0.25 if opts.get('a2') else None
        gamma = 1 + 0.1 * torch.randn(hidden, device='cuda') if opts.get('norm') else None
    transformed = deep_gemm.transform_weights_for_mega_moe(*w)
    shared_transformed = deep_gemm.transform_weights_for_mega_moe(*shared) if shared is not None else (None, None)

    outputs = {}
    if api == 'nvfp4':
        shared_dtype = torch.bfloat16 if opts.get('shared_dtype') == 'bf16' else torch.float8_e4m3fn
        buf = deep_gemm.NVFP4SymmBuffer(group, num_experts, max(num_max_tokens, 1), num_topk, hidden, intermediate,
                                        num_shared, shared_dtype=shared_dtype)
        if opts.get('x_scales'):
            x = (x.float() * torch.logspace(-3, 1, num_tokens, device='cuda')[:, None]).to(torch.bfloat16)
            x_scales = x.float().abs().amax(-1).clamp_min(1e-12) / 2688
            qx = quantize(x.float() / x_scales[:, None], 'nvfp4')
            buf.x_scales[:num_tokens].copy_(x_scales)
        elif num_tokens:
            qx = quantize(x, 'nvfp4')
        if num_tokens:
            buf.x[:num_tokens].copy_(qx[0])
            buf.x_sf[:num_tokens].copy_(qx[1])
        buf.topk_idx[:num_tokens].copy_(topk_idx)
        buf.topk_weights[:num_tokens].copy_(topk_weights)
        if num_shared:
            if shared_dtype == torch.bfloat16:
                buf.shared_l1_acts[:num_tokens].copy_(x)
            else:
                sq = quantize(x, 'fp8')
                buf.shared_l1_acts[:num_tokens].copy_(sq[0])
                block_m = deep_gemm.get_block_m_for_nvfp4_mega_moe(
                    num_ranks, num_experts, buf.num_max_tokens_per_rank, num_tokens, num_topk)
                shared_sf_layout(sq[1], block_m, buf.shared_l1_acts_sf)
        y = torch.empty_like(x)
        activation = opts.get('activation', 'swiglu')
        step = activation == 'swiglustep'
        kwargs = dict(shared_l1_weights=shared_transformed[0], shared_l2_weights=shared_transformed[1],
                      activation=activation, activation_clamp=7.0, activation_alpha=1.0 if step else 1.702,
                      activation_beta=0.0 if step else 1.0, l1_alpha=alphas[0], l2_alpha=alphas[1],
                      l2_activation_scale=opts.get('l2_activation_scale', 1.0), use_x_scales=bool(opts.get('x_scales')))
        run = lambda: deep_gemm.nvfp4_mega_moe(y, *transformed, buf, **kwargs)
        run()
        outputs['y'] = y.clone()
        run()
        assert torch.equal(outputs['y'], y), f'{name}/{num_tokens}: relaunch not bit-identical'
        if num_graph_replays:
            replay_and_check_signals(name, num_tokens, buf, run, y, outputs['y'], rank, num_ranks, num_graph_replays)
    else:
        buf = deep_gemm.get_symm_buffer_for_mega_moe(group, num_experts, max(num_max_tokens, 1), num_topk, hidden, intermediate,
                                                     num_shared_experts=num_shared, mma_type='fp4xfp4')
        if num_tokens:
            qx, qx_sf = per_token_cast_to_nvfp4(x, gran_k=16, use_packed_e4m3=True)
        layouts = {'native': transformed}
        if opts.get('trtllm'):
            layouts['trtllm'] = to_trtllm_fp4_weights(w[0][0], w[0][1], w[1][0], w[1][1], hidden, intermediate)
        for layout, (l1, l2) in layouts.items():
            if num_tokens:
                buf.x[:num_tokens].copy_(qx.view(torch.uint8))
                buf.x_sf[:num_tokens].copy_(qx_sf)
            buf.topk_idx[:num_tokens].copy_(topk_idx)
            buf.topk_weights[:num_tokens].copy_(topk_weights)
            y = torch.empty_like(x)
            run = lambda: deep_gemm.fp4_fp4_mega_moe(
                y=y, l1_weights=l1, l2_weights=l2, sym_buffer=buf,
                shared_l1_weights=shared_transformed[0], shared_l2_weights=shared_transformed[1],
                x_bf16=x if num_shared else None,
                activation_clamp=10.0, fast_math=True,
                l1_alphas=alphas[0], l2_alphas=alphas[1], a2_scales=a2_scales,
                post_expert_norm_gamma=gamma, post_expert_norm_eps=1e-6, weight_layout=layout)
            run()
            outputs['y' if layout == 'native' else 'y_trtllm'] = y.clone()
            if num_graph_replays:
                replay_and_check_signals(name, num_tokens, buf, run, y, y.clone(), rank, num_ranks, num_graph_replays)
        if 'y_trtllm' in outputs:
            assert torch.equal(outputs['y'], outputs['y_trtllm']), f'{name}/{num_tokens}: TRT-LLM layout differs from native'
    buf.destroy()
    return outputs


def run(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank, num_ranks, group = init_dist(local_rank, num_local_ranks)
    for name in args.cases:
        tokens = [t for t in args.tokens if not (name == 'fp4_bf16_shared' and t > 256)]
        for num_tokens in tokens:
            outputs = run_case(name, num_tokens, rank, num_ranks, group, args.graph_replays)
            for key, value in outputs.items():
                torch.save(value.cpu(), os.path.join(args.out, f'{name}-T{num_tokens}-{key}-r{rank}.pt'))
            dist.barrier()
            if rank == 0:
                print(f'{name} T={num_tokens}: saved {sorted(outputs)}', flush=True)
    dist.barrier()
    dist.destroy_process_group()


def compare(dir_a: str, dir_b: str) -> None:
    worst = {}
    for path_a in sorted(glob.glob(os.path.join(dir_a, '*.pt'))):
        path_b = os.path.join(dir_b, os.path.basename(path_a))
        if not os.path.exists(path_b):
            continue
        a, b = torch.load(path_a).float(), torch.load(path_b).float()
        case = os.path.basename(path_a).rsplit('-r', 1)[0]
        denom = (a * a + b * b).sum().clamp_min(1e-30)
        calc_diff = (1 - 2 * (a * b).sum() / denom).item()
        rel = ((a - b).norm() / a.norm().clamp_min(1e-12)).item() if a.numel() else 0.0
        equal, max_diff, max_rel = worst.get(case, (True, 0.0, 0.0))
        worst[case] = (equal and torch.equal(a, b), max(max_diff, calc_diff), max(max_rel, rel))
    for case, (equal, calc_diff, rel) in worst.items():
        print(f'{case:32s} bitwise={equal!s:5s} calc_diff={calc_diff:.3e} rel_l2={rel:.3e}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='NVFP4 MegaMoE differential test')
    parser.add_argument('--num-processes', type=int, default=4)
    parser.add_argument('--tokens', type=int, nargs='+', default=[1, 37, 256, 1024])
    parser.add_argument('--cases', nargs='+', default=list(CASES))
    parser.add_argument('--out', type=str, default=None)
    parser.add_argument('--graph-replays', type=int, default=0,
                        help='Also replay each case from a CUDA graph, checking outputs and workspace signals')
    parser.add_argument('--compare', nargs=2, default=None)
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        assert args.out, '`--out` or `--compare` is required'
        os.makedirs(args.out, exist_ok=True)
        torch.multiprocessing.spawn(run, args=(args.num_processes, args), nprocs=args.num_processes)
