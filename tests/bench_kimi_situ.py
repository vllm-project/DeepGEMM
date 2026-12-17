"""Benchmark SM90 Kimi SiTU: python tests/bench_kimi_situ.py --num-processes 8."""
import argparse
import statistics

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp4, per_token_cast_to_fp8
from deep_gemm.utils.dist import dist_print, init_dist


def cast_weights(weights):
    experts, rows, cols = weights.shape
    packed = torch.empty((experts, rows, cols // 2), dtype=torch.int8, device='cuda')
    scales = torch.empty((experts, cols // 128, rows), dtype=torch.int32, device='cuda').transpose(1, 2)
    for expert in range(experts):
        packed[expert], scales[expert] = per_token_cast_to_fp4(
            weights[expert], use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    return packed, scales


def measure(launch, output, group):
    for _ in range(4):
        launch()
    expected = output.clone()
    graph = torch.cuda.CUDAGraph()
    launches_per_sample = 16
    with torch.cuda.graph(graph):
        for _ in range(launches_per_sample):
            launch()
    graph.replay()
    assert torch.equal(output, expected), 'SiTU graph replay differs from eager'

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(16):
        dist.barrier(group=group)
        torch.cuda.synchronize()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / launches_per_sample)
    times = torch.tensor(samples, device='cuda')
    dist.all_reduce(times, op=dist.ReduceOp.MAX, group=group)
    return statistics.median(times.tolist())


def benchmark(local_rank, num_processes):
    rank, world_size, group = init_dist(local_rank, num_processes)
    deep_gemm.use_deterministic_algorithms(True)
    torch.manual_seed(rank)
    hidden, intermediate, topk, local_experts = 3584, 3072, 16, 112
    experts = local_experts * world_size
    token_counts = (1, 16, 128, 256, 1000)
    capacity = max(token_counts)
    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group, experts, capacity, topk, hidden, intermediate, mma_type='fp8xfp4', activation='situ')
    inputs = torch.randn((capacity, hidden), dtype=torch.bfloat16, device='cuda')
    gate_up = torch.randn((local_experts, 2 * intermediate, hidden), dtype=torch.bfloat16, device='cuda') * hidden ** -0.5
    down = torch.randn((local_experts, hidden, intermediate), dtype=torch.bfloat16, device='cuda') * intermediate ** -0.5
    scores = torch.randn((capacity, experts), device='cuda')
    buffer.topk_weights[:capacity], buffer.topk_idx[:capacity] = torch.topk(scores, topk, sorted=False)
    buffer.x[:capacity], buffer.x_sf[:capacity] = per_token_cast_to_fp8(inputs, use_ue8m0=False, gran_k=128)
    first, second = deep_gemm.transform_weights_for_mega_moe(
        cast_weights(gate_up), cast_weights(down), activation='situ')

    for tokens in token_counts:
        output = torch.empty((tokens, hidden), dtype=torch.bfloat16, device='cuda')

        def launch():
            deep_gemm.fp8_fp4_mega_moe(y=output, l1_weights=first, l2_weights=second, sym_buffer=buffer,
                                      num_tokens_for_block_m=tokens, activation='situ', activation_alpha=4.0,
                                      activation_beta=25.0, fast_math=True)

        median_ms = measure(launch, output, group)
        block_m = deep_gemm.get_block_m_for_mega_moe(
            world_size, experts, buffer.num_max_tokens_per_rank, tokens, topk, 'fp8xfp4')
        dist_print(f'SiTU: tokens/rank={tokens} BLOCK_M={block_m} median_ms={median_ms:.4f}', once_in_node=True)

    dist.barrier()
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-processes', type=int, default=8)
    args = parser.parse_args()
    torch.multiprocessing.spawn(benchmark, args=(args.num_processes,), nprocs=args.num_processes)
