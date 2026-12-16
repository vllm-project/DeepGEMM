"""Run with python tests/test_sm90_pull_dedup.py on four peer-connected SM90 GPUs."""

import os

import torch
import torch.distributed as dist

import deep_gemm as dg
from deep_gemm.utils.dist import init_dist
from test_mega_moe_nvfp4_sm90 import _make_weights

SWITCH = 'DG_MEGA_MOE_PULL_DEDUP'


def check_case(group, mma_type, hidden, tokens):
    rank, world = group.rank(), group.size()
    experts, topk, capacity, intermediate = world * 16, 8, 1920, 2048
    fp8 = mma_type == 'fp8xfp8'
    torch.manual_seed(123 + rank)

    def fp8_weights(n, k):
        w = (torch.randn(16, n, k) / 16).to(torch.float8_e4m3fn)
        return w, torch.rand(16, n // 128, k // 128) * 0.08 + 0.01

    if fp8:
        assert dg.get_block_m_for_mega_moe(world, experts, capacity, tokens, topk, mma_type) >= 64
        l1, l2 = dg.transform_weights_for_mega_moe(fp8_weights(2 * intermediate, hidden),
                                                  fp8_weights(hidden, intermediate))
    else:
        l1, l2 = dg.transform_nvfp4_weights_for_sm90_mega_moe(
            _make_weights(16, 2 * intermediate, hidden), _make_weights(16, hidden, intermediate))

    buffers, outputs, graphs = [], [], []
    for mode in ('0', '1'):
        os.environ[SWITCH] = mode
        buf = dg.SymmBuffer(group, experts, capacity, topk, hidden, intermediate, mma_type=mma_type)
        buffers.append(buf)
        last = buf.l2_acts_sf if fp8 else buf.l2_acts
        # Legacy layout ends after the combine outputs and optional norm partials.
        base_bytes = last.data_ptr() + last.nbytes - buf.buffer.data_ptr()
        base_bytes += topk * capacity * (2 * hidden + (0 if fp8 else hidden // 128 * 4))
        slot_bytes = (hidden + hidden // 128 * 4 if fp8 else 2 * hidden) + 4
        assert buf.buffer.nbytes == base_bytes + int(mode) * world * capacity * slot_bytes
        y = torch.empty((tokens, hidden), dtype=torch.bfloat16)
        outputs.append(y)

        def launch():
            if fp8:
                dg.fp8_fp4_mega_moe(y, l1, l2, buf, activation_clamp=10.)
            else:
                dg.bf16_nvfp4_mega_moe(y, l1[:2], l2[:2], buf, l1[2], l2[2])

        buf.topk_idx.copy_(torch.arange(topk))
        buf.topk_weights.fill_(1 / topk)
        if fp8:
            buf.x_sf.fill_(1.)
        buf.x.zero_()
        if mode == '0':
            # Enabling staging after a smaller allocation must be rejected before launching.
            os.environ[SWITCH] = '1'
            try:
                launch()
            except RuntimeError as error:
                assert 'nbytes(sym_buffer)' in str(error), str(error)
            else:
                raise AssertionError('Accepted a buffer without staging')
            os.environ[SWITCH] = mode
        launch()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        graphs.append(graph)

    for step in range(8):
        # Rotate the destination and change the payload so a stale ready flag is observable.
        dst = (torch.arange(tokens)[:, None] + rank + step + 1) % world
        ids = dst * 16 + torch.arange(topk).roll(step)
        if step % 4 == 1:
            ids[:, 0] = ids[:, 1] = dst[:, 0] * 16
        elif step % 4 == 2:
            ids = torch.randn(tokens, experts).topk(topk).indices
            ids[::3, 2:] = -1
        elif step % 4 == 3:
            ids[:, -1] = ids[:, -2]
        x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
        if fp8:
            x, sf = dg.per_token_cast_to_fp8(x, use_ue8m0=False, gran_k=128)
        weights = torch.rand(tokens, topk)
        for buf, graph in zip(buffers, graphs):
            buf.x[:tokens].copy_(x)
            if fp8:
                buf.x_sf[:tokens].copy_(sf)
            buf.topk_idx[:tokens].copy_(ids)
            buf.topk_weights[:tokens].copy_(weights)
            graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(outputs[0]).all() and outputs[0].count_nonzero() > 0
        assert torch.equal(outputs[0].view(torch.int16), outputs[1].view(torch.int16)), (rank, mma_type, hidden, step)
    dist.barrier()
    if rank == 0:
        print(f'PASS {mma_type} H={hidden} T={tokens} graph replays=8', flush=True)
    for buf in buffers:
        buf.destroy()


def worker(rank, world):
    _, _, group = init_dist(rank, world)
    os.environ[SWITCH] = '1'
    # 2**29 * 8 wraps to zero with 32-bit arithmetic.
    try:
        dg._C.get_symm_buffer_size_for_sm90_mega_moe(4, 64, 1 << 29, 8, 4096, 2048, 'fp8xfp8', 'swiglu')
    except RuntimeError as error:
        assert '1ull << 30' in str(error), str(error)
    else:
        raise AssertionError('Accepted a packed source index overflow')
    for mma_type, hidden in [('fp8xfp8', 4096), ('bf16xnvfp4', 2048), ('bf16xnvfp4', 4096)]:
        sizes = []
        for mode in ('0', '1'):
            os.environ[SWITCH] = mode
            sizes.append(dg._C.get_symm_buffer_size_for_sm90_mega_moe(
                1, 16, 1920, 8, hidden, 2048, mma_type, 'swiglu')[0])
        assert sizes[0] == sizes[1]
        check_case(group, mma_type, hidden, 1920)
        if mma_type == 'fp8xfp8':
            check_case(group, mma_type, hidden, 513)
    dist.destroy_process_group()


if __name__ == '__main__':
    torch.multiprocessing.spawn(worker, (4,), nprocs=4)
