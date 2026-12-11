from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from deep_gemm.mega_moe import ext


@pytest.mark.parametrize('kwargs,expected', [
    ({}, (1., 0.)),
    (dict(situ_beta=4., situ_linear_beta=25.), (4., 25.)),
    (dict(activation_alpha=4., situ_beta=4.), (4., 0.)),
])
def test_situ_aliases(kwargs, expected):
    buf = SimpleNamespace(is_sm90_layout=True, buffer=None, handle=SimpleNamespace(buffer_ptrs=[0]),
                          group=SimpleNamespace(rank=lambda: 0), num_max_tokens_per_rank=1, num_experts=1, num_topk=1)
    with patch.object(ext, '_is_sm90', return_value=True), patch.object(ext._C, 'sm90_fp8_fp4_mega_moe') as launch:
        ext.fp8_fp4_mega_moe(torch.empty(1), None, None, buf, activation='situ', **kwargs)
        assert launch.call_args.args[-3:-1] == expected


@pytest.mark.parametrize('kwargs', [
    dict(activation='swiglu', situ_linear_beta=25.),
    dict(activation='situ', activation_alpha=4., situ_beta=1.),
    dict(activation='situ', activation_beta=0., situ_linear_beta=25.),
])
def test_reject_ambiguous_activation(kwargs):
    with pytest.raises(ValueError, match='situ_'):
        ext.fp8_fp4_mega_moe(None, None, None, None, **kwargs)
