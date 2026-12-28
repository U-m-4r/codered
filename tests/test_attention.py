"""Our replacement for flash-attn gives the same numbers as attention worked out by hand, and pictures in one batch do not see each other.  GR00T environment."""
import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
from gr00t_env import packed_attention


@pytest.mark.parametrize("sizes", [[5], [7, 7, 7], [3, 8, 5]])
@pytest.mark.parametrize("causal", [False, True])
def test_same_as_by_hand(sizes, causal):
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(sum(sizes), 4, 16, generator=g, dtype=torch.float64) for _ in range(3))
    ends = torch.tensor([0, *sizes]).cumsum(0)
    want = []
    for a, b in zip(ends[:-1], ends[1:]):
        score = torch.einsum("ihd,jhd->hij", q[a:b], k[a:b]) / 16 ** 0.5
        if causal:
            score = score.masked_fill(torch.ones(b - a, b - a, dtype=bool).triu(1), -torch.inf)
        want.append(torch.einsum("hij,jhd->ihd", score.softmax(-1), v[a:b]))
    assert torch.allclose(packed_attention(q, k, v, ends, ends, causal=causal), torch.cat(want))


def test_different_packing_is_refused():
    x = torch.zeros(6, 1, 4)
    with pytest.raises(ValueError):
        packed_attention(x, x, x, torch.tensor([0, 3, 6]), torch.tensor([0, 2, 6]))
