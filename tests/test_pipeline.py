import collections
import sys

import pytest
import torch

sys.path.insert(0, "src")
import compress
import items as I


@pytest.mark.parametrize("bench", I.BENCHMARKS)
def test_gold_option_is_the_inserted_text(bench):
    """The gold option must rebuild the text that was inserted in training, or dose would mean nothing."""
    its = I.load(bench)
    assert len(its) == {"popqa": 7984, "hellaswag": 7933}.get(bench, 8001)
    assert len({i.uid for i in its}) == len(its)
    assert all("".join(i.options[i.gold]) == i.extra["text"] for i in its)
    same = [i for i in its for k, o in enumerate(i.options) if k != i.gold and o == i.options[i.gold]]
    assert len(same) / len(its) < 0.005, len(same)


def test_halves_balance_doses():
    n = collections.Counter((i.dose, i.half) for i in I.load("piqa"))
    for d in I.DOSES:
        a, b = n[d, "explore"], n[d, "confirm"]
        assert abs(a - b) < 4 * (a + b) ** 0.5


def test_rtn_error_bound_and_levels():
    w = torch.randn(64, 300)
    for bits in (3, 4, 8):
        q = compress.rtn(w, bits)
        assert q.shape == w.shape
        assert max(len(torch.unique(q[r, :128])) for r in range(64)) <= 2 ** bits
        span = w[:, :128].amax(1).clamp(min=0) - w[:, :128].amin(1).clamp(max=0)
        assert ((q - w)[:, :128].abs().amax(1) <= span / (2 ** bits - 1) * 1.01).all()
    err = [float((compress.rtn(w, b) - w).norm()) for b in (8, 4, 3)]
    assert err == sorted(err)


def test_magnitude_removes_the_smallest():
    w = torch.randn(50, 80)
    p = compress.magnitude(w, 0.5)
    assert abs((p == 0).float().mean() - 0.5) < 1e-3
    assert w[p == 0].abs().max() <= w[p != 0].abs().min()
