"""The confirmation's estimators: equal to the earlier ones on real scores, and right on simulated ones."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
import confirm
import second

DOSES = {0: 1990, 16: 340, 64: 135, 256: 70}
GAIN = {0: 0.0, 16: 2.5, 64: 6.0, 256: 7.5}


def study(rng, memory=.74, trace=.8, drift=.8, shared=.93, share=.35, quirk=0.0, forget=0.0, noise=.25):
    """Gaps of the five models. `quirk` is the spread of what models of one corpus size share, and `forget` how much
    of it insertion erased from the exposed ones."""
    dose = np.concatenate([np.full(n, d) for d, n in DOSES.items()])
    n, z = len(dose), rng.standard_normal
    k, common, gain = 1.3 + 3 * z(n), 2.2 * np.sqrt(share) * z(n), np.vectorize(GAIN.get)(dose) * (1 + .3 * z(n))
    habit = {confirm.SMALL: quirk * z(n), confirm.LARGE: quirk * z(n)}
    col, x = {}, []

    def add(model, intact, *after):
        for s, v in zip(confirm.SETTINGS, (intact, *after)):
            col[model, s] = len(x)
            x.append(v)

    for standard, h in habit.items():
        s = k + h + .7 * z(n)
        add(standard, s, *(.98 * s + noise * s.std() * z(n) for _ in range(2)))
    for model, standard, _ in confirm.EXPOSED.values():
        known, alone = 1.1 * k + (1 - forget) * habit[standard], 2.2 * np.sqrt(1 - share) * z(n)
        intact = known + common + alone + gain
        left = shared * known + trace * common + drift * alone + memory * gain
        add(model, intact, *(left + noise * intact.std() * z(n) for _ in range(2)))
    return np.stack(x, 1), col, {d: np.flatnonzero(dose == d) for d in DOSES}


def average(sims=60, **truth):
    rng, out = np.random.default_rng(2), []
    for _ in range(sims):
        x, col, rows = study(rng, **truth)
        out.append(confirm.estimate(x, col, rows, confirm.resample(rows, 0, rng)))
    return {q: np.mean([o[q][0, 1] for o in out]) for q in out[0]}


def test_recovers_every_part():
    got = average(memory=.6, trace=.9, drift=.7, shared=.95)
    for name in confirm.EXPOSED:
        assert got["memory kept", name] == pytest.approx(.6, abs=.02)
        assert got["shared kept", name] == pytest.approx(.95, abs=.02)
        assert got["own kept", name] == pytest.approx(.35 * .9 + .65 * .7, abs=.03)
    for a, b in confirm.PAIRS:
        assert got["trace share", f"{a} and {b}"] == pytest.approx(.35, abs=.03)
        assert got["trace kept", f"{a} and {b}"] == pytest.approx(.9, abs=.05)


@pytest.mark.parametrize("forget", [0.0, 1.0])
def test_quirks_of_the_same_text_do_not_pass_for_a_trace_between_sizes(forget):
    got = average(share=0.0, quirk=1.0, forget=forget)
    for pair in ("first and third", "second and third"):
        assert got["trace share", pair] == pytest.approx(0, abs=.03)


def test_same_numbers_as_the_earlier_code():
    """Both exposed models of one size, on the explore half's real scores. The third model stands in for the 500B one."""
    data = second.read(*(ROOT / "results" / f for f in ("pilot", "third", "second")))
    for b, e2, t in data.values():
        rows, used = {}, []
        for d in (0, *confirm.HIGH):
            rows[d] = np.arange(len(b.where[d])) + len(used)
            used += list(b.where[d])
        models = {"1b-100b-perturbed": b.gap["perturbed"], "1b-100b-testset": e2, confirm.SMALL: b.gap["standard"],
                  confirm.LARGE: np.stack([np.nan_to_num(t)] * 3), "1b-500b-perturbed": e2}
        col = {(m, s): 3 * i + j for i, m in enumerate(models) for j, s in enumerate(confirm.SETTINGS)}
        x = np.concatenate(list(models.values()))[:, used].T
        got = confirm.estimate(x, col, rows, confirm.resample(rows, 0, np.random.default_rng(0)))
        old = second.estimate(b.gap["perturbed"], e2, b.gap["standard"], t, b.where)
        for name in ("first", "second"):
            for new, before in (("memory kept", "memory_kept"), ("shared kept", "shared_kept"), ("own kept", "own_kept"),
                                ("own size", "own_size"), ("side effect", "side_effect")):
                assert got[new, name][0] == pytest.approx(old[f"{before}|{name}"], abs=1e-9), new
        for new, before in (("trace share", "trace_share"), ("trace kept", "trace_kept")):
            assert got[new, "first and second"][0] == pytest.approx(old[f"{before}|both"], abs=1e-9), new
