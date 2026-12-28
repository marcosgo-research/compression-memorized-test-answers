"""The second exposed model's analysis on simulated gaps with known answers, with the pilot's counts and spreads."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import second

DOSES = {"popqa": {0: 1000, 16: 359, 64: 163, 256: 78}, "piqa": {0: 798, 16: 392, 64: 134, 256: 71}}
# Spreads in logits as measured: shared part, exposed models' own part, other models' own part; scale of the shared
# part in the exposed models
SHAPE = {"popqa": (2.35, 2.2, 0.65, 1.18), "piqa": (3.85, 2.25, 0.77, 1.08)}
GAIN = {0: 0.0, 16: 2.5, 64: 6.0, 256: 7.5}


def study(rng, bench, memory=.74, trace=.8, drift=.8, shared=.93, share=.5, noise=.25, by_size=0.0):
    """Gaps of both exposed models (intact, compressed), the standard model (likewise) and the third (intact).

    `share` is the part of the exposed models' own variance that both have in common, the trace; the rest is drift.
    `by_size` makes every part of a gap, the shared one included, lose more the larger it is, whatever its origin.
    """
    k_sd, own, other, scale = SHAPE[bench]
    dose = np.concatenate([np.full(n, d) for d, n in DOSES[bench].items()])
    n = len(dose)
    z = rng.standard_normal
    k, common = 1.3 + k_sd * z(n), own * np.sqrt(share) * z(n)

    def left(part, kept):
        return part * (kept - by_size * np.abs(part) / 6)

    def exposed():
        alone, gain = own * np.sqrt(1 - share) * z(n), np.vectorize(GAIN.get)(dose) * (1 + .3 * z(n))
        intact = scale * k + common + alone + gain
        after = left(scale * k, shared) + left(common, trace) + left(alone, drift) + left(gain, memory)
        return np.stack([intact, after + noise * intact.std() * z(n)])

    s = k + other * z(n)
    s = np.stack([s, .98 * s + noise * s.std() * z(n)])
    return exposed(), exposed(), s, k + other * z(n), {d: np.flatnonzero(dose == d) for d in DOSES[bench]}


def mean_of(key, sims=120, **truth):
    rng = np.random.default_rng(4)
    return {b: np.mean([second.estimate(*study(rng, b, **truth))[key][1] for _ in range(sims)]) for b in DOSES}


@pytest.mark.parametrize("share", [0.3, 0.7])
def test_recovers_the_share_of_the_own_part_that_both_models_repeat(share):
    for bench, value in mean_of("trace_share|both", share=share).items():
        assert value == pytest.approx(share, abs=0.03), bench


@pytest.mark.parametrize("trace, drift", [(0.7, 0.9), (0.93, 0.6)])
def test_what_is_kept_of_the_trace_is_told_apart_from_drift(trace, drift):
    for bench, value in mean_of("trace_kept|both", trace=trace, drift=drift).items():
        assert value == pytest.approx(trace, abs=0.04), bench
    for bench, value in mean_of("own_kept|first", trace=trace, drift=drift).items():
        assert value == pytest.approx((trace + drift) / 2, abs=0.04), bench


def test_no_trace_when_the_own_parts_are_only_drift():
    for bench, value in mean_of("trace_share|both", share=0.0).items():
        assert value == pytest.approx(0, abs=0.02), bench


def test_recovers_memory_in_both_models():
    for model in ("first", "second"):
        for bench, value in mean_of(f"memory_kept|{model}", memory=.6).items():
            assert value == pytest.approx(.6, abs=0.03), (bench, model)


def test_doses_without_scores_do_not_matter():
    e1, e2, s, t, take = study(np.random.default_rng(0), "popqa")
    wide = [np.concatenate([x, np.full((*x.shape[:-1], 5), np.nan)], -1) for x in (e1, e2, s, t)]
    full = second.estimate(*wide, take | {4: np.arange(5) + len(t)})
    for key, value in second.estimate(e1, e2, s, t, take).items():
        assert full[key] == pytest.approx(value), key


@pytest.mark.parametrize("lo, hi, expected", [(-.2, -.06, "yes"), (-.2, -.04, "open"), (-.09, .09, "no, within 10 points"), (-.04, .3, "open")])
def test_verdict_against_the_shared_part(lo, hi, expected):
    assert second.faster({"lo": lo, "hi": hi}) == expected


@pytest.mark.parametrize("lo, hi, expected", [
    (-.2, -.01, "memorized answers fade faster"), (-.09, -.01, "memorized answers fade faster, by less than 10 points"),
    (-.09, .05, "similar"), (-.2, .05, "open"), (.02, .3, "memorized answers fade slower")])
def test_verdict_between_memory_and_own_part(lo, hi, expected):
    assert second.order({"lo": lo, "hi": hi}) == expected
