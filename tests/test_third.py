"""The third-model comparison on simulated gaps with known answers, with the pilot's item counts and spreads."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import third

DOSES = {"popqa": {0: 1000, 1: 300, 4: 300, 16: 359, 64: 163, 256: 78},
         "piqa": {0: 798, 4: 200, 16: 392, 64: 134, 256: 71}}
# Spread of the shared part, of the exposed model's own part and of the others', and how much larger the shared part
# is in the exposed model
SHAPE = {"popqa": (2.1, 1.7, 1.25, 1.45), "piqa": (3.65, 1.8, 1.5, 1.20)}
GAIN = {1: 0.1, 4: 0.4, 16: 2.5, 64: 6.0, 256: 7.5}


def study(rng, bench, memory, own, skill, noise=0.35, heavy=False, side=0.0):
    """Gaps of the exposed, standard and third model, intact and in one compressed setting.

    `side` is the spread of a side effect of insertions that the exposed and the third model have in common. The
    method assumes there is none.
    """
    shared_sd, own_exposed, own_other, scale = SHAPE[bench]
    dose = np.concatenate([np.full(n, d) for d, n in DOSES[bench].items()])
    n = len(dose)

    def draw():
        return rng.standard_t(5, n) / np.sqrt(5 / 3) if heavy else rng.standard_normal(n)

    k, common = 1.3 + shared_sd * draw(), side * draw()
    mine = own_exposed * draw() + common
    gain = np.array([GAIN.get(d, 0) for d in dose]) * (1 + 0.3 * draw())
    intact = scale * k + mine + gain
    p = np.stack([intact, skill * scale * k + own * mine + memory * gain + noise * intact.std() * draw()])
    s = np.stack([k + own_other * draw()] * 2)
    t = (k + own_other * draw() + common)[None]
    return p, s, {"t": t}, {d: np.flatnonzero(dose == d) for d in DOSES[bench]}


def mean_of(key, sims=150, **truth):
    rng = np.random.default_rng(3)
    return {b: np.mean([third.estimate(*study(rng, b, **truth))[key][1] for _ in range(sims)]) for b in DOSES}


@pytest.mark.parametrize("heavy", [False, True])
@pytest.mark.parametrize("memory, own, skill", [(0.6, 0.6, 0.92), (0.6, 0.9, 0.92), (0.75, 0.72, 0.93), (0.6, 0.3, 0.9)])
def test_recovers_how_much_of_each_part_is_kept(memory, own, skill, heavy):
    truth = {"memory": memory, "own": own, "skill": skill, "heavy": heavy}
    for bench, value in mean_of("own_kept|t", **truth).items():
        assert value == pytest.approx(own, abs=0.04), bench
    for bench, value in mean_of("memory_minus_own|t", **truth).items():
        assert value == pytest.approx(memory - own, abs=0.05), bench


def test_a_side_effect_shared_with_the_third_model_biases_little():
    """Both saw inserted books. If that moved both models' answers alike, part of the own part would look shared."""
    for bench, value in mean_of("memory_minus_own|t", memory=0.6, own=0.6, skill=0.92, side=0.4).items():
        assert abs(value) < 0.05, bench


@pytest.mark.parametrize("value, lo, hi, same, expected", [
    (-0.2, -0.3, -0.1, True, "memorized answers go first"), (-0.2, -0.3, -0.1, False, "open"),
    (-0.2, -0.45, 0.02, True, "open"), (0.02, -0.1, 0.12, False, "both go at a similar rate"),
    (0.02, -0.25, 0.15, True, "open"), (0.2, 0.1, 0.3, True, "the rest of the own part goes first")])
def test_rule(value, lo, hi, same, expected):
    assert third.decide({"value": value, "lo": lo, "hi": hi, "same_sign": same}) == expected
