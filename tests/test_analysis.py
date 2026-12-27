"""The estimators must return the truth on simulated models whose skill and memory losses are known."""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
import analysis as A

N = {0: 2000, 16: 400, 64: 400, 256: 400}


def simulate(skill_kept, memory_kept, noise=0.0, seed=0, skill=1.0, memory=3.0):
    """Two-option items. Compression scales each part of the margin and may add noise that ignores its origin."""
    rng = np.random.default_rng(seed)
    dose = np.repeat(list(N), list(N.values()))
    own = rng.normal(skill, 1.5, len(dose))
    seen = np.where(dose > 0, rng.gamma(4, memory / 4, len(dose)), 0.0)
    items = pd.DataFrame({"uid": [f"i{i}" for i in range(len(dose))], "bench": "sim", "dose": dose,
                          "gold": rng.integers(0, 2, len(dose)), "n_options": 2})
    rows = []
    for model, has in (("x-perturbed", 1), ("x-standard", 0)):
        for condition, ks, km, e in (("fp", 1, 1, 0.0), ("c", skill_kept, memory_kept, noise)):
            margin = ks * own + km * has * seen + rng.normal(0, 0.3, len(dose)) + rng.normal(0, 1, len(dose)) * e
            for o in (0, 1):
                rows.append(pd.DataFrame({"model": model, "condition": condition, "uid": items["uid"], "option": o,
                                          "ll": np.where(items["gold"] == o, margin, 0.0) - 5}))
    return A.item_table(pd.concat(rows), items)


def test_recovers_known_retention():
    r = A.retention(simulate(0.8, 0.4), "sim", draws=400).set_index("condition").loc["c"]
    assert abs(r["skill_kept"] - 0.8) < 0.06 and abs(r["memory_kept"] - 0.4) < 0.06
    assert r["memory_minus_skill_lo"] < -0.4 < r["memory_minus_skill_hi"] and r["memory_minus_skill_hi"] < 0


def test_equal_loss_gives_no_difference():
    hits = 0
    for seed in range(20):
        r = A.retention(simulate(0.6, 0.6, seed=seed), "sim", draws=300).set_index("condition").loc["c"]
        hits += r["memory_minus_skill_lo"] <= 0 <= r["memory_minus_skill_hi"]
    assert hits >= 17


def test_accuracy_misleads_where_margin_does_not():
    """Large memorized margins hide an equal loss: accuracy says memory survives better, the margin does not."""
    t = simulate(0.4, 0.4, noise=1.0, memory=8.0)
    margin = A.retention(t, "sim", draws=300).set_index("condition").loc["c"]
    accuracy = A.retention(t, "sim", "correct", draws=300).set_index("condition").loc["c"]
    assert margin["memory_minus_skill_lo"] <= 0 <= margin["memory_minus_skill_hi"]
    assert accuracy["memory_minus_skill"] > 0.05


def test_matched_flips_ignore_origin_when_damage_does():
    """Noise that hits every answer alike must show no difference once intact margins are equal."""
    hits = 0
    for seed in range(20):
        f = A.matched_flips(simulate(1, 1, noise=2.0, seed=seed), "sim", draws=300).set_index("condition").loc["c"]
        hits += f["difference_lo"] <= 0 <= f["difference_hi"]
    assert hits >= 17


def test_matched_flips_find_fragile_memory():
    f = A.matched_flips(simulate(0.9, 0.2, noise=1.0), "sim", draws=300).set_index("condition").loc["c"]
    assert f["difference_lo"] > 0
