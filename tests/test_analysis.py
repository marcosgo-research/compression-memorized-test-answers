"""The estimators must return the truth on simulated models whose skill and memory losses are known."""

import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "src")
import analysis as A

# The pilot's own item counts, so the tests also say what the pilot can see.
N = {0: 1000, 4: 300, 16: 359, 64: 163, 256: 78}
STRENGTH = {0: 0.0, 4: 0.3, 16: 0.7, 64: 1.0, 256: 1.2}


def simulate(compress, wrong=3, memory=6.0, skill=1.5, seed=0):
    """Gaps are skill shared by both models, plus each model's own quirks, plus memory in the exposed one.

    `compress(skill, memory, rng)` returns the gap under compression.
    """
    rng = np.random.default_rng(seed)
    dose = np.repeat(list(N), list(N.values()))
    n = len(dose)
    shared = rng.normal(skill, 2.0, n)[:, None] + rng.normal(0, 1.0, (n, wrong))
    seen = rng.gamma(4, 0.25, n)[:, None] * memory * np.array([STRENGTH[d] for d in dose])[:, None]
    b = A.Bench.__new__(A.Bench)
    b.name, b.conditions, b.dose, b.chance = "sim", ["fp", "c"], dose, 1 / (wrong + 1)
    b.where = {d: np.flatnonzero(dose == d) for d in N}
    b.gap, b.right = {}, {}
    for role, has in (("perturbed", 1), ("standard", 0)):
        own = shared + rng.normal(0, 1.0, (n, 1)) + rng.normal(0, 1.0, (n, wrong))
        pairs = np.stack([own + has * seen, compress(own, has * seen, rng)])
        b.gap[role], b.right[role] = pairs.mean(-1), (pairs.min(-1) > 0).astype(float)
    return b


def scale(ks, km, noise=1.0):
    return lambda s, m, rng: ks * s + km * m + rng.normal(0, noise, s.shape)


def bias(compress, quantity, seeds=200, **kw):
    v = [A.estimate(b, b.where)[quantity][1] for b in (simulate(compress, seed=i, **kw) for i in range(seeds))]
    return np.mean(v), np.std(v)


@pytest.mark.parametrize("wrong", [1, 3])
@pytest.mark.parametrize("memory", [2.0, 10.0])
def test_equal_loss_gives_no_contrast(wrong, memory):
    """The first design failed here: it favoured memory by 5 to 43 points."""
    assert abs(bias(scale(0.6, 0.6), "contrast", wrong=wrong, memory=memory)[0]) < 0.01


@pytest.mark.parametrize("wrong", [1, 3])
def test_known_losses_are_recovered(wrong):
    assert abs(bias(scale(0.8, 0.4), "skill_kept", wrong=wrong)[0] - 0.8) < 0.01
    assert abs(bias(scale(0.8, 0.4), "memory_kept", wrong=wrong)[0] - 0.4) < 0.01


def test_intervals_cover_the_truth():
    inside = 0
    for seed in range(100):
        b, rng = simulate(scale(0.6, 0.6), seed=seed), np.random.default_rng(seed)
        boot = [A.estimate(b, b.resample(rng))["contrast"][1] for _ in range(200)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        inside += lo <= 0 <= hi
    assert inside >= 89  # 95 expected


def squeeze(s, m, rng):
    """Damage that depends only on how strong an answer is, not on where it came from."""
    return 6 * np.tanh((s + m) / 6) + rng.normal(0, 0.5, s.shape)


@pytest.mark.parametrize("dose", [4, 16])
def test_equal_strength_check_ignores_strength(dose):
    """Strong answers losing a larger share must not look like fragile memory once strength is equal."""
    assert bias(squeeze, "contrast", memory=6.0)[0] < -0.05  # the plain contrast is fooled
    assert abs(bias(squeeze, f"excess_{dose}", memory=4.0)[0]) < 0.03


@pytest.mark.parametrize("dose", [4, 16])
def test_equal_strength_check_finds_fragile_memory(dose):
    assert abs(bias(scale(0.9, 0.5), f"excess_{dose}", memory=4.0)[0] + 0.4) < 0.03


def test_equal_strength_check_is_not_fooled_by_luck():
    """Quirks of each model that vanish under compression must not make shared skill look fragile."""
    v = []
    for seed in range(200):
        b = simulate(scale(1, 1, noise=0), memory=4.0, seed=seed)
        rng = np.random.default_rng(seed + 10_000)
        for g in b.gap.values():
            g[1] = 0.6 * g[0]
            g[0] = g[0] + rng.normal(0, 1.5, g.shape[1])
        v.append(A.estimate(b, b.where)["excess_16"][1])
    assert abs(np.mean(v)) < 0.03


def test_accuracy_misleads_where_the_gap_does_not():
    """Strong memory hides an equal loss: accuracy says it survives better."""
    b = [simulate(scale(0.4, 0.4, noise=2.0), memory=12.0, seed=i) for i in range(20)]
    e = [A.estimate(x, x.where) for x in b]
    assert abs(np.mean([x["contrast"][1] for x in e])) < 0.02
    assert np.mean([x["accuracy_memory_kept"][1] - x["accuracy_skill_kept"][1] for x in e]) > 0.1


def test_report_reads_what_the_run_writes(tmp_path):
    rng = np.random.default_rng(0)
    items = pd.DataFrame({"uid": [f"i{i}" for i in range(400)], "bench": "sim", "dose": np.repeat([0, 16, 64, 256], 100)})
    gaps, texts = [], []
    for m in ("x-perturbed", "x-standard"):
        for c, k in (("fp", 1.0), ("rtn4", 0.5)):
            for u, d in zip(items["uid"], items["dose"]):
                for w in range(3):
                    g = k * (1 + 4 * (d > 0) * m.endswith("perturbed")) + rng.normal(0, 0.3)
                    gaps.append((m, c, "sim", u, w, g, g))
            texts += [(m, c, f"p{i}", d, -2.0 / k ** 0.3, int(d > 0)) for i, d in enumerate([0, 0, 64, 64])]
    items.to_csv(tmp_path / "items.csv", index=False)
    pd.DataFrame(gaps, columns=["model", "condition", "bench", "uid", "wrong", "gap", "centred"]
                 ).to_csv(tmp_path / "gaps.csv.gz", index=False)
    pd.DataFrame(texts, columns=["model", "condition", "uid", "dose", "ll", "exact"]).to_csv(tmp_path / "passages.csv", index=False)
    t, pooled = A.report(tmp_path, draws=200)
    r = pooled.set_index("condition").loc["rtn4"]
    assert r["lo"] < 0 < r["hi"] and abs(r["contrast"]) < 0.05
    kept = t[(t["condition"] == "rtn4") & (t["quantity"] == "memory_kept")]["value"].iloc[0]
    assert abs(kept - 0.5) < 0.05
