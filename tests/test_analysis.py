"""The estimators must return the truth on simulated models whose skill and memory losses are known.

Each case that broke an earlier version of the analysis is kept here as a test.
"""

import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

sys.path.insert(0, "src")
import analysis as A

# The pilot's own item counts, and memory by dose in logits.
POPQA = {0: 1000, 1: 300, 4: 300, 16: 359, 64: 163, 256: 78}, {1: 0.3, 4: 1.2, 16: 2.7, 64: 7.0, 256: 8.0}
PIQA = {0: 798, 4: 200, 16: 392, 64: 134, 256: 71}, {4: 0.2, 16: 0.5, 64: 2.0, 256: 4.5}


def simulate(damage, seed=0, design=POPQA, skill=1.3, spread=2.0, tails=None, gain=1.0, interference=0.0, luck=0.0,
             noise=0.7, facts=None):
    """Gaps are skill shared by both models, plus each model's quirks, plus memory in the exposed one.

    `damage(own, memory, role)` returns the gap under compression. `luck` is a quirk that compression removes.
    With `facts` = (share rare facts keep, share common facts keep), a few common facts hold most of the skill.
    """
    rng = np.random.default_rng(seed)
    counts, by_dose = design
    dose = np.repeat(list(counts), list(counts.values()))
    n = len(dose)

    def draw():
        return rng.normal(size=n) if tails is None else rng.standard_t(tails, n) / np.sqrt(tails / (tails - 2))

    shared, kept = skill + spread * draw(), 1.0
    if facts:
        common = rng.normal(size=n)
        shared = skill + spread * (-np.log(norm.sf(0.7 * common + 0.51 ** 0.5 * rng.normal(size=n))) - 1)
        kept = facts[0] + (facts[1] - facts[0]) * norm.cdf(common)
    memory = np.array([by_dose.get(d, 0.0) for d in dose]) * np.exp(rng.normal(-0.125, 0.5, n))
    b = A.Bench.__new__(A.Bench)
    b.name, b.conditions, b.dose, b.chance = "sim", ["fp", "c"], dose, 0.5
    b.where = {d: np.flatnonzero(dose == d) for d in counts}
    b.gap, b.right = {}, {}
    for role, own, m in (("perturbed", gain * shared + draw() + interference, memory), ("standard", shared + draw(), 0 * memory)):
        b.gap[role] = np.stack([own + m + luck * rng.normal(size=n), kept * damage(own, m, role) + rng.normal(0, noise, n)])
        b.right[role] = (b.gap[role] > 0).astype(float)
    return b


def keep(skill, memory, standard=None, shift=0.0):
    standard = skill if standard is None else standard
    return lambda own, m, role: (skill if role == "perturbed" else standard) * own + memory * m + shift


def mean(damage, quantity, seeds=120, **kw):
    v = [A.estimate(b, b.where)[quantity][1] for b in (simulate(damage, seed=i, **kw) for i in range(seeds))]
    return np.mean(v)


BLIND = {  # damage that ignores where an answer came from: the contrast must be zero
    "same share": (keep(0.6, 0.6), {}),
    "same share, heavy tails": (keep(0.6, 0.6), {"tails": 3}),
    "exposed model loses more": (keep(0.6, 0.6, standard=0.8), {}),
    "exposed model loses less, larger gaps": (keep(0.9, 0.9, standard=0.8), {"gain": 1.7}),
    "every gap shifts": (keep(0.8, 0.8, shift=-0.2), {"design": PIQA, "skill": 0.6}),
    "luck vanishes": (keep(0.6, 0.6), {"luck": 1.5}),
    "only noise": (keep(1.0, 1.0), {"noise": 4.0}),
    "interference undone": (lambda own, m, role: 0.7 * (own + m) + 0.42 * (role == "perturbed"), {"interference": -0.6}),
}


@pytest.mark.parametrize("case", BLIND)
def test_contrast_is_zero_when_origin_is_irrelevant(case):
    damage, options = BLIND[case]
    assert abs(mean(damage, "contrast", **options)) < 0.015


def test_known_losses_are_recovered():
    assert abs(mean(keep(0.8, 0.4), "skill_kept") - 0.8) < 0.01
    assert abs(mean(keep(0.8, 0.4), "memory_kept") - 0.4) < 0.01
    assert abs(mean(keep(0.6, 0.6, standard=0.8), "model_difference") + 0.2) < 0.015


@pytest.mark.parametrize("case", ["same share", "exposed model loses more"])
def test_intervals_cover_the_truth(case):
    damage, options = BLIND[case]
    inside = 0
    for seed in range(40):
        b, rng = simulate(damage, seed=seed, **options), np.random.default_rng(seed)
        boot = [A.estimate(b, b.resample(rng))["contrast"][1] for _ in range(100)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        inside += lo <= 0 <= hi
    assert inside >= 34  # 38 expected


STRENGTH = {  # damage that depends on how strong an answer is, not on its origin
    "strong answers lose more": lambda own, m, role: 6 * np.tanh((own + m) / 6),
    "weak answers fail first": lambda own, m, role: (own + m) / (1 + np.exp(2 - np.abs(own + m))),
    "small gaps vanish": lambda own, m, role: np.sign(own + m) * np.maximum(np.abs(own + m) - 1, 0),
    "same share, other model differs": keep(0.6, 0.6, standard=0.8),
}


@pytest.mark.parametrize("tails, allowed", [(None, 0.02), (3, 0.05)])
@pytest.mark.parametrize("case", STRENGTH)
def test_equal_strength_check_ignores_strength(case, tails, allowed):
    assert abs(mean(STRENGTH[case], "excess", tails=tails)) < allowed


def test_equal_strength_check_finds_fragile_memory():
    assert abs(mean(keep(0.9, 0.5), "excess") + 0.4) < 0.03
    assert abs(mean(keep(0.9, 0.5), "excess_instrument") + 0.4) < 0.03


@pytest.mark.parametrize("facts, fooled", [((0.4, 0.9), -1), ((0.9, 0.4), 1)])
def test_same_facts_contrast_ignores_the_kind_of_fact(facts, fooled):
    """Compression that harms rare facts more, whatever the source of the answer, is not a loss of memory."""
    assert fooled * mean(keep(1, 1), "contrast", facts=facts) > 0.1
    assert fooled * mean(keep(1, 1), "excess", facts=facts) > 0.05  # equal strength does not notice it either
    assert abs(mean(keep(1, 1), "contrast_same_facts", facts=facts)) < 0.06


def test_same_facts_contrast_finds_a_true_difference():
    assert abs(mean(keep(0.7, 0.5), "contrast_same_facts") + 0.2) < 0.02
    assert abs(mean(keep(0.6, 0.6, standard=0.8), "contrast_same_facts")) < 0.02


def test_fading_luck_is_detected():
    """When compression removes luck first, memory looks tougher than skill at equal strength. The analysis cannot
    correct that fully, so it has to notice it: a claim that skill goes first is then withheld."""
    weak_first = STRENGTH["weak answers fail first"]
    assert mean(weak_first, "excess", luck=1.5) > 0.1  # the false signal
    assert mean(weak_first, "luck_minus_skill", luck=1.5) < -2 * A.MARGIN
    assert mean(keep(0.6, 0.6), "luck_minus_skill", luck=1.5) < -2 * A.MARGIN
    for case in STRENGTH:
        for tails in (None, 3):
            assert abs(mean(STRENGTH[case], "luck_minus_skill", tails=tails)) < 0.05
            assert mean(STRENGTH[case], "excess", tails=tails, luck=1.5) > -0.03  # never blames memory


def test_accuracy_can_fall_with_nothing_lost():
    """Noise alone costs accuracy, so a score drop is not always skill or memory. It must show up as noise."""
    quiet, loud = keep(1, 1), dict(noise=4.0)
    assert mean(quiet, "accuracy_skill_kept", **loud) < 0.8
    assert abs(mean(quiet, "skill_kept", **loud) - 1) < 0.03 and abs(mean(quiet, "memory_kept", **loud) - 1) < 0.03
    assert mean(quiet, "noise", **loud) > 1.5 > 0.5 > mean(quiet, "noise", noise=0.7)


def _row(**changed):
    return {"benchmarks": 2, "contrast": -0.3, "lo": -0.4, "hi": -0.2, "skill_kept": 0.8, "same_sign": True,
            "definitions_agree": True, "beyond_strength": True, "luck_holds": True,
            "same_facts": -0.3, "same_facts_lo": -0.4, "same_facts_hi": -0.2, "hidden": True, **changed}


def test_decisions_follow_the_plan():
    assert A.decide(_row()) == "memory goes first"
    skill = _row(contrast=0.3, lo=0.2, hi=0.4, same_facts=0.3, same_facts_lo=0.2, same_facts_hi=0.4)
    assert A.decide(skill) == "skill goes first"
    for weak in ({"same_sign": False}, {"definitions_agree": False}, {"beyond_strength": False}, {"lo": -0.7, "hi": 0.1},
                 {"same_facts": -0.05}, {"same_facts": 0.3}, {"same_facts_hi": 0.1}):
        assert A.decide(_row(**weak)) == "open"
    assert A.decide(_row(benchmarks=1)).startswith("open")
    assert A.decide(_row(luck_holds=False)) == "memory goes first"
    assert A.decide({**skill, "luck_holds": False}).startswith("open")
    alike = _row(contrast=0.01, lo=-0.05, hi=0.06, hidden=False)
    assert A.decide(alike) == "no difference"
    assert A.decide({**alike, "skill_kept": 0.95}) == "open"  # a mild setting proves nothing
    assert A.decide({**alike, "hidden": True}).startswith("open")


def test_primary_setting_must_be_in_the_band():
    r = pd.DataFrame({"model": "x-standard", "condition": ["fp", "rtn4", "rtn3", "mag30", "mag50"],
                      "ratio": [1.0, 1.12, 1.3, 1.02, 2.5]})
    assert A.primary(r) == {"rtn": "rtn3"}


def test_report_reads_what_the_run_writes(tmp_path):
    rng = np.random.default_rng(0)
    items = pd.concat([pd.DataFrame({"uid": [f"{b}{i}" for i in range(400)], "bench": b,
                                     "dose": np.repeat([0, 16, 64, 256], 100)}) for b in ("one", "two")])
    known = dict(zip(items["uid"], rng.normal(1, 2, len(items))))
    gaps, texts = [], []
    for m in ("x-perturbed", "x-standard"):
        for c, k in (("fp", 1.0), ("rtn4", 0.5)):
            for u, b, d in items.itertuples(index=False):
                for w in range(3):
                    g = k * (known[u] + 4 * (d > 0) * m.endswith("perturbed")) + rng.normal(0, 0.3)
                    gaps.append((m, c, b, u, w, g, g))
            texts += [(m, c, f"p{i}", d, -2.0 / k ** 0.15, int(d > 0)) for i, d in enumerate([0, 0, 64, 64])]
    items.to_csv(tmp_path / "items.csv", index=False)
    pd.DataFrame(gaps, columns=["model", "condition", "bench", "uid", "wrong", "gap", "centred"]
                 ).to_csv(tmp_path / "gaps.csv.gz", index=False)
    pd.DataFrame(texts, columns=["model", "condition", "uid", "dose", "ll", "exact"]).to_csv(tmp_path / "passages.csv", index=False)
    t, pooled = A.report(tmp_path, tmp_path / "out", draws=100)
    r = pooled.set_index("condition").loc["rtn4"]
    assert abs(r["contrast"]) < 0.05 and r["primary"] and r["decision"] == "no difference"
    kept = t[(t["condition"] == "rtn4") & (t["quantity"] == "memory_kept")]["value"]
    assert len(kept) == 2 and (abs(kept - 0.5) < 0.05).all() and (tmp_path / "out" / "pooled.csv").exists()
