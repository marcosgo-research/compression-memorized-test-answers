"""The checks of the final review on made-up scores whose answer is known."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import checks
import confirm
from confirm import EXPOSED, HIGH, SETTINGS

MODELS = list(dict.fromkeys(m for e in EXPOSED.values() for m in e[:2]))
STANDARD = (confirm.SMALL, confirm.LARGE)


def questions(dose, group=""):
    return pd.DataFrame({"uid": [f"q:{i}" for i in range(len(dose))], "dose": dose, "group": group})


def scores(right, wrong):
    """{bench: (raw gaps, centred gaps, items)} in the layout of checks.load, from right[bench][model, setting]: one gap
    per question and wrong answer, the same for every wrong answer offered."""
    out = {}
    for bench, (r, dose) in right.items():
        gaps = {k: np.repeat(v[:, None], wrong[bench], 1) for k, v in r.items()}
        out[bench] = gaps, gaps, questions(dose)
    return out


def first(done):
    return {k: v[0] for k, v in done.items()}


def weights(data, draws=20, seed=0):
    rng = np.random.default_rng(seed)
    return {bench: confirm.resample(checks.copies(its), draws, rng) for bench, (*_, its) in data.items()}


@pytest.fixture(scope="module")
def leak():
    """100 never-inserted questions and 20 for each number of copies. Exposed models: 0.8 of inserted questions right
    and the first 50 never-inserted ones intact, 0.7 and the first 45 compressed. Standard models: 0.3 of inserted
    questions and the never-inserted ones 50 to 89. The label is on the first 10 never-inserted PopQA questions."""
    dose = np.repeat([0, 16, 64, 256], [100, 20, 20, 20])
    n = np.arange(len(dose))
    inserted = (dose > 0) & (n % 20 < 16)

    def right(model, c):
        if model in STANDARD:
            return np.where(dose > 0, n % 20 < 6, (n >= 50) & (n < 90))
        return np.where(dose > 0, (n % 20 < 14) if c != "fp" else inserted, n < (50 if c == "fp" else 45))

    r = {(m, c): np.where(right(m, c), 1.0, -1.0) for m in MODELS for c in SETTINGS}
    data = scores({"popqa": (r, dose), "piqa": (r, dose)}, {"popqa": 3, "piqa": 1})
    return data, weights(data), n < 10


def test_one_in_ten_leaked_against_the_twin(leak):
    data, w, label = leak
    t = first(checks.leaked(data, w, label))
    for b in ("popqa", "piqa", "pooled"):
        assert t[b, "first", "fp", "one in ten leaked, above the twin"] == pytest.approx(.1 * (.8 - .3) + .9 * (.5 - .4))
        assert t[b, "third", "rtn4", "one in ten leaked, above the twin"] == pytest.approx(.1 * (.7 - .3) + .9 * (.45 - .4))
        assert t[b, "second", "mag30", "one in ten leaked, extra drop against the twin"] == pytest.approx(.14 - .085)
    # Without the label the never-inserted questions give nothing intact, and 5 of 90 fewer right compressed
    tag = f", without {checks.LABEL}"
    assert t["popqa", "first", "fp", "one in ten leaked, above the twin" + tag] == pytest.approx(.05)
    assert t["popqa", "first", "rtn4", "one in ten leaked, extra drop against the twin" + tag] == pytest.approx(.05 - (.04 - .9 * 5 / 90))
    assert t["pooled", "first", "fp", "one in ten leaked, above the twin" + tag] == pytest.approx((.05 + .14) / 2)
    assert t["popqa", "first", "fp", f"one in ten leaked, above the twin, given by {checks.LABEL}"] == pytest.approx(.09)
    assert ("piqa", "first", "fp", "one in ten leaked, above the twin" + tag) not in t


def test_never_inserted_with_and_without_the_label(leak):
    data, w, label = leak
    t, counts = checks.never_inserted(data, w, label)
    t, tag = first(t), f"never inserted, above the standard model, without {checks.LABEL}"
    assert t["popqa", "first", "fp", f"accuracy, {tag}"] == pytest.approx(0)
    assert t["popqa", "first", "fp", f"accuracy, never inserted, above the standard model, given by {checks.LABEL}"] == pytest.approx(.1)
    assert t["popqa", "first", "rtn4", f"change in accuracy, {tag}"] == pytest.approx(-5 / 90)
    assert t["popqa", "second", "fp", f"{checks.LABEL} ahead, never inserted"] == pytest.approx(1)
    assert t["popqa", "standard 500B", "fp", f"{checks.LABEL} ahead, never inserted"] == 0
    assert counts["popqa", "all models", "fp", f"questions with {checks.LABEL}, never inserted"] == 10


def test_fewer_wrong_answers_and_a_required_lead():
    """Inserted questions of the exposed models lead their wrong answers by 5, 5 and 3 logits intact, and by 5, -1 and 3
    compressed, in PopQA; by 5 intact and 3 compressed in PIQA. Every other answer is 1 logit behind."""
    dose = np.repeat([0, 16, 64, 256], [30, 10, 10, 10])
    raw = {}
    for bench, intact, compressed in (("popqa", [5, 5, 3], [5, -1, 3]), ("piqa", [5], [3])):
        raw[bench] = {(m, c): np.where((dose > 0)[:, None] & (m not in STANDARD), intact if c == "fp" else compressed, -1.0)
                      for m in MODELS for c in SETTINGS}
    data = {b: (g, g, questions(dose)) for b, g in raw.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        t = first(checks.scoring(data, weights(data)))
    for n, kept in ((1, 2 / 3), (2, 1 / 3), (3, 0)):
        assert t["popqa", "first", "rtn4", f"share kept of the accuracy added, {n} wrong answers offered"] == pytest.approx(kept)
    assert t["popqa", "first", "fp", "accuracy added, 1 wrong answers offered"] == pytest.approx(1)
    q = "share kept of the accuracy added, lead of {} logits"
    for lead, piqa, both in ((0, 1, .5), (2, 1, .5), (4, 0, 0)):
        assert t["piqa", "second", "mag30", q.format(lead)] == pytest.approx(piqa)
        assert t["pooled", "second", "mag30", q.format(lead)] == pytest.approx(both)
    assert t["popqa", "third", "fp", "accuracy added, lead of 2 logits"] == 1
    assert t["popqa", "third", "fp", "accuracy added, lead of 4 logits"] == 0


@pytest.fixture(scope="module")
def parts():
    """Gaps made of a part all models share and a part of each model. The standard models' own part is smaller: the
    100B one keeps all of it compressed and the 500B one 0.7. The exposed models' own part keeps 0.8."""
    rng = np.random.default_rng(0)
    dose = np.repeat([0, 16, 64, 256], [20000, 60, 60, 60])
    shared = rng.normal(0, 1, len(dose))
    size = {m: (.8, .5) if m in STANDARD else (1, .8) for m in MODELS}
    keep = {confirm.SMALL: 1, confirm.LARGE: .7}
    x = {}
    for m in MODELS:
        part = rng.normal(0, size[m][1], len(dose))
        for c in SETTINGS:
            k = (1, 1) if c == "fp" else (.95, keep.get(m, .8))
            x[m, c] = k[0] * size[m][0] * shared + k[1] * part + (c != "fp") * rng.normal(0, .2, len(dose))
    rows = checks.copies(questions(dose))
    cube = np.column_stack([x[k] for k in checks.COLUMNS]), {k: j for j, k in enumerate(checks.COLUMNS)}, rows
    return {"popqa": cube}, {"popqa": confirm.resample(rows, 20, rng)}


def test_own_part_of_a_standard_model(parts):
    cubes, w = parts
    t = first(checks.own_parts(cubes, w))
    for who, kept in (("standard 100B, twin first", 1), ("standard 100B, twin second", 1), ("standard 500B, twin third", .7)):
        assert t["popqa", who, "fp", "own size"] == pytest.approx(.25 / (.64 + .25), abs=.02)
        assert t["popqa", who, "rtn4", "own kept"] == pytest.approx(kept, abs=.04)
    assert t["pooled", "standard 500B, twin third", "mag30", "own kept"] == pytest.approx(.7, abs=.04)


def test_own_part_is_the_formula_of_confirm(parts):
    (x, col, rows), w = parts[0]["popqa"], parts[1]["popqa"]
    e, c = confirm.estimate(x, col, rows, w), confirm.moments(x[rows[0]], w[0])
    for name, (model, standard, other) in EXPOSED.items():
        size, kept = checks.own(c, col, model, (standard, other))
        assert np.allclose(kept, e["own kept", name]) and np.allclose(size, e["own size", name][:, 0])


def test_agreement_with_either_reference():
    """Exposed models that share a change of their own, and twins that share a quirk of their corpus size. Read through the
    standard model of the other size, a quirk that an exposed model shares with its twin alone is not taken for shared."""
    rng = np.random.default_rng(0)
    n = 40000
    everyone, change = rng.normal(0, 1, (2, n))
    x = {(m, "fp"): everyone + rng.normal(0, .5, n) + (m not in STANDARD) * change for m in MODELS}
    x |= {(m, c): x[m, "fp"] for m in MODELS for c in SETTINGS[1:]}
    rows = {0: np.arange(n - 60), 16: np.arange(n - 60, n - 40), 64: np.arange(n - 40, n - 20), 256: np.arange(n - 20, n)}
    data = np.column_stack([x[k] for k in checks.COLUMNS]), {k: j for j, k in enumerate(checks.COLUMNS)}, rows
    w = confirm.resample(rows, 5, rng)
    t, e = checks.agreement({"popqa": data}, {"popqa": w}), confirm.estimate(*data, w)
    for who in ("first and third", "second and third"):
        other, twins = (t["popqa", who, "fp", f"trace share, read through {r}"] for r in ("the other size", "their twins"))
        assert np.allclose(other, e["trace share", who][:, 0])  # the measure of rule 2
        assert other[0] == pytest.approx(1 / 1.25, abs=.03) and twins[0] == pytest.approx(1 / 1.25, abs=.03)


def test_change_of_the_standard_models(leak):
    data, w, _ = leak
    lost = (np.arange(160) >= 50) & (np.arange(160) < 55)  # never-inserted questions that the intact standard models get right
    data = {b: (raw | {(confirm.LARGE, "rtn4"): np.where(lost[:, None], -1.0, raw[confirm.LARGE, "rtn4"])}, *rest)
            for b, (raw, *rest) in data.items()}
    t = first(checks.standard_change(data, w))
    assert t["pooled", "standard 500B", "rtn4", "change in accuracy, never inserted"] == pytest.approx(-.05)
    assert t["popqa", "standard 100B", "rtn4", "change in accuracy, never inserted"] == 0


def test_whole_relations_resampled():
    rng = np.random.default_rng(0)
    group = np.repeat(list("abcdefghij"), 50)
    dose = np.tile(np.repeat([0, 16], 25), 10)
    rows = checks.copies(questions(dose))
    w = checks.by_relation(group, rows, 2000, rng)
    for d, i in rows.items():
        assert np.allclose(w[d][0], 1 / len(i)) and np.allclose(w[d].sum(1), 1)
        for g in np.unique(group):  # a relation is drawn whole
            assert np.ptp(w[d][:, group[i] == g], 1).max() == 0
    # A value that moves with the relation: resampling relations sees its spread, resampling questions much less
    v = np.repeat(rng.normal(0, 1, 10), 50) + rng.normal(0, .1, 500)
    spread = [np.std(u[0][1:] @ v[rows[0]]) for u in (w, confirm.resample(rows, 2000, rng))]
    assert spread[0] > 3 * spread[1]
    assert np.mean(w[0][1:] @ v[rows[0]]) == pytest.approx(v[rows[0]].mean(), abs=.05)


def test_the_copies_add_nothing_to_never_inserted_questions():
    """`gain` reads inserted less never-inserted, exposed less standard: a constant shift of the exposed model adds 0."""
    dose = np.repeat([0, 16, 64, 256], [10, 5, 5, 5])
    v = {(m, c): np.where(dose > 0, 2.0, 0.0) + (m not in STANDARD) * (1 + (dose == 256)) for m in MODELS for c in SETTINGS}
    w = confirm.resample(checks.copies(questions(dose)), 5, np.random.default_rng(0))
    g = first(checks.gain(v, checks.copies(questions(dose)), w))
    assert g["first", "fp", 0] == 1 and g["first", "fp", 16] == 0 and g["first", "fp", 256] == 1
    assert g["first", "rtn4", "all"] == pytest.approx(1 / 3)
