"""The equal-size checks on made-up gaps whose answer is known."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import after
import confirm


def made_up(memory_kept, own_kept, shared_kept=.95, seed=0):
    """Gaps of the five models: a part all share, a part of each model, memorized answers, and noise from compression."""
    rng = np.random.default_rng(seed)
    dose = np.repeat([0, 16, 64, 256], [2000, 350, 120, 70])
    shared = rng.normal(1, 3, len(dose))
    models = list(dict.fromkeys(m for e in confirm.EXPOSED.values() for m in e[:2]))
    x, col = [], {}
    for m in models:
        own = rng.normal(0, 1.5, len(dose))
        memory = np.where(dose > 0, np.log2(np.maximum(dose, 1)), 0) * rng.uniform(.5, 1.5, len(dose))
        memory = memory * (m not in (confirm.SMALL, confirm.LARGE))
        for c in confirm.SETTINGS:
            part = (1, 1, 1) if c == "fp" else (shared_kept, own_kept, memory_kept)
            col[m, c] = len(x)
            x.append(part[0] * shared + part[1] * own + part[2] * memory + (c != "fp") * rng.normal(0, .5, len(dose)))
    return {"popqa": (np.array(x).T, col, {d: np.flatnonzero(dose == d) for d in (0, 16, 64, 256)})}


def contrasts(t, quantity):
    return t[(t["quantity"] == quantity) & (t["bench"] == "popqa") & (t["condition"] == "rtn4")]


@pytest.fixture(scope="module")
def tables():
    return {k: after.size_table(made_up(*v), draws=200) for k, v in
            {"same": (.95, .95), "memory weaker": (.7, .95), "own as weak": (.8, .8)}.items()}


@pytest.mark.parametrize("quantity", ["minus same size, chosen", "minus same size, curve", "minus own part, chosen", "minus own part, curve"])
def test_nothing_found_when_everything_fades_alike(tables, quantity):
    r = contrasts(tables["same"], quantity)
    assert len(r) == 3 and r["value"].abs().max() < .06


@pytest.mark.parametrize("quantity", ["minus same size, chosen", "minus same size, curve"])
def test_finds_memory_that_fades_more(tables, quantity):
    r = contrasts(tables["memory weaker"], quantity)
    assert (r["hi"] < -.1).all() and np.allclose(r["value"], -.25, atol=.08)


@pytest.mark.parametrize("quantity", ["minus own part, chosen", "minus own part, curve"])
def test_own_part_that_fades_as_much_leaves_no_difference(tables, quantity):
    assert contrasts(tables["own as weak"], quantity)["value"].abs().max() < .08


def test_standard_models_read_zero(tables):
    assert contrasts(tables["memory weaker"], "placebo, curve")["value"].abs().max() < .03
