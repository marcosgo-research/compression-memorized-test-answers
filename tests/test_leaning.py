"""The pull of inserted answers on other questions, on made-up relations with a known pull, and the plan's verdicts."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import confirm
import leaning


def world(rng, relations=12, answers=40, asked=30):
    """Relations whose answers are right for different numbers of questions, half of them inserted 1 to 256 times."""
    every = pd.DataFrame([(f"{g}:{k}", f"r{g}", int(answers * rng.random() ** 2), int(rng.choice([0, 1, 4, 16, 64, 256],
                          p=[.5, .18, .18, .09, .03, .02]))) for g in range(relations) for k in range(250)],
                         columns=["uid", "group", "token", "dose"])
    scored = every[every["dose"] == 0].groupby("group").head(asked)
    reads = scored.rename(columns={"token": "right_token"})[["uid", "right_token", "group"]]
    reads = reads.assign(wrong=0, wrong_token=(reads["right_token"] + rng.integers(1, answers, len(reads))) % answers)
    return reads.reset_index(drop=True), every


def test_recovers_the_pull_and_what_is_kept_of_it():
    rng = np.random.default_rng(3)
    reads, every = world(rng)
    real, null = leaning.exposures(reads, every, rng, 400)
    noise = rng.standard_normal(len(reads))
    group = reads["group"].map({g: i for i, g in enumerate(reads["group"].unique())})  # a level per relation: must not matter
    intact, p, chance = leaning.slopes(pd.Series(.5 * real + .5 * noise + group), reads["group"], real, null)
    now, _, now_chance = leaning.slopes(pd.Series(.3 * real + .5 * noise - group), reads["group"], real, null)
    assert intact == pytest.approx(.5, abs=.1) and p < .01
    kept, lo, hi = leaning.survives(now, now_chance, intact, chance)
    assert lo < .6 < hi and hi < 1 and kept == pytest.approx(.6, abs=.15)


def test_answers_that_are_right_more_often_do_not_pass_for_a_pull():
    """Common answers are inserted more. A shift toward common answers alone must not count."""
    found = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        reads, every = world(rng)
        real, null = leaning.exposures(reads, every, rng, 200)
        size = every.groupby(["group", "token"]).size()
        common = [np.log(size.get((g, a), .5)) - np.log(size.get((g, b), .5))
                  for g, a, b in zip(reads["group"], reads["right_token"], reads["wrong_token"])]
        found.append(leaning.slopes(pd.Series(common) + .3 * rng.standard_normal(len(reads)), reads["group"], real, null)[1] < .05)
    assert np.mean(found) <= .15


def test_scored_questions_keep_dose_zero():
    rng = np.random.default_rng(0)
    reads, every = world(rng)
    every.loc[~every["uid"].isin(reads["uid"]), "dose"] = 0
    real, null = leaning.exposures(reads, every, rng, 5)
    assert not real.any() and not null.any()


def tables(**changed):
    """A study in which every rule passes, except for the changes."""
    v = {"memory": -.1, "share": .2, "slope": .5, "p": .01, "kept_lo": .9, "memory_hi": .8, "rest_hi": .85, "seen": .4} | changed
    t = [{"bench": "pooled", "who": e, "quantity": q, "condition": c, "value": -.2, "lo": -.3, "hi": v["memory"]}
         for e in confirm.EXPOSED for q in ("memory minus shared", "memory minus unseen") for c in confirm.SETTINGS]
    t += [{"bench": b, "who": f"{x} and {y}", "quantity": "trace share", "condition": "fp", "value": .3, "lo": v["share"], "hi": .4}
          for b in ("popqa", "piqa") for x, y in confirm.PAIRS]
    t.append({"bench": "popqa", "who": "all models", "quantity": "memory kept", "condition": "rtn4", "value": .75, "lo": .7,
              "hi": v["memory_hi"]})
    lean = [{"who": w, "condition": c, "slope": v["slope"], "p": v["p"], "kept": 1, "kept_lo": v["kept_lo"], "kept_hi": 1.2, "rest_hi": v["rest_hi"]}
            for w in ("third", "all models") for c in confirm.SETTINGS]
    right = [{"bench": "popqa", "model": "m", "accuracy": .45, "chance": .25, "lo": v["seen"]}]
    return pd.DataFrame(t), pd.DataFrame(lean), pd.DataFrame(right)


@pytest.mark.parametrize("changed, fails", [
    ({}, ""), ({"memory": -.04}, "1"), ({"share": .09}, "2"), ({"p": .06}, "345"), ({"slope": -.5}, "345"),
    ({"kept_lo": .79}, "45"), ({"kept_lo": .82}, "5"), ({"seen": .24}, "e12")])
def test_verdicts(changed, fails):
    v = confirm.verdicts(*tables(**changed))
    failed = {rule[0] for rule in v.loc[~v["passed"], "rule"]}
    assert failed == set(fails)


def test_the_rest_of_the_shift_is_read_apart_from_the_pull():
    rng = np.random.default_rng(6)
    codes, real, rest = np.repeat(np.arange(15), 200), rng.standard_normal(3000), 3 * rng.standard_normal(3000)
    draws = rng.multinomial(15, np.full(15, 1 / 15), 500)
    kept, lo, hi = leaning.other_shifts(.5 * real + .8 * rest, .5 * real + rest, .5, real, codes, draws)
    assert kept == pytest.approx(.8, abs=.01) and lo <= kept <= hi


def test_a_pull_that_is_not_there_has_no_bounds():
    rng = np.random.default_rng(7)
    assert leaning.survives(.01, rng.standard_normal(500), .01, rng.standard_normal(500))[1:] == (-np.inf, np.inf)
