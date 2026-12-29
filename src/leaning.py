"""Do inserted questions pull a model toward their answers on other questions of the same kind?

    uv run --locked python -X utf8 src/leaning.py <results folder> [more results folders]

PopQA questions fall into relations (capital of, author of...). The usual gap of a right and a wrong answer is the logit
difference their two tokens get on average over never-inserted questions of the relation. How many times each question
was inserted was drawn at random, so an answer was inserted often or seldom by chance. If exposed models lean toward
the answers that chance inserted more, their usual gaps, less those of a standard model, grow with

    exposure = log(1 + sum of log(1 + times inserted) over the relation's questions with that answer), right minus wrong

Answers that are right for many questions are inserted more, chance or not. The mean exposure over random reassignments
of the doses is therefore subtracted, and the same reassignments give the p value. Scored questions keep dose 0.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

import fetch
import items as I
import score as S

SHUFFLES = 2000


def answers(uids):
    """(reads of the scored questions: uid, wrong, right token, wrong token, relation; every question: uid, relation,
    first token of the right answer, dose). Texts and doses only."""
    tok = AutoTokenizer.from_pretrained(fetch.tokenizer("1b-100b-standard"))
    reads, every, uids = [], [], set(uids)
    for i in I.load("popqa"):
        whole, start = S.encode(tok, *i.options[i.gold])
        every.append((i.uid, i.group, whole[start], i.dose))
        if i.uid in uids:
            reads += [(i.uid, k, right, wrong, i.group) for k, (_, right, wrong) in enumerate(S.probe(tok, i)[1])]
    return (pd.DataFrame(reads, columns=["uid", "wrong", "right_token", "wrong_token", "group"]),
            pd.DataFrame(every, columns=["uid", "group", "token", "dose"]))


def exposures(reads, every, rng, shuffles=SHUFFLES):
    """Exposure of each read less its mean over reassigned doses, then the same for every reassignment."""
    cells = {k: j for j, k in enumerate(every.groupby(["group", "token"]).indices)}
    cell = np.array([cells[k] for k in zip(every["group"], every["token"])])
    right, wrong = (np.array([cells.get(k, len(cells)) for k in zip(reads["group"], reads[c])])
                    for c in ("right_token", "wrong_token"))
    dose, free = every["dose"].to_numpy(), ~every["uid"].isin(set(reads["uid"])).to_numpy()

    def exposure(d):
        total = np.log1p(np.append(np.bincount(cell, np.log1p(d), len(cells)), 0))
        return total[right] - total[wrong]

    null = []
    for _ in range(shuffles):
        d = dose.copy()
        d[free] = rng.permutation(dose[free])
        null.append(exposure(d))
    null = np.array(null)
    return exposure(dose) - null.mean(0), null - null.mean(0)


def slopes(shift, group, real, null):
    """(slope of the shift on exposure within relations, two-sided p, slopes of the reassignments)."""
    shift = shift - shift.groupby(group).transform("mean")
    y = shift.to_numpy()
    slope = real @ y / (real @ real)
    chance = null @ y / (null ** 2).sum(1)
    return slope, (1 + (np.abs(chance) >= abs(slope)).sum()) / (1 + len(chance)), chance


def survives(now, now_chance, intact, intact_chance):
    """(share of the slope kept under compression, its 95% interval). The interval holds every share k for which
    slope now - k times the intact slope is no larger than the same doses reassigned at random would give."""
    k = np.arange(-2, 4, .01)[:, None]
    p = np.concatenate([(np.abs(now_chance - j * intact_chance) >= np.abs(now - j * intact)).mean(1)
                        for j in np.array_split(k, 20)])
    inside = k[p > .05]
    lo, hi = inside.min(), inside.max()  # at the end of the grid the interval has no bound
    return now / intact, lo if lo > k.min() else -np.inf, hi if hi < k.max() else np.inf


def other_shifts(now, intact, slope, real, codes, draws):
    """(share kept of the rest of the shift, the part no exposure explains, its 95% interval from redrawn relations).

    The control for `survives`: a shift in a relation's usual answers may outlive rounding whatever its origin."""
    rest = intact - slope * real
    top, bottom = np.bincount(codes, now * rest), np.bincount(codes, intact * rest)
    return top.sum() / bottom.sum(), *np.percentile(draws @ top / (draws @ bottom), [2.5, 97.5])


def table(gaps, pairs, together=(), seed=0):
    """One row per name in `pairs`, {name: (model, model it is compared with)}, and setting. `gaps` as written by run.py.
    The last rows are the mean slope of the names in `together`."""
    g = gaps[gaps["bench"] == "popqa"].assign(usual=lambda d: d["gap"] - d["centred"])
    wide = g.pivot(index=["uid", "wrong"], columns=["model", "condition"], values="usual")
    reads, every = answers(wide.index.get_level_values("uid"))
    dose = every.set_index("uid")["dose"]
    reads = reads[reads["uid"].map(dose) == 0]
    wide = wide.loc[pd.MultiIndex.from_frame(reads[["uid", "wrong"]])].reset_index(drop=True)
    reads = reads.reset_index(drop=True)
    real, null = exposures(reads, every, np.random.default_rng(seed))
    group = reads["group"]

    def within(y):
        return (y - y.groupby(group).transform("mean")).to_numpy()

    shifts = {(name, c): within(wide[model, c] - wide[other, c]) for name, (model, other) in pairs.items()
              for c in ("fp", "rtn4", "mag30") if (model, c) in wide and (other, c) in wide}
    for c in ("fp", "rtn4", "mag30") if len(together) else ():
        shifts["all models", c] = np.mean([shifts[n, c] for n in together], 0)

    done = {k: slopes(pd.Series(y), group, real, null) for k, y in shifts.items()}
    codes, rows = pd.factorize(group)[0], []
    draws = np.random.default_rng(seed + 1).multinomial(codes.max() + 1, np.full(codes.max() + 1, 1 / (codes.max() + 1)), 2000)
    for (name, c), (slope, p, chance) in done.items():
        intact, _, intact_chance = done[name, "fp"]
        kept = survives(slope, chance, intact, intact_chance) if c != "fp" else (1, 1, 1)
        rest = other_shifts(shifts[name, c], shifts[name, "fp"], intact, within(pd.Series(real)), codes, draws)
        rows.append({"who": name, "condition": c, "slope": slope, "p": p, "chance_sd": chance.std(), "reads": len(reads)}
                    | dict(zip(("kept", "kept_lo", "kept_hi", "rest", "rest_lo", "rest_hi"), (*kept, *rest))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    scores = pd.concat([pd.read_csv(Path(f) / "gaps.csv.gz") for f in sys.argv[1:]])
    base = "1b-100b-standard"
    exposed = [m for m in scores["model"].unique() if m in ("1b-100b-perturbed", "1b-100b-testset")]
    out = table(scores, {m: (m, base) for m in scores["model"].unique() if m != base}, exposed)
    out.to_csv(Path(sys.argv[-1]) / "leaning.csv", index=False)
    print(out.round(3).to_string(index=False))
