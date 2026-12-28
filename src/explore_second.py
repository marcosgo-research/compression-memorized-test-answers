"""Checks on the second-model result. Exploratory: written once the verdicts were known.

    uv run --locked python -X utf8 src/explore_second.py results/pilot results/third results/second

1. Is the trace there with other reference models? The two 100B models that saw no question were trained on the same
   text in the same order. If they share quirks that insertion erased from the exposed ones, the trace would be false.
   The 500B model does not share those quirks. Placebos: pairs in which only one model saw the questions.
2. Is it more than a common change of shape? The exposed models' gaps have a larger spread, and any bent function of
   what all models know would look like a trace. What a curve of the unexposed models' mean gap explains is removed.
3. Is it still there for questions that share no answer and no subject with an inserted one (PopQA)?
4. Does what compression leaves of it depend on the reference models?
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import fetch
from second import read
from third import PRIMARY, load

BIG, DRAWS = "1b-500b-standard", 2000
E1, E2, S, T, B = 0, 3, 6, 7, 8  # columns: three settings of each exposed model, then the intact references


def moments(x, weights):
    """Covariance matrices of the columns of x, one per row of weights."""
    weights = weights / weights.sum(1, keepdims=True)
    mean = weights @ x
    products = (x[:, :, None] * x[:, None, :]).reshape(len(x), -1)
    return (weights @ products).reshape(-1, x.shape[1], x.shape[1]) - mean[:, :, None] * mean[:, None, :]


def beyond(c, x, y, r1, r2):
    """Covariance of x and y beyond the part shared with both references."""
    return c[:, x, y] - (c[:, x, r1] * c[:, y, r2] + c[:, x, r2] * c[:, y, r1]) / (2 * c[:, r1, r2])


def own_size(c, x, r1, r2):
    return c[:, x, x] - c[:, x, r1] * c[:, x, r2] / c[:, r1, r2]


def share(c, r1, r2):
    """Trace as a share of the exposed models' own parts."""
    return beyond(c, E1, E2, r1, r2) / np.sqrt(own_size(c, E1, r1, r2) * own_size(c, E2, r1, r2))


def fading(c, r1, r2, j):
    """(share of the trace kept, share of the shared part kept) under setting j."""
    trace = (beyond(c, E1 + j, E2, r1, r2) + beyond(c, E2 + j, E1, r1, r2)) / 2 / beyond(c, E1, E2, r1, r2)
    kept = np.mean([(c[:, e + j, r] / c[:, e, r]) for e in (E1, E2) for r in (r1, r2)], 0)
    return trace, kept


def curve(x, y, bent):
    """What is left of y after a line, or a piecewise-linear curve, of x."""
    knots = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9]) if bent else []
    basis = np.stack([np.ones_like(x), x, *(np.maximum(x - k, 0) for k in knots)], 1)
    return y - basis @ np.linalg.lstsq(basis, y, rcond=None)[0]


def overlap(uids):
    """PopQA questions whose answer or subject appears in an inserted question of either half (texts and doses only)."""
    with gzip.open(fetch.DATA / "items" / "testset_popqa_nodup.jsonl.gz", "rt", encoding="utf8") as f:
        meta = pd.DataFrame([json.loads(json.loads(line)["meta"]) for line in f])
    meta.index = "popqa:" + meta["orig_idx"].astype(str)
    inserted = meta[meta["duplicates"].astype(int) > 0]
    mine = meta.loc[uids]
    return (mine["obj"].isin(set(inserted["obj"])) | mine["subj"].isin(set(inserted["subj"]))).to_numpy()


def main(pilot, third, second):
    rng, rows, pooled = np.random.default_rng(5), [], {}
    others = {bench: o for bench, (_, o) in load(pilot, third).items()}
    items = pd.read_csv(pilot / "items.csv")

    def add(check, bench, name, condition, draws, pool=False):
        """draws: the estimate first, then its resamples."""
        lo, hi = np.percentile(draws[1:], [2.5, 97.5])
        rows.append({"check": check, "bench": bench, "name": name, "condition": condition, "value": draws[0], "lo": lo,
                     "hi": hi})
        if pool:
            pooled.setdefault((check, name, condition), []).append(draws)

    for bench, (b, e2, t) in read(pilot, third, second).items():
        never = b.where[0]
        x = np.vstack([b.gap["perturbed"], e2, b.gap["standard"][:1], t[None], others[bench][BIG][:1]])[:, never].T
        x = x - x.mean(0)
        n = len(x)
        weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)]).astype(float)
        c = moments(x, weights)

        refs = {"standard and third": (S, T), "standard and 500B": (S, B), "third and 500B": (T, B)}
        for name, (r1, r2) in refs.items():
            add("trace, share of the own part", bench, name, "fp", share(c, r1, r2), pool=True)
            for j, setting in enumerate(PRIMARY, 1):
                trace, kept = fading(c, r1, r2, j)
                add("trace kept minus shared part kept", bench, name, setting, trace - kept, pool=True)
        # Only one model of each pair saw the questions, so the right answer is zero. Same unit as the trace.
        unit = np.sqrt(own_size(c, E1, S, T) * own_size(c, E2, S, T))
        for name, q in {"first, standard": (E1, S, T, B), "second, standard": (E2, S, T, B), "first, third": (E1, T, S, B),
                        "second, third": (E2, T, S, B), "first, 500B": (E1, B, S, T), "second, 500B": (E2, B, S, T)}.items():
            add("placebo, in the trace's unit", bench, name, "fp", beyond(c, *q) / unit)

        known = x[:, [S, T, B]].mean(1)
        for name, bent in (("line", False), ("curve", True)):
            left = np.stack([curve(known, x[:, e], bent) for e in (E1, E2)], 1)
            m = moments(left, weights)
            add("trace after removing what the unexposed models know", bench, name, "fp",
                m[:, 0, 1] / np.sqrt(m[:, 0, 0] * m[:, 1, 1]))

        if bench == "popqa":
            near = overlap(items.loc[items["bench"] == bench, "uid"].to_numpy()[never])
            for name, pick in (("no answer or subject in common", ~near), ("something in common", near)):
                add("trace by overlap with inserted questions", bench, f"{name} ({pick.sum()})", "fp",
                    share(moments(x[pick], weights[:, pick]), S, T))

    for (check, name, condition), draws in pooled.items():
        add(check, "pooled", name, condition, np.mean(draws, 0))
    table = pd.DataFrame(rows)
    table.to_csv(second / "explore_second.csv", index=False)
    table["text"] = [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in table[["value", "lo", "hi"]].to_numpy()]
    for check, one in table.groupby("check", sort=False):
        print(f"\n{check}\n{one[['bench', 'name', 'condition', 'text']].to_string(index=False)}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
