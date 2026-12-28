"""Checks on the third-model result. Exploratory: written once the verdicts were known.

    uv run --locked python -X utf8 src/explore_third.py results/pilot results/third

1. How often does a resample of the questions repeat each verdict?
2. Does one shared part fit the four models? If it does, the products of covariances of the three ways to pair four
   models are equal, and every pair of reference models gives the exposed model's own part the same size.
3. Does the verdict depend on how many times a question was inserted?
4. Does the exposed model answer never-inserted questions better than the models that saw no question?
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import HIGH, _memory
from third import MARGIN, PRIMARY, THIRD, load, own_part

SECOND = "1b-500b-standard"
DRAWS = 2000


def pairings(g):
    """Ratios of the covariance products, then the exposed model's own size by each pair of reference models."""
    c = np.cov(g)
    e, s, t, u = range(4)  # exposed, standard, third, second third
    a, b, d = c[e, s] * c[t, u], c[e, t] * c[s, u], c[e, u] * c[s, t]
    return np.array([a / b, a / d, b / d, *(1 - c[e, i] * c[e, j] / c[i, j] / c[e, e] for i, j in ((s, t), (s, u), (t, u)))])


def by_dose(p, s, t, take):
    """Memory kept minus own part kept, for each dose and for the three high doses together."""
    never, memory = take[0], _memory(p, s, take)
    own = own_part(p[:, never], p[0, never], s[0, never], t[0, never])[0]
    memory["16 to 256"] = np.mean([memory[d] for d in HIGH if d in memory], 0)
    return {d: m / m[0] - own for d, m in memory.items() if d in (*HIGH, "16 to 256")}


def main(pilot, third):
    rng, rows, boots = np.random.default_rng(3), [], {}

    def add(check, bench, name, condition, value, boot):
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"check": check, "bench": bench, "name": name, "condition": condition, "value": value,
                     "lo": lo, "hi": hi})

    data = load(pilot, third)
    for bench, (b, others) in data.items():
        p, s, t, never = b.gap["perturbed"], b.gap["standard"], others[THIRD], b.where[0]
        g = np.stack([p[0], s[0], t[0], others[SECOND][0]])[:, never]
        boot = np.array([pairings(g[:, rng.integers(0, len(never), len(never))]) for _ in range(DRAWS)])
        names = ["pairing 1 over 2", "pairing 1 over 3", "pairing 2 over 3", "own size, standard and third",
                 "own size, standard and second", "own size, third and second"]
        for i, name in enumerate(names):
            add("one shared part", bench, name, "fp", pairings(g)[i], boot[:, i])

        point = by_dose(p, s, t, b.where)
        draws = [by_dose(p, s, t, b.resample(rng)) for _ in range(DRAWS)]
        for d in point:
            boots[bench, d] = point[d], np.array([x[d] for x in draws])
            for j, c in enumerate(PRIMARY, 1):
                add("memory minus own part, by dose", bench, d, c, point[d][j], boots[bench, d][1][:, j])

    for d in (*HIGH, "16 to 256"):
        value, boot = (np.mean([boots[bench, d][k] for bench in data], 0) for k in (0, 1))
        for j, c in enumerate(PRIMARY, 1):
            add("memory minus own part, by dose", "pooled", d, c, value[j], boot[:, j])
            rows[-1]["below_margin"] = np.mean(boot[:, j] < -MARGIN)

    gaps = pd.concat([pd.read_csv(f / "gaps.csv.gz") for f in (pilot, third)])
    items = pd.read_csv(pilot / "items.csv")
    gaps = gaps[gaps["uid"].isin(items.loc[items["dose"] == 0, "uid"]) & gaps["bench"].isin(list(data))]
    right = (gaps.groupby(["bench", "condition", "model", "uid"])["gap"].min() > 0).astype(float).unstack("model")
    exposed = next(m for m in right if m.endswith("perturbed"))
    for bench in data:
        for c in ("fp", *PRIMARY):
            for m in [m for m in right if right.loc[(bench, c), m].notna().all()]:
                w = right.loc[(bench, c)]
                pick = rng.integers(0, len(w), (DRAWS, len(w)))
                add("accuracy on unseen questions", bench, m, c, w[m].mean(), w[m].to_numpy()[pick].mean(1))
                if m != exposed:
                    d = (w[exposed] - w[m]).to_numpy()
                    add("exposed minus this model, unseen accuracy", bench, m, c, d.mean(), d[pick].mean(1))

    t = pd.DataFrame(rows)
    t.to_csv(third / "explore_third.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 500)
    for check, one in t.groupby("check", sort=False):
        print(f"\n{check}\n{one.drop(columns='check').dropna(axis=1, how='all').round(3).to_string(index=False)}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
