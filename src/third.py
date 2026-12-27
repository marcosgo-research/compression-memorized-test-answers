"""Does compression remove memorized answers faster than everything else that only the exposed model holds?

    uv run --locked python -X utf8 src/third.py <pilot folder> <third-model folder> [output folder]

On never-inserted questions, two models cannot say how much of the exposed model's gap is its own: the part both
share may be larger in one of them. A third model that never saw the questions settles it. If every gap is a shared
part, larger or smaller in each model, plus an own part that is independent between models, then

    size of the shared part in model a = cov(a, b) cov(a, c) / cov(b, c)

and what is left of a's variance is its own part. The share of the own part that survives compression follows from
the same covariances. It is compared with the share of memory that survives, measured as in src/analysis.py.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import HIGH, Bench, _memory

THIRD = "1b-100b-copyright"  # same training text and order as the pair; only books and articles were inserted
PRIMARY = ("rtn4", "mag30")
MARGIN = 0.10


def own_part(left, a, b, c):
    """(share of a's own part kept, per condition; its share of a's variance; share of the shared part kept).

    `left` holds model a's gaps per condition, and a, b, c the intact gaps of the three models on the same items.
    """
    left, a, b, c = (x - x.mean(-1, keepdims=True) for x in (left, a, b, c))
    ab, ac, bc = a @ b, a @ c, b @ c
    shared = ab * ac / bc
    # What `left` still has in common with a's shared part, read through each of the other two models and averaged
    through = (left @ b * ac / bc + left @ c * ab / bc) / 2
    own = a @ a - shared
    return (left @ a - through) / own, own / (a @ a), through / shared


def estimate(p, s, others, take):
    """All quantities for one draw. `others` maps a third model to its gaps on the dose-0 items, per condition."""
    never = take[0]
    by_dose = _memory(p, s, take)
    memory = np.mean([by_dose[d] for d in HIGH if d in by_dose], 0)
    out = {"memory_kept": memory / memory[0]}
    for name, t in others.items():
        kept, size, shared = own_part(p[:, never], p[0, never], s[0, never], t[0, never])
        out |= {f"own_kept|{name}": kept, f"memory_minus_own|{name}": out["memory_kept"] - kept,
                f"shared_kept|{name}": shared, f"own_size|{name}": np.full(len(p), size)}
        kept, size, _ = own_part(s[:, never], s[0, never], p[0, never], t[0, never])
        out |= {f"standard_own_kept|{name}": kept, f"standard_own_size|{name}": np.full(len(p), size)}
        if len(t) > 1:  # this third model was compressed too: does its own part fade as well?
            kept, size, _ = own_part(t[:, never], t[0, never], p[0, never], s[0, never])
            out |= {f"third_own_kept|{name}": kept, f"third_own_size|{name}": np.full(len(t), size)}
    return out


def load(pilot, third):
    """{benchmark: (Bench of the pair, {third model: conditions x items gaps, nan outside dose 0})}"""
    gaps, items = pd.read_csv(pilot / "gaps.csv.gz"), pd.read_csv(pilot / "items.csv")
    extra = pd.read_csv(third / "gaps.csv.gz")
    out = {}
    for bench in dict.fromkeys(extra["bench"]):
        b = Bench(gaps, items, bench)
        keep = [b.conditions.index(c) for c in ("fp", *PRIMARY)]
        b.conditions = [b.conditions[k] for k in keep]
        b.gap = {r: v[keep] for r, v in b.gap.items()}
        uids = items.loc[items["bench"] == bench, "uid"]
        others = {}
        for name, g in extra[extra["bench"] == bench].groupby("model", sort=False):
            m = g.groupby(["condition", "uid"])["centred"].mean().unstack("uid").reindex(columns=uids)
            m = m.loc[[c for c in b.conditions if c in m.index]]
            assert m.iloc[:, b.where[0]].notna().all(axis=None), f"{name} {bench}: missing scores"
            others[name] = m.to_numpy()
        out[bench] = b, others
    return out


def decide(row):
    """What one setting shows, by the rule fixed in the plan before the third model was scored."""
    if row["hi"] < 0 and row["value"] < -MARGIN and row["same_sign"]:
        return "memorized answers go first"
    if row["lo"] > 0 and row["value"] > MARGIN and row["same_sign"]:
        return "the rest of the own part goes first"
    if abs(row["value"]) < MARGIN and -2 * MARGIN < row["lo"] and row["hi"] < 2 * MARGIN:
        return "both go at a similar rate"
    return "open"


def report(pilot, third, out=None, draws=2000):
    out = out or third
    out.mkdir(parents=True, exist_ok=True)
    data, rng = load(pilot, third), np.random.default_rng(0)
    rows, boots = [], {}
    for bench, (b, others) in data.items():
        p, s = b.gap["perturbed"], b.gap["standard"]
        point = estimate(p, s, others, b.where)
        boot = [estimate(p, s, others, b.resample(rng)) for _ in range(draws)]
        for q, v in point.items():
            boots[bench, q] = np.array([x[q] for x in boot])
            lo, hi = np.percentile(boots[bench, q], [2.5, 97.5], axis=0)
            quantity, _, model = q.partition("|")
            rows += [{"bench": bench, "third": model, "quantity": quantity, "condition": c, "value": v[j],
                      "lo": lo[j], "hi": hi[j]} for j, c in enumerate(b.conditions[:len(v)])]
    t = pd.DataFrame(rows)

    pooled = []
    for name in [n for n in t["third"].unique() if n]:
        for j, c in enumerate(PRIMARY, 1):
            boot = np.mean([boots[bench, f"memory_minus_own|{name}"][:, j] for bench in data], 0)
            each = t[(t["third"] == name) & (t["condition"] == c) & (t["quantity"] == "memory_minus_own")]["value"]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            row = {"third": name, "condition": c, "value": each.mean(), "lo": lo, "hi": hi,
                   "same_sign": bool((np.sign(each) == np.sign(each.mean())).all())}
            pooled.append(row | {"decision": decide(row) if name == THIRD else ""})
    pooled = pd.DataFrame(pooled)

    t.to_csv(out / "third.csv", index=False)
    pooled.to_csv(out / "third_pooled.csv", index=False)
    pd.set_option("display.width", 220)
    t["text"] = [f"{v:.2f} [{lo:.2f}, {hi:.2f}]" for v, lo, hi in t[["value", "lo", "hi"]].to_numpy()]
    for (bench, name), one in t.groupby(["bench", "third"], sort=False):
        print(f"\n{bench}{', third model ' + name if name else ''}")
        print(one.pivot(index="quantity", columns="condition", values="text").reindex(
            index=one["quantity"].drop_duplicates(), columns=["fp", *PRIMARY]).fillna("").to_string())
    print("\nPooled: memory kept minus own part kept\n", pooled.round(3).to_string(index=False), flush=True)
    return t, pooled


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:4]))
