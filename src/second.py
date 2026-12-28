"""Does a second model exposed to the same questions show the same trace of them, and does compression remove it?

    uv run --locked python -X utf8 src/second.py <pilot folder> <third-model folder> <second-model folder> [out]

Two exposed models (e1, e2) were trained apart with the same inserted questions; two others (s, t) saw no question.
On never-inserted questions every gap is a shared part, larger or smaller in each model, plus a part of its own. If
insertion moves the answers to other questions in a repeatable way, the own parts of e1 and e2 have something in
common, the *trace*. Its size is what their covariance has beyond the shared part:

    trace = cov(e1, e2) - cov(e1, s) cov(e2, t) / cov(s, t)

Training noise belongs to one model only, so it is not in the trace. All gaps point to the right answer, but the
covariances do not use that: they measure answer preferences, not whether the answer is right.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import HIGH, _memory
from third import PRIMARY, THIRD, load, own_part

SECOND = "1b-100b-testset"
LOSS = 0.05  # how much more than the shared part something must lose, beyond doubt, to say it fades faster
SIMILAR = 0.10  # an interval inside this range says that two parts fade alike


def _joint(x, y, s, t):
    """Covariance (times n) of two exposed models' gaps beyond the part that all models share."""
    x, y, s, t = (v - v.mean(-1, keepdims=True) for v in (x, y, s, t))
    return x @ y - ((x @ s) * (t @ y) + (x @ t) * (s @ y)) / (2 * (s @ t))


def estimate(e1, e2, s, t, take):
    """All quantities for one draw. e1, e2 and s are conditions x items, t the third model's intact gaps."""
    never = take[0]
    ref, third = s[0, never], t[never]
    out, sizes = {}, []
    for name, e in (("first", e1), ("second", e2)):
        by_dose = _memory(e, s, {d: i for d, i in take.items() if d == 0 or d in HIGH})
        memory = np.mean(list(by_dose.values()), 0)
        own, size, shared = own_part(e[:, never], e[0, never], ref, third)
        sizes.append(size * e[0, never].var() * len(never))
        side = (e[:, never] - s[:, never]).mean(1)
        out |= {f"memory_kept|{name}": memory / memory[0], f"own_kept|{name}": own, f"shared_kept|{name}": shared,
                f"own_minus_shared|{name}": own - shared, f"memory_minus_shared|{name}": memory / memory[0] - shared,
                f"memory_minus_own|{name}": memory / memory[0] - own,
                f"own_size|{name}": np.full(len(e), size), f"side_effect|{name}": side}
    a, b = e1[0, never], e2[0, never]
    intact = _joint(a, b, ref, third)
    left = (_joint(e1[:, never], b, ref, third) + _joint(e2[:, never], a, ref, third)) / 2
    shared = (out["shared_kept|first"] + out["shared_kept|second"]) / 2
    memory = (out["memory_kept|first"] + out["memory_kept|second"]) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        kept = left / intact
        return out | {"trace_share|both": np.full(len(e1), intact / np.sqrt(np.maximum(sizes[0] * sizes[1], 0))),
                      "trace_kept|both": kept, "trace_minus_shared|both": kept - shared,
                      "memory_minus_trace|both": memory - kept}


def faster(row):
    """Does the first part fade faster than the second?"""
    if row["hi"] < -LOSS:
        return "yes"
    return "no, within 10 points" if -SIMILAR < row["lo"] and row["hi"] < SIMILAR else "open"


def order(row):
    """Memorized answers against the rest of the exposed model's own part, read from the interval alone."""
    alike = -SIMILAR < row["lo"] and row["hi"] < SIMILAR
    if row["hi"] < 0:
        return "memorized answers fade faster" + (", by less than 10 points" if alike else "")
    if row["lo"] > 0:
        return "memorized answers fade slower" + (", by less than 10 points" if alike else "")
    return "similar" if alike else "open"


DECIDE = {"own_minus_shared": faster, "memory_minus_shared": faster, "trace_minus_shared": faster,
          "memory_minus_own": order}


def read(pilot, third, second):
    """{benchmark: (Bench of the first pair, second exposed model's gaps, third model's intact gaps)}"""
    items, extra = pd.read_csv(pilot / "items.csv"), pd.read_csv(second / "gaps.csv.gz")
    out = {}
    for bench, (b, others) in load(pilot, third).items():
        g = extra[(extra["bench"] == bench) & (extra["model"] == SECOND)]
        m = g.groupby(["condition", "uid"])["centred"].mean().unstack("uid")
        m = m.reindex(index=b.conditions, columns=items.loc[items["bench"] == bench, "uid"]).to_numpy()
        used = np.concatenate([w for d, w in b.where.items() if d == 0 or d in HIGH])
        assert not np.isnan(m[:, used]).any(), f"{SECOND} {bench}: missing scores"
        out[bench] = b, m, others[THIRD][0]
    return out


def report(pilot, third, second, out=None, draws=2000):
    out = out or second
    out.mkdir(parents=True, exist_ok=True)
    data, rng = read(pilot, third, second), np.random.default_rng(0)
    rows, points, boots = [], {}, {}

    def add(bench, quantity, value, boot):
        name, _, model = quantity.partition("|")
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
        for j, c in enumerate(("fp", *PRIMARY)):
            row = {"bench": bench, "model": model, "quantity": name, "condition": c, "value": value[j],
                   "lo": lo[j], "hi": hi[j]}
            rows.append(row | {"decision": DECIDE[name](row) if name in DECIDE and j and bench == "pooled" else ""})

    for bench, (b, e2, t) in data.items():
        args = b.gap["perturbed"], e2, b.gap["standard"], t
        points[bench] = estimate(*args, b.where)
        drawn = [estimate(*args, b.resample(rng)) for _ in range(draws)]
        boots[bench] = {q: np.array([x[q] for x in drawn]) for q in points[bench]}
        for q in points[bench]:
            add(bench, q, points[bench][q], boots[bench][q])
    for q in next(iter(points.values())):
        add("pooled", q, np.mean([p[q] for p in points.values()], 0), np.mean([b[q] for b in boots.values()], 0))

    table = pd.DataFrame(rows)
    table.to_csv(out / "second.csv", index=False)
    pd.set_option("display.width", 220, "display.max_colwidth", 80)
    table["text"] = [f"{v:.2f} [{lo:.2f}, {hi:.2f}]" for v, lo, hi in table[["value", "lo", "hi"]].to_numpy()]
    for (bench, model), one in table.groupby(["bench", "model"], sort=False):
        print(f"\n{bench}, {model if model == 'both' else model + ' exposed model'}")
        print(one.pivot(index="quantity", columns="condition", values="text").reindex(
            index=one["quantity"].drop_duplicates(), columns=["fp", *PRIMARY]).to_string())
    print("\nVerdicts, pooled over both benchmarks\n",
          table[table["decision"] != ""][["model", "quantity", "condition", "text", "decision"]].to_string(index=False),
          flush=True)
    return table


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:5]))
