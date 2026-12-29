"""Checks made after the verdicts of the confirmation. None of them had a rule, and none changes a verdict.

    uv run --locked python -X utf8 src/after.py results/confirm

1. Accuracy, which the plan reports but does not test: the points that inserted copies add, against the standard model
   and never-inserted questions, and the share of them left after compression. Then, for questions answered right by the
   intact model: how far the nearest wrong answer was, how much of that is lost and how many answers turn wrong.
2. Rule 1 at equal initial size. Memorized gaps are larger than the usual gap, so size alone could explain the result.
       chosen   as many never-inserted questions, taken from the top of the two standard models' ranking, as give the
                same mean advantage as the inserted ones. The exposed model has no say, so its luck selects nothing.
       curve    what a never-inserted question of the same intact gap has left, from a bent line fitted in the same
                model. Large gaps are partly luck, which fades, so this favours "no difference".
3. The same against the model's own part: what the two standard models do not predict of its gaps.
       chosen   the never-inserted questions with the largest own part, on both sides. Favours "no difference" too.
4. Rule 1 for each number of copies.
5. The pull of the inserted answers: the share of the shift in usual gaps that exposure explains, the slope left in the
   centred gaps that rules 1 and 2 use, and what the two 100B models keep of it together.

Every comparison is "memorized minus the other", in shares of the memorized advantage: negative means memorized
answers weaken more.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import confirm
import leaning
from confirm import EXPOSED, HIGH, LARGE, SETTINGS, SMALL

DRAWS = 1000


def interval(v):
    return dict(zip(("value", "lo", "hi"), (v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))))


def with_pooled(done):
    """Adds the plain mean of the benchmarks to {(benchmark, ...): draws}."""
    benches = list(dict.fromkeys(b for b, *_ in done))
    return done | {("pooled", *k[1:]): np.mean([done[(b, *k[1:])] for b in benches], 0) for k in done}


def bent(x, knots):
    return np.column_stack([np.ones_like(x), x, *(np.maximum(x - k, 0) for k in knots)])


def fits(w, z, y):
    """Weighted least squares, one fit per row of weights."""
    left = np.stack([(z * r[:, None]).T @ z for r in w])
    return np.linalg.solve(left, ((w * y) @ z)[:, :, None])[:, :, 0]


def top(rank, x, size):
    """The longest run from the top of `rank` whose mean x is at least `size` above the mean, and at least 15."""
    order = np.argsort(-rank)
    above = np.cumsum(x[order]) / np.arange(1, len(x) + 1) - x.mean()
    long = np.flatnonzero(above >= size)
    return order[:max(15, long.max() + 1 if len(long) else 0)]


def mean_of(w, x, pick):
    return w[:, pick] @ x[pick] / w[:, pick].sum(1)


def curve(before, after, extra, rows, w):
    """(what inserted questions have left beyond never-inserted ones of the same intact gap, their advantage). `extra` is
    the gap less the standard model's. The advantage is read from it because the questions out of range, which are left
    out, are also those with a large gap for other reasons."""
    x, y = before[rows[0]], after[rows[0]]
    knots, limit = np.quantile(x, [.1, .3, .5, .7, .9]), np.quantile(x, .995)
    line, usual = fits(w[0], bent(x, knots), y), w[0] @ extra[rows[0]]
    gone, size = 0, 0
    for d in HIGH:
        i = rows[d]
        inside = before[i] <= limit  # nothing to compare a larger gap with
        i, v = i[inside], w[d][:, inside] / w[d][:, inside].sum(1, keepdims=True)
        gone = gone + v @ after[i] - (v * (line @ bent(before[i], knots).T)).sum(1)
        size = size + v @ extra[i] - usual
    return gone, size


def sizes(x, col, rows, w):
    """{(model, setting, comparison): draws}"""
    out, never = {}, rows[0]
    s, l = (x[:, col[m, "fp"]] for m in (SMALL, LARGE))
    rank = s[never] / s[never].std() + l[never] / l[never].std()
    refs = np.column_stack([np.ones(len(x)), s, l])
    for name, (model, standard, _) in EXPOSED.items():
        before = x[:, col[model, "fp"]]
        extra = before - x[:, col[standard, "fp"]]
        own = {c: x[:, col[model, c]] - refs @ np.linalg.lstsq(refs[never], x[never, col[model, c]], rcond=None)[0]
               for c in SETTINGS}
        for c in SETTINGS[1:]:
            after = x[:, col[model, c]]
            lost = after - x[:, col[standard, c]]
            a, b = own["fp"], own[c]
            memory, chosen, memory_own, tails = (np.zeros((2, len(w[0]))) for _ in range(4))
            for d in HIGH:
                i = rows[d]
                memory += [w[d] @ v[i] - w[0] @ v[never] for v in (extra, lost)]
                pick = top(rank, before[never], extra[i].mean() - extra[never].mean())
                chosen += [mean_of(w[0], v[never], pick) - w[0] @ v[never] for v in (before, after)]
                memory_own += [w[d] @ v[i] - w[0] @ v[never] for v in (a, b)]
                size = a[i].mean() - a[never].mean()
                for side in (1, -1):
                    pick = top(side * a[never], side * a[never], size)
                    tails += [side * (mean_of(w[0], v[never], pick) - w[0] @ v[never]) / 2 for v in (a, b)]
            kept, same = memory[1] / memory[0], chosen[1] / chosen[0]
            out[name, c, "memorized answers keep"] = kept
            out[name, c, "chosen questions of the same size keep"] = same
            out[name, c, "minus same size, chosen"] = kept - same
            out[name, c, "minus same size, curve"] = np.divide(*curve(before, after, extra, rows, w))
            out[name, c, "minus own part, chosen"] = memory_own[1] / memory_own[0] - tails[1] / tails[0]
            out[name, c, "minus own part, curve"] = np.divide(*curve(a, b, extra, rows, w))
    # The standard models saw nothing, so the curve should read zero in them. Over the advantage of the exposed twin.
    for name, model, twin in (("standard 100B", SMALL, "first"), ("standard 500B", LARGE, "third")):
        for c in SETTINGS[1:]:
            extra = x[:, col[EXPOSED[twin][0], "fp"]] - x[:, col[model, "fp"]]
            gone, _ = curve(x[:, col[model, "fp"]], x[:, col[model, c]], extra, rows, w)
            out[name, c, "placebo, curve"] = gone / sum(w[d] @ extra[rows[d]] - w[0] @ extra[never] for d in HIGH)
    return out


def size_table(folder, draws=DRAWS, seed=0):
    data = confirm.load(folder) if isinstance(folder, Path) else folder
    rng, rows = np.random.default_rng(seed), []
    done = {bench: sizes(x, col, r, confirm.resample(r, draws, rng)) for bench, (x, col, r) in data.items()}
    done["pooled"] = {k: np.mean([d[k] for d in done.values()], 0) for k in next(iter(done.values()))}
    for bench, d in done.items():
        rows += [{"bench": bench, "who": who, "condition": c, "quantity": q, **interval(v)} for (who, c, q), v in d.items()]
    return pd.DataFrame(rows)


def accuracy_table(folder, draws=DRAWS, seed=0):
    """Accuracy by number of copies, and the points that the inserted copies add."""
    gaps, items = pd.read_csv(folder / "gaps.csv.gz"), pd.read_csv(folder / "items.csv")
    right = gaps.groupby(["bench", "uid", "model", "condition"])["gap"].min() > 0
    right = right.astype(float).unstack(["model", "condition"])
    rng, rows, points = np.random.default_rng(seed), [], {}
    for bench, its in items.groupby("bench", sort=False):
        table, dose = right.loc[bench].reindex(its["uid"]), its["dose"].to_numpy()
        w = confirm.resample({d: np.flatnonzero(dose == d) for d in (0, *HIGH)}, draws, rng)
        mean = {(m, c, d): w[d] @ table[m, c].to_numpy()[dose == d] for m, c in table.columns for d in w}
        rows += [{"bench": bench, "who": m, "condition": c, "quantity": f"accuracy, {d} copies", **interval(v)}
                 for (m, c, d), v in mean.items()]
        for name, (model, standard, _) in EXPOSED.items():
            for c in SETTINGS:
                high = np.mean([mean[model, c, d] for d in HIGH], 0)
                points[bench, name, c, "accuracy, 16 to 256 copies"] = high
                points[bench, name, c, "accuracy, never inserted"] = mean[model, c, 0]
                points[bench, name, c, "accuracy, never inserted, above the standard model"] = mean[model, c, 0] - mean[standard, c, 0]
                points[bench, name, c, "accuracy added by the copies"] = (
                    high - np.mean([mean[standard, c, d] for d in HIGH], 0) - mean[model, c, 0] + mean[standard, c, 0])
    points = with_pooled(points)
    for (bench, name, c, q), v in points.items():
        rows.append({"bench": bench, "who": name, "condition": c, "quantity": q, **interval(v)})
        if c != "fp":
            change = v - points[bench, name, "fp", q]
            rows.append({"bench": bench, "who": name, "condition": c, "quantity": f"change in {q}", **interval(change)})
            if q == "accuracy added by the copies":
                rows.append({"bench": bench, "who": name, "condition": c, "quantity": "share kept of the accuracy added",
                             **interval(v / points[bench, name, "fp", q])})
    return pd.DataFrame(rows)


def flip_table(folder, draws=DRAWS, seed=0):
    gaps, items = pd.read_csv(folder / "gaps.csv.gz"), pd.read_csv(folder / "items.csv").set_index("uid")["dose"]
    nearest = gaps.groupby(["bench", "uid", "model", "condition"])["gap"].min().unstack(["model", "condition"])
    rng, done = np.random.default_rng(seed), {}
    for bench, one in nearest.groupby(level="bench"):
        dose = items.loc[one.index.get_level_values("uid")].to_numpy()
        for name, (model, *_) in EXPOSED.items():
            for d in (0, *HIGH):
                x = one[model].to_numpy(copy=True)[dose == d]
                fp = list(one[model].columns).index("fp")
                x = x[x[:, fp] > 0]
                pick = np.vstack([np.arange(len(x)), rng.integers(0, len(x), (draws, len(x)))])
                for j, c in enumerate(one[model].columns):
                    what = {"distance to the nearest wrong answer": np.median(x[pick, fp], 1)} if c == "fp" else {
                        "distance lost": np.median((x[:, fp] - x[:, j])[pick], 1), "turned wrong": (x[:, j] <= 0)[pick].mean(1)}
                    done |= {(bench, name, c, f"{q}, {d} copies"): v for q, v in what.items()}
    return pd.DataFrame([{**dict(zip(("bench", "who", "condition", "quantity"), k)), **interval(v)}
                         for k, v in with_pooled(done).items()])


def dose_table(folder, draws=DRAWS, seed=0):
    """Rule 1 for each number of copies: the memorized advantage in logits, the share kept, and that less the shared part's."""
    rng, done = np.random.default_rng(seed), {}
    for bench, (x, col, rows) in confirm.load(folder).items():
        w = confirm.resample(rows, draws, rng)
        shared = {k[1]: v for k, v in confirm.estimate(x, col, rows, w).items() if k[0] == "shared kept"}
        for name, (model, standard, _) in EXPOSED.items():
            extra = x[:, [col[model, c] for c in SETTINGS]] - x[:, [col[standard, c] for c in SETTINGS]]
            for d in HIGH:
                size = w[d] @ extra[rows[d]] - w[0] @ extra[rows[0]]
                done[bench, name, "fp", f"advantage in logits, {d} copies"] = size[:, 0]
                for j, c in enumerate(SETTINGS[1:], 1):
                    done[bench, name, c, f"memory kept, {d} copies"] = size[:, j] / size[:, 0]
                    done[bench, name, c, f"memory minus shared, {d} copies"] = size[:, j] / size[:, 0] - shared[name][:, j]
    return pd.DataFrame([{**dict(zip(("bench", "who", "condition", "quantity"), k)), **interval(v)}
                         for k, v in with_pooled(done).items()])


def pull_table(folder, seed=0):
    gaps = pd.read_csv(folder / "gaps.csv.gz")
    pairs = {**{n: e[:2] for n, e in EXPOSED.items()}, "placebo": (LARGE, SMALL)}
    both = leaning.table(gaps, pairs, ["first", "second"], seed)
    rows = [{"bench": "popqa", "who": "first and second", "condition": r["condition"], "quantity": "pull kept",
             "value": r["kept"], "lo": r["kept_lo"], "hi": r["kept_hi"]}
            for _, r in both[both["who"] == "all models"].iterrows()]
    g = gaps[gaps["bench"] == "popqa"].assign(usual=lambda d: d["gap"] - d["centred"])
    reads, every = leaning.answers(g["uid"].unique())
    reads = reads[reads["uid"].map(every.set_index("uid")["dose"]) == 0].reset_index(drop=True)
    group = reads["group"]
    real, null = leaning.exposures(reads, every, np.random.default_rng(seed))
    exposure = real - pd.Series(real).groupby(group).transform("mean").to_numpy()
    for kind in ("usual", "centred"):
        wide = g.pivot(index=["uid", "wrong"], columns=["model", "condition"], values=kind)
        wide = wide.loc[pd.MultiIndex.from_frame(reads[["uid", "wrong"]])].reset_index(drop=True)
        shifts = {}
        for name, (model, other) in pairs.items():
            shift = wide[model, "fp"] - wide[other, "fp"]
            slope, p, _ = leaning.slopes(shift, group, real, null)
            shifts[name] = (shift - shift.groupby(group).transform("mean")).to_numpy()
            explained = np.corrcoef(exposure, shifts[name])[0, 1] ** 2
            rows += [{"bench": "popqa", "who": name, "condition": "fp", "quantity": f"{q}, {kind} gaps", "value": v}
                     for q, v in (("slope", slope), ("p", p), ("variance explained by exposure", explained))]
        rows += [{"bench": "popqa", "who": f"{a} and {b}", "condition": "fp", "value": np.corrcoef(shifts[a], shifts[b])[0, 1],
                  "quantity": f"correlation of shifts, {kind} gaps"} for a, b in confirm.PAIRS]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with ProcessPoolExecutor(4) as pool:
        t = pd.concat([j.result() for j in [pool.submit(f, folder) for f in (
            accuracy_table, flip_table, dose_table, size_table, pull_table)]])
    t.to_csv(folder / "after.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 900, "display.max_colwidth", 60)
    t["text"] = [f"{v:.3f}" + ("" if np.isnan(lo) else f" [{lo:.3f}, {hi:.3f}]") for v, lo, hi in t[["value", "lo", "hi"]].to_numpy()]
    for who, one in t.groupby("who", sort=False):
        print(f"\n{who}\n", one.pivot_table(index=["quantity", "condition"], columns="bench", values="text", aggfunc="first",
                                            sort=False).fillna("").to_string())
