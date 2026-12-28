"""The confirmation: three exposed models, on the half of the questions that no model has been scored on.

    uv run --locked python -X utf8 src/confirm.py <results folder> [output folder]

Every quantity is a mean or a covariance of gaps, so one resample of the questions is one row of weights and all
resamples are computed at once.

For each exposed model e, with its standard model (same training text without the questions) and the standard model
of the other corpus size as references:

    memory kept      extra gap of the inserted questions against the standard model, minus the same for questions never
                     inserted; under compression over intact (mean of doses 16, 64 and 256)
    shared kept      cov(e compressed, reference) / cov(e intact, reference), mean of both references, never inserted
    unseen kept      mean gap toward the right answer on questions never inserted, compressed over intact
    own kept         what is left of the part of e that no reference shares

For each pair of exposed models, the trace: their covariance on never-inserted questions beyond what all models
share, cov(x, y) - cov(x, rx) cov(y, ry) / cov(rx, ry). For models of different corpus size, each one's reference is the
standard model of the other size. No covariance is then between two models trained on the same text, whose
common quirks could pass for a trace.

`src/leaning.py` adds the pull of the inserted answers on other questions. `verdicts` holds the rules of the plan.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import analysis
import leaning

SETTINGS = ("fp", "rtn4", "mag30")
HIGH = (16, 64, 256)
SMALL, LARGE = "1b-100b-standard", "1b-500b-standard"
EXPOSED = {  # name: (model, its standard model, the standard model of the other corpus size)
    "first": ("1b-100b-perturbed", SMALL, LARGE),
    "second": ("1b-100b-testset", SMALL, LARGE),
    "third": ("1b-500b-perturbed", LARGE, SMALL),
}
PAIRS = (("first", "third"), ("second", "third"), ("first", "second"))
LOSS = 0.05  # how much more than the comparison a part must lose, beyond doubt
REPEATED = 0.10  # smallest share of the own part that counts as a trace: the one-shared-part error reaches 0.06
FEW_ANSWERS = ("sport", "religion", "country", "occupation", "capital", "capital of")


def load(folder):
    """{benchmark: (items x columns gaps, {(model, setting): column}, {dose: rows})}"""
    gaps, items = pd.read_csv(folder / "gaps.csv.gz"), pd.read_csv(folder / "items.csv")
    out = {}
    for bench, its in items.groupby("bench", sort=False):
        g = gaps[gaps["bench"] == bench].groupby(["uid", "model", "condition"])["centred"].mean()
        g = g.unstack(["model", "condition"]).reindex(its["uid"])
        needed = [(m, c) for e in EXPOSED.values() for m in e[:2] for c in SETTINGS]
        g = g[list(dict.fromkeys(needed))]
        assert g.notna().all(axis=None), f"{bench}: missing scores"
        dose = its["dose"].to_numpy()
        out[bench] = g.to_numpy(), {m: i for i, m in enumerate(g.columns)}, {
            int(d): np.flatnonzero(dose == d) for d in (0, *HIGH) if (dose == d).any()}
    return out


def by_answers(folder, data):
    """PopQA split in relations with few or well-known answers and the rest, to see where the trace is."""
    items = pd.read_csv(folder / "items.csv")
    few = items.loc[items["bench"] == "popqa", "group"].isin(FEW_ANSWERS).to_numpy()
    x, col, rows = data["popqa"]
    return {name: (x, col, {d: i[few[i] == want] for d, i in rows.items()})
            for name, want in (("popqa, few answers", True), ("popqa, other relations", False))}


def moments(x, weights):
    """Covariance matrices of the columns of x, one per row of weights."""
    x = x - x.mean(0)
    products = (x[:, :, None] * x[:, None, :]).reshape(len(x), -1)
    mean = weights @ x
    return (weights @ products).reshape(-1, x.shape[1], x.shape[1]) - mean[:, :, None] * mean[:, None, :]


def resample(rows, draws, rng):
    """{dose: weights}, the questions as they are first and then `draws` resamples of them."""
    return {d: np.vstack([np.ones(len(i)), rng.multinomial(len(i), np.full(len(i), 1 / len(i)), size=draws)]) / len(i)
            for d, i in rows.items()}


def estimate(x, col, rows, weights):
    """{(quantity, who): draws x settings}. The first draw is the estimate."""
    c, mean = moments(x[rows[0]], weights[0]), {d: w @ x[rows[d]] for d, w in weights.items()}
    out, shared = {}, {}

    def at(model):
        return [col[model, s] for s in SETTINGS]

    for name, (model, standard, other) in EXPOSED.items():
        e, s = at(model), at(standard)
        extra = {d: m[:, e] - m[:, s] for d, m in mean.items()}
        memory = np.mean([extra[d] - extra[0] for d in HIGH if d in extra], 0)
        refs = [col[r, "fp"] for r in (standard, other)]
        shared[name] = np.mean([c[:, e, r] / c[:, e[:1], r] for r in refs], 0)
        size = c[:, e[0], refs[0]] * c[:, e[0], refs[1]] / c[:, refs[0], refs[1]]
        own = c[:, e[0], e[0]] - size
        kept = {"memory": memory / memory[:, :1], "shared": shared[name], "unseen": mean[0][:, e] / mean[0][:, e[:1]],
                "own": (c[:, e, e[0]] - shared[name] * size[:, None]) / own[:, None]}
        out |= {(f"{k} kept", name): v for k, v in kept.items()}
        out |= {(f"{a} minus {b}", name): kept[a] - kept[b]
                for a, b in (("memory", "shared"), ("memory", "unseen"), ("own", "shared"), ("memory", "own"))}
        out["own size", name] = np.repeat((own / c[:, e[0], e[0]])[:, None], len(SETTINGS), 1)
        out["side effect", name] = extra[0]

    sums = []

    def beyond(i, j, ri, rj):
        return c[:, i, j] - c[:, i, ri] * c[:, j, rj] / c[:, ri, rj]

    for a, b in PAIRS:
        (model_a, *refs_a), (model_b, *refs_b) = EXPOSED[a], EXPOSED[b]
        ea, eb = at(model_a), at(model_b)
        # Different corpus sizes: each model's reference is the other size. Same size: both ways, averaged.
        ways = [(refs_a[1], refs_b[1])] if refs_a[1] != refs_b[1] else [refs_a, refs_a[::-1]]
        ways = [(col[p, "fp"], col[q, "fp"]) for p, q in ways]
        intact = np.mean([beyond(ea[0], eb[0], p, q) for p, q in ways], 0)
        left = np.stack([np.mean([beyond(ea[j], eb[0], p, q) + beyond(ea[0], eb[j], p, q) for p, q in ways], 0) / 2
                         for j in range(len(SETTINGS))], 1)
        sizes = [out["own size", n][:, 0] * c[:, m, m] for n, m in ((a, ea[0]), (b, eb[0]))]
        sums.append((left, intact))
        who, kept = f"{a} and {b}", left / intact[:, None]
        out["trace share", who] = np.repeat((intact / np.sqrt(sizes[0] * sizes[1]))[:, None], len(SETTINGS), 1)
        out |= {("trace kept", who): kept, ("trace minus shared", who): kept - (shared[a] + shared[b]) / 2}
    # A ratio of sums: steadier than a mean of ratios when one pair has a small trace
    kept = sum(left for left, _ in sums) / sum(intact for _, intact in sums)[:, None]
    out |= {("trace kept", "all pairs"): kept, ("trace minus shared", "all pairs"): kept - np.mean(list(shared.values()), 0)}
    out["memory kept", "all models"] = np.mean([out["memory kept", n] for n in EXPOSED], 0)
    return out


def table(data, draws=2000, seed=0, pool=True):
    rng = np.random.default_rng(seed)
    done = {bench: estimate(x, col, rows, resample(rows, draws, rng)) for bench, (x, col, rows) in data.items()}
    if pool:
        done["pooled"] = {q: np.mean([d[q] for d in done.values()], 0) for q in next(iter(done.values()))}
    out = []
    for bench, quantities in done.items():
        for (quantity, who), v in quantities.items():
            lo, hi = np.nanpercentile(v[1:], [2.5, 97.5], axis=0)
            out += [{"bench": bench, "who": who, "quantity": quantity, "condition": s, "value": v[0, j], "lo": lo[j],
                     "hi": hi[j]} for j, s in enumerate(SETTINGS)]
    return pd.DataFrame(out)


def accuracy(folder):
    """Share of never-inserted questions with every wrong answer below the right one, intact, against chance."""
    gaps, items = pd.read_csv(folder / "gaps.csv.gz"), pd.read_csv(folder / "items.csv")
    never = items.loc[items["dose"] == 0, "uid"]
    g = gaps[gaps["uid"].isin(never) & (gaps["condition"] == "fp")].groupby(["bench", "model", "uid"])["gap"]
    t = pd.DataFrame({"right": g.min() > 0, "chance": 1 / (g.size() + 1)}).groupby(["bench", "model"]).agg(
        accuracy=("right", "mean"), chance=("chance", "mean"), questions=("right", "size")).reset_index()
    t["lo"] = t["accuracy"] - 1.96 * np.sqrt(t["accuracy"] * (1 - t["accuracy"]) / t["questions"])
    return t


def frozen(folder, draws=2000):
    """The pilot's rule, as frozen before any compressed score was read, on each exposed model and its standard."""
    gaps, items, rows = pd.read_csv(folder / "gaps.csv.gz"), pd.read_csv(folder / "items.csv"), []
    for name, (model, standard, _) in EXPOSED.items():
        g = gaps[gaps["model"].isin((model, standard))]
        g = g.assign(model=g["model"].map({model: "perturbed", standard: "standard"}))
        benches = [analysis.Bench(g, items, b) for b in dict.fromkeys(items["bench"])]
        done = {b.name: analysis.summarize(b, draws) for b in benches}
        pooled = analysis.pool(pd.concat([t for t, _ in done.values()]), {k: d for k, (_, d) in done.items()}, benches)
        rows.append(pooled.assign(model=name, decision=[analysis.decide(r) for _, r in pooled.iterrows()]))
    return pd.concat(rows)


def verdicts(t, lean, right):
    """The rules fixed in the plan before this half was opened."""
    def row(bench, who, quantity, condition):
        r = t[(t["bench"] == bench) & (t["who"] == who) & (t["quantity"] == quantity) & (t["condition"] == condition)]
        return r.iloc[0]

    out = []

    def add(rule, who, condition, quantity, r, passed):
        out.append({"rule": rule, "who": who, "condition": condition, "quantity": quantity, "value": r["value"],
                    "lo": r["lo"], "hi": r["hi"], "passed": bool(passed)})

    out += [{"rule": "eligible", "who": r["model"], "condition": "fp", "quantity": f"unseen accuracy, {r['bench']}",
             "value": r["accuracy"], "lo": r["lo"], "hi": np.nan, "passed": bool(r["lo"] > r["chance"])}
            for _, r in right.iterrows()]
    usable = bool((right["lo"] > right["chance"]).all())  # otherwise there is no pooled verdict
    for name in EXPOSED:
        for c in SETTINGS[1:]:
            for q in ("memory minus shared", "memory minus unseen"):
                r = row("pooled", name, q, c)
                add("1 memorized answers go first", name, c, q, r, usable and r["hi"] < -LOSS)
    for a, b in PAIRS[:2]:
        for bench in ("popqa", "piqa"):
            r = row(bench, f"{a} and {b}", "trace share", "fp")
            add("2 the trace repeats", f"{a} and {b}", "fp", f"trace share, {bench}", r, usable and r["lo"] > REPEATED)
    lean = lean.set_index(["who", "condition"])
    r = lean.loc[("third", "fp")]
    pulled = r["slope"] > 0 and r["p"] < .05
    add("3 leaning toward inserted answers", "third", "fp", f"slope, p={r['p']:.4f}",
        {"value": r["slope"], "lo": np.nan, "hi": np.nan}, pulled)
    r, m = lean.loc[("all models", "rtn4")], row("popqa", "all models", "memory kept", "rtn4")
    pull = {"value": r["kept"], "lo": r["kept_lo"], "hi": r["kept_hi"]}
    add("4 the leaning outlives memorized answers", "all models", "rtn4", f"leaning kept, against {m['hi']:.3f}", pull,
        pulled and r["kept_lo"] > m["hi"])
    add("5 more than any shift in usual answers", "all models", "rtn4", f"leaning kept, against {r['rest_hi']:.3f}", pull,
        pulled and r["kept_lo"] > r["rest_hi"])
    return pd.DataFrame(out)


def report(folder, out=None, draws=2000):
    out = out or folder
    out.mkdir(parents=True, exist_ok=True)
    data = load(folder)
    t = pd.concat([table(data, draws), table(by_answers(folder, data), draws, pool=False)])
    scores = pd.read_csv(folder / "gaps.csv.gz")
    lean = leaning.table(scores, {**{n: e[:2] for n, e in EXPOSED.items()}, "placebo": (LARGE, SMALL)}, list(EXPOSED))
    right, original = accuracy(folder), frozen(folder, draws)
    result = verdicts(t, lean, right)
    for name, x in (("confirm", t), ("leaning", lean), ("accuracy", right), ("frozen", original), ("verdicts", result)):
        x.to_csv(out / f"{name}.csv", index=False)
    pd.set_option("display.width", 240, "display.max_columns", 40, "display.max_rows", 500, "display.max_colwidth", 60)
    t["text"] = [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in t[["value", "lo", "hi"]].to_numpy()]
    for bench, one in t.groupby("bench", sort=False):
        print(f"\n{bench}\n", one.pivot(index=["quantity", "who"], columns="condition", values="text").reindex(
            columns=list(SETTINGS)).to_string())
    print("\nLeaning toward inserted answers, PopQA\n", lean.round(3).to_string(index=False))
    print("\nThe pilot's frozen rule\n", original.round(3).to_string(index=False))
    print("\nVerdicts\n", result.round(3).to_string(index=False), flush=True)
    return t, lean, result


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:3]))
