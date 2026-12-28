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
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
        who, kept = f"{a} and {b}", left / intact[:, None]
        out["trace share", who] = np.repeat((intact / np.sqrt(sizes[0] * sizes[1]))[:, None], len(SETTINGS), 1)
        out |= {("trace kept", who): kept, ("trace minus shared", who): kept - (shared[a] + shared[b]) / 2}
    for q in ("trace share", "trace minus shared"):
        out[q, "all pairs"] = np.mean([out[q, f"{a} and {b}"] for a, b in PAIRS], 0)
    return out


def table(data, draws=2000, seed=0):
    rng = np.random.default_rng(seed)
    done = {bench: estimate(x, col, rows, resample(rows, draws, rng)) for bench, (x, col, rows) in data.items()}
    done["pooled"] = {q: np.mean([d[q] for d in done.values()], 0) for q in next(iter(done.values()))}
    out = []
    for bench, quantities in done.items():
        for (quantity, who), v in quantities.items():
            lo, hi = np.nanpercentile(v[1:], [2.5, 97.5], axis=0)
            out += [{"bench": bench, "who": who, "quantity": quantity, "condition": s, "value": v[0, j], "lo": lo[j],
                     "hi": hi[j]} for j, s in enumerate(SETTINGS)]
    return pd.DataFrame(out)
