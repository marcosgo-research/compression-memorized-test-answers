"""Shared by the attack scripts: the scored table, saved once, and a resampling done with matrix products (about 20 times
faster than the cell-by-cell one of recompute.py, which stays as the blind version)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np, pandas as pd
from recompute import W, OUT, PAIRS, CONDS, DOSES, load, norm, score, interval, rule, table

SAVED = OUT + "scored.csv.gz"
HIGH = DOSES[1:]


def scored():
    if not os.path.exists(SAVED):
        _, items, d = table()
        # the project's reading: whole words, and the text is stripped before its first line is taken
        meta = load()[0]
        s = pd.DataFrame([score(t.strip(), meta[u]["forms"]) for t, u in zip(d.text, d.uid)])
        d["p_starts"], d["p_whole"], d["p_inside"], d["p_first"] = (s[k].astype(float) for k in ("starts_word", "whole", "inside_word", "first"))
        d.to_csv(SAVED, index=False)
    return pd.read_csv(SAVED, keep_default_na=False)


def weights(dose, B, seed, unit=None):
    """dose -> (1 + B, n) matrix of weights; the first row is the sample itself"""
    rng = np.random.default_rng(seed)
    out = {}
    for k in DOSES:
        n = int((dose == k).sum())
        # draw n questions with replacement and count them: the same as a multinomial, about 20 times faster
        at = rng.integers(0, n, (B, n), dtype=np.int64) + np.arange(B)[:, None] * n
        out[k] = np.vstack([np.ones((1, n), np.float32), np.bincount(at.ravel(), minlength=B * n).reshape(B, n).astype(np.float32)]) / np.float32(n)
    return out


def wide(d, metrics, keep=None):
    """(questions x cells, copies of each question), made once when many seeds are run"""
    if keep is not None:
        d = d[d.uid.isin(keep)]
    w = d.pivot(index="uid", columns=["model", "condition"], values=metrics).astype(np.float32)
    return w, d.drop_duplicates("uid").set_index("uid").dose.loc[w.index].to_numpy()


class Boot:
    """means of every cell under every resample: mean[metric, model, condition][dose] -> 1 + B draws"""
    def __init__(self, d, metrics, B=4000, seed=1, keep=None):
        w, dose = d if isinstance(d, tuple) else wide(d, metrics, keep)
        self.n = {k: int((dose == k).sum()) for k in DOSES}
        ws = weights(dose, B, seed)
        self.m = {k: (ws[k] @ w.to_numpy()[dose == k]).astype(float) for k in DOSES}
        self.col = {c: j for j, c in enumerate(w.columns)}

    def at(self, metric, model, cond, k):
        return self.m[k][:, self.col[metric, model, cond]]

    def added(self, metric, who, cond, k, std=True, zero=True):
        e, s = PAIRS[who]
        f = lambda q: self.at(metric, e, cond, q) - (self.at(metric, s, cond, q) if std else 0)
        return f(k) - (f(0) if zero else 0)

    def share(self, metric, who, cond, doses=HIGH, **kw):
        g = lambda c: np.mean([self.added(metric, who, c, k, **kw) for k in doses], 0)
        return g(cond) / g("fp")


def ci(v, kind="percentile"):
    """(estimate, lo, hi) of draws whose first value is the estimate"""
    return (v[0], *interval(v[1:], v[0], kind))


def versus(v, kind="percentile"):
    _, lo, hi = ci(v, kind)
    return "keeps more" if lo > 0 else "keeps less" if hi < 0 else "no clear difference"


def txt(v, kind="percentile"):
    return "%.3f [%.3f, %.3f]" % ci(v, kind)
