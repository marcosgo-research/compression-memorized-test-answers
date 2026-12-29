"""Checker's own loader and moment helpers for the reserved half. Nothing from src/ is imported here.

Every script runs from the root of the repository, on its own and in any order: uv run --locked python review/main_test/c05_pull.py
Two tables hold the tokens that they need. questions_popqa.csv: every PopQA question with its relation, its number of copies
and the first token of its answer. tokens_popqa.csv: for every wrong answer scored, the two tokens compared, written by
c02_faults.py, which is the only one that needs the saved blocks of scores."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import pickle, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = Path(__file__).parent; R = Path("results/confirm")
SHORT = {"1b-100b-perturbed": "e1", "1b-100b-testset": "e2", "1b-500b-perturbed": "e3", "1b-100b-standard": "s", "1b-500b-standard": "S"}
MODELS = ("e1", "e2", "e3", "s", "S"); SET = ("fp", "rtn4", "mag30"); HIGH = (16, 64, 256); BEN = ("popqa", "piqa"); EXP = ("e1", "e2", "e3")
STD = {"e1": "s", "e2": "s", "e3": "S"}; OTH = {"e1": "S", "e2": "S", "e3": "s"}
FEW = ["sport", "religion", "country", "occupation", "capital", "capital of"]


def raw():
    g = pd.read_csv(R / "gaps.csv.gz"); g["m"] = g.model.map(SHORT); return g


def load():
    f = HERE / "cache.pkl"
    if f.exists(): return pickle.loads(f.read_bytes())
    g, it, out = raw(), pd.read_csv(R / "items.csv"), {}
    for b in BEN:
        x = g[g.bench == b]; ids = it[it.bench == b].uid
        p = lambda v, how: x.pivot_table(index="uid", columns=["m", "condition"], values=v, aggfunc=how).loc[ids]
        out[b] = {"c": p("centred", "mean"), "raw": p("gap", "mean"), "worst": p("gap", "min"), "items": it[it.bench == b].set_index("uid")}
    f.write_bytes(pickle.dumps(out)); return out


def wts(rng, n, B):
    w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=B)]); return w / n


def covs(W, X):
    mu = W @ X; k = X.shape[1]; return (W @ (X[:, :, None] * X[:, None, :]).reshape(len(X), -1)).reshape(-1, k, k) - mu[:, :, None] * mu[:, None, :]


def ci(v, p=3):
    lo, hi = np.nanpercentile(v[1:], [2.5, 97.5]); return f"{v[0]:+.{p}f} [{lo:+.{p}f},{hi:+.{p}f}]"


def arrays(b):
    """gaps by (model, setting), row numbers by dose"""
    D = load()[b]; d = D["items"].dose.to_numpy(); return {k: D["c"][k].to_numpy(float) for k in D["c"].columns}, {x: np.flatnonzero(d == x) for x in (0, *HIGH)}, D
