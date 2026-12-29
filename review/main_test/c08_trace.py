"""Task 6: trace minus shared by benchmark, pair, choice of references and relation; and what the choice of references alone does to it.
J(x, y | p, q) = cov(x, y) - cov(x, p) cov(y, q) / cov(p, q)."""
import sys; __import__("os").environ["HF_HUB_OFFLINE"] = "1"
from base import *
rng = np.random.default_rng(808); B = 1500; out = {}
J = lambda C, i, j, p, q: C[:, i, j] - C[:, i, p] * C[:, j, q] / C[:, p, q]
cols = [(m, c) for m in MODELS for c in SET]; ix = {k: j for j, k in enumerate(cols)}; s, S = ix["s", "fp"], ix["S", "fp"]; WAY = {"as printed": None, "(s,S)": [(s, S)], "(S,s)": [(S, s)], "100B standard only": [(s, s)], "500B standard only": [(S, S)]}
def one(C, c, pairs, way):
    L = T = 0; sh = []
    for a, b in pairs:
        fa, fb = ix[a, "fp"], ix[b, "fp"]; w = WAY[way] or ([(S, s)] if b == "e3" else [(s, S), (S, s)]); T = T + np.mean([J(C, fa, fb, p, q) for p, q in w], 0); L = L + np.mean([J(C, ix[a, c], fb, p, q) + J(C, fa, ix[b, c], p, q) for p, q in w], 0) / 2
        for e in (a, b): sh.append((C[:, ix[e, c], s] / C[:, ix[e, "fp"], s] + C[:, ix[e, c], S] / C[:, ix[e, "fp"], S]) / 2)
    return L / T - np.mean(sh, 0), L / T
PA = {"all pairs": (("e1", "e3"), ("e2", "e3"), ("e1", "e2")), "with the third only": (("e1", "e3"), ("e2", "e3")), "first and second": (("e1", "e2"),)}
for b in BEN:
    V, rows, D = arrays(b); i0 = rows[0]; X = np.stack([V[k][i0] for k in cols], 1); W = wts(rng, len(i0), B); C = covs(W, X)
    for c in SET[1:]:
        for pn, pr in PA.items():
            for w in WAY: out[b, c, pn, w] = one(C, c, pr, w)[0]
    if b == "popqa":
        gr = D["items"].group.to_numpy()[i0]; X0 = X
for c in SET[1:]:
    print(f"\n== {c}: trace minus shared. PopQA | PIQA | pooled")
    for pn in PA:
        for w in WAY: a, q = out["popqa", c, pn, w], out["piqa", c, pn, w]; print(f"  {pn:20s} references {w:20s} {ci(a, 2)} | {ci(q, 2)} | {ci((a + q) / 2, 2)}")
    print("  PopQA leaving one relation out:", ", ".join(f"{r} {one(covs(np.full((1, (gr != r).sum()), 1 / (gr != r).sum()), X0[gr != r]), c, PA['all pairs'], 'as printed')[0][0]:+.2f}" for r in pd.unique(gr)))
    # relations as the unit: whole relations redrawn
    un = pd.unique(gr); idx = {r: np.flatnonzero(gr == r) for r in un}; k = rng.multinomial(len(un), np.full(len(un), 1 / len(un)), B); w = np.vstack([np.ones(len(gr)), k[:, pd.factorize(gr)[0]]]).astype(float); w /= w.sum(1)[:, None]; print("  PopQA, relations redrawn instead of questions:", ci(one(covs(w, X0), c, PA["all pairs"], "as printed")[0], 2))
