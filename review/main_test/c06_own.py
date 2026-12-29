"""Task 3, second half: memorized answers against the model's OWN unseen preferences (what the two standard models do not predict), at equal size.
r = exposed model - its prediction from both standard models (fitted on unseen questions), intact and compressed alike. Inserted and unseen use the same r.
tails   unseen questions with the largest |r| whose mean |shift| equals the memorized one, both tails averaged. Chosen on r itself: their luck fades, so this favours 'no difference'.
curve   hinge curve from r intact to r compressed on unseen questions, applied to inserted ones inside the range of the unseen (99.5%).
other   unseen questions chosen by the own part of ANOTHER exposed model (no selection on this model): only the repeatable own part, small sizes. usage: c06_own.py"""
from base import *
rng = np.random.default_rng(606); B = 1000; res = {}; note = {}
hinge = lambda x, kn: np.column_stack([np.ones_like(x), x, *(np.maximum(x - k, 0) for k in kn)])
def solve(W, Z, y): return np.linalg.solve(np.einsum("bi,ij,ik->bjk", W, Z, Z, optimize=True), np.einsum("bi,ij,i->bj", W, Z, y, optimize=True)[..., None])[..., 0]
for b in BEN:
    V, rows, D = arrays(b); i0 = rows[0]; W = {d: wts(rng, len(i), B) for d, i in rows.items()}; W0 = W[0]; P = np.column_stack([np.ones(len(V["s", "fp"])), V["s", "fp"], V["S", "fp"]])
    r = {(e, c): V[e, c] - P @ np.linalg.lstsq(P[i0], V[e, c][i0], rcond=None)[0] for e in EXP for c in SET}
    for e in EXP:
        x = r[e, "fp"]; o = {"e1": "e3", "e2": "e3", "e3": "e1"}[e]; kn = np.quantile(x[i0], [.1, .3, .5, .7, .9]); top = np.quantile(x[i0], .995); Z0 = hinge(x[i0], kn)
        for c in SET[1:]:
            y = r[e, c]; be = solve(W0, Z0, y[i0]); m0, m1 = W0 @ x[i0], W0 @ y[i0]; M = np.zeros((2, B + 1)); T = np.zeros((2, B + 1)); U = np.zeros((2, B + 1))
            for d in HIGH:
                i, w = rows[d], W[d]; a0, a1 = w @ x[i] - m0, w @ y[i] - m1; M += (a0, a1); n = []
                for sg in (1, -1):
                    q = np.argsort(-sg * x[i0]); run = np.cumsum(sg * (x[i0][q] - x[i0].mean())) / np.arange(1, len(q) + 1); ok = np.flatnonzero(run[14:] >= a0[0]) + 15; k = q[:ok.max() if len(ok) else 15]; ww = W0[:, k] / W0[:, k].sum(1)[:, None]; n.append(len(k)); T += (sg * (ww @ x[i0][k] - m0) / 2, sg * (ww @ y[i0][k] - m1) / 2)
                keep = x[i] <= top; q = w[:, keep]; s = q.sum(1); g = ((q @ y[i][keep]) - np.einsum("bi,bj,ij->b", q, be, hinge(x[i][keep], kn), optimize=True)) / s; z = q @ x[i][keep] / s - m0; U += (z, g); res[b, e, c, f"curve, dose {d}"] = g / z; note[b, e, d] = f"{keep.sum()}/{len(i)} in range, tails {n[0]}/{n[1]}, size {a0[0]:.1f}"
            res[b, e, c, "memory kept"] = M[1] / M[0]; res[b, e, c, "own kept in tails of the same size"] = T[1] / T[0]; res[b, e, c, "memory minus own, tails"] = M[1] / M[0] - T[1] / T[0]; res[b, e, c, "memory minus own, curve"] = U[1] / U[0]
            w1 = r[o, "fp"][i0]; hi, lo = w1 >= np.quantile(w1, .8), w1 <= np.quantile(w1, .2); f = lambda v: W0[:, hi] @ v[hi] / W0[:, hi].sum(1) - W0[:, lo] @ v[lo] / W0[:, lo].sum(1); tr = f(y[i0]) / f(x[i0]); res[b, e, c, "repeatable own part kept (questions chosen by another exposed model)"] = tr; res[b, e, c, "memory minus repeatable own part"] = M[1] / M[0] - tr; res[b, e, c, "   its size, logits"] = f(x[i0])
for c in SET[1:]:
    for e in EXP:
        print(f"\n== {c} {e}: PopQA | PIQA | pooled")
        for k in [k[3] for k in res if k[:3] == ("popqa", e, c)]:
            p, q = res["popqa", e, c, k], res["piqa", e, c, k]; print(f"  {k:72s} {ci(p, 2)} | {ci(q, 2)} | {ci((p + q) / 2, 2)}" + (f"  ({note['popqa', e, int(k.split()[-1])]}; {note['piqa', e, int(k.split()[-1])]})" if "dose" in k else ""))
