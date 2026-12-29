"""Task 3: rule 1 at equal intact size. usage: c03_size.py <rtn4|mag30>
D < 0: memorized answers keep less than the comparison of the same intact size. All in shares of the memorized advantage.
A   equal mean shift. Unseen questions picked by the two STANDARD models (never by the exposed one), as many as give the same mean intact shift as the
    inserted questions of a dose. kept = ratio of means on both sides. No selection on the exposed model's gap, so no regression to the mean.
B   same intact gap in the same exposed model. A curve (cubic hinge basis, fixed knots) from intact to compressed gap on unseen questions, applied to inserted
    ones inside the range (below the 99.5% point of the unseen). The unseen of a given gap include lucky ones, whose luck fades more: this favours 'no difference'.
B2  as B, but inserted questions are kept or dropped by ANOTHER exposed model's gap, so this model's own luck does not decide who enters.
C   as B with the curve read through the standard models: what an answer of that size keeps if it is shared, with no luck in it.
E   nearest neighbours: each inserted question against the 15 unseen ones closest in intact gap, with a linear correction inside the group.
P   placebo: B in the STANDARD model, which saw no question. The right answer is 0."""
import sys
from base import *
c = sys.argv[1]; rng = np.random.default_rng(303); B = 1500; res = {}; note = {}
def hinge(x, kn): return np.column_stack([np.ones_like(x), x, *(np.maximum(x - k, 0) for k in kn)])
def solve(W, Z, y, Q=None):
    Q = Z if Q is None else Q; G = np.einsum("bi,ij,ik->bjk", W, Q, Z, optimize=True); H = np.einsum("bi,ij,i->bj", W, Q, y, optimize=True); return np.linalg.solve(G, H[..., None])[..., 0]
for b in BEN:
    V, rows, D = arrays(b); i0 = rows[0]; W = {d: wts(rng, len(i), B) for d, i in rows.items()}; W0 = W[0]; ref = (V["s", "fp"] / V["s", "fp"][i0].std() + V["S", "fp"] / V["S", "fp"][i0].std())
    for e in (*EXP, "s", "S"):
        x, y = V[e, "fp"], V[e, c]; m0, m1 = W0 @ x[i0], W0 @ y[i0]; put = lambda k, v: res.__setitem__((b, e, k), v)
        kn = np.quantile(x[i0], [.1, .3, .5, .7, .9]); top = np.quantile(x[i0], .995); be = solve(W0, hinge(x[i0], kn), y[i0])
        num = {k: 0 for k in ("B", "B2", "C", "E")}; den = {k: 0 for k in num}
        if e in EXP:
            st = STD[e]; dx, dy = x - V[st, "fp"], y - V[st, c]; order = i0[np.argsort(-ref[i0])]; pos0 = {q: j for j, q in enumerate(i0)}; run = np.cumsum(x[order]) / np.arange(1, len(order) + 1) - x[i0].mean(); M = [0, 0]; T = [0, 0]
            # shared curve: exposed gap as a function of its shared part (scaled reference score), both settings
            lam = np.polyfit(ref[i0], x[i0], 1); sx = np.polyval(lam, ref[i0]); kc = np.quantile(sx, [.2, .5, .8]); cu = solve(W0, hinge(sx, kc), y[i0]); lin = solve(W0, hinge(sx, kc), x[i0]); ctop = np.quantile(sx, .995); grid = np.linspace(sx.min(), sx.max() + 1, 300); Hg = hinge(grid, kc)
        for d in HIGH:
            i = rows[d]; w = W[d]
            if e in EXP:
                a0, a1 = w @ dx[i] - W0 @ dx[i0], w @ dy[i] - W0 @ dy[i0]; M[0] = M[0] + a0; M[1] = M[1] + a1
                n = int(np.flatnonzero(run >= a0[0]).max() + 1) if (run[14:] >= a0[0]).any() else 15; k = order[:n]; j = [pos0[q] for q in k]; wt = W0[:, j]; wt = wt / wt.sum(1)[:, None]; s0, s1 = wt @ x[k] - m0, wt @ y[k] - m1; T[0] = T[0] + s0; T[1] = T[1] + s1
                put(f"A dose {d}", a1 / a0 - s1 / s0); note[b, e, d] = f"{a0[0]:.1f} logits, {n} unseen"; put(f"memory kept, dose {d}", a1 / a0)
                o = {"e1": "e2", "e2": "e1", "e3": "e1"}[e]; keep2 = V[o, "fp"][i] <= np.quantile(V[o, "fp"][i0], .995)
            inr = x[i] <= top; Zi = hinge(x[i], kn); fit = np.einsum("bj,ij->bi", be, Zi)
            for nm, keep in (("B", inr), ("B2", keep2 if e in EXP else inr)):
                q = w[:, keep]; s = q.sum(1); num[nm] = num[nm] + (q @ y[i][keep] - (q * fit[:, keep]).sum(1)) / s; den[nm] = den[nm] + (q @ x[i][keep]) / s - m0
                if nm == "B": put(f"B dose {d}", ((q @ y[i][keep] - (q * fit[:, keep]).sum(1)) / s) / ((q @ x[i][keep]) / s - m0)); note[b, e, "in range", d] = int(keep.sum())
            if e in EXP:
                # C: the shared size z whose intact prediction equals the question's intact gap, then what that shared size keeps
                pi, pc = lin @ Hg.T, cu @ Hg.T; keep = x[i] <= pi[0, np.searchsorted(grid, ctop) - 1]; yy = np.empty((len(w), keep.sum()))
                for r in range(len(w)): yy[r] = np.interp(x[i][keep], np.maximum.accumulate(pi[r]), pc[r])
                q = w[:, keep]; s = q.sum(1); num["C"] = num["C"] + (q @ y[i][keep] - (q * yy).sum(1)) / s; den["C"] = den["C"] + (q @ x[i][keep]) / s - m0
                # E: neighbours fixed on the data, weights resampled
                xi = x[i][inr]; nb = np.argsort(np.abs(xi[:, None] - x[i0][None]), 1)[:, :15]; ww = W0[:, nb]; ww = ww / np.maximum(ww.sum(2, keepdims=True), 1e-12); g1 = (ww * y[i0][nb]).sum(2); g0 = (ww * x[i0][nb]).sum(2); q = w[:, inr]; s = q.sum(1)
                num["E"] = num["E"] + (q * (y[i][inr] - g1 - .9 * (xi - g0))).sum(1) / s; den["E"] = den["E"] + (q @ xi) / s - m0
        if e in EXP: put("A all doses", M[1] / M[0] - T[1] / T[0]); put("   what the shared answers of that size keep", T[1] / T[0])
        for nm in num if e in EXP else ("B",): put({"B": "B same intact gap", "B2": "B2 entry decided by another model", "C": "C shared answer of that size", "E": "E 15 neighbours"}[nm] if e in EXP else "P placebo", num[nm] / (den[nm] if e in EXP else res[b, {"s": "e1", "S": "e3"}[e], "size"]))
        if e in EXP: put("size", M[0])
for e in EXP:
    print(f"\n== {c} {e}: PopQA | PIQA | pooled")
    for k in [k for bb, ee, k in res if bb == "popqa" and ee == e]:
        a, q = res["popqa", e, k], res["piqa", e, k]
        if k == "size": print(f"  sum of the three memorized advantages, logits: {a[0]:.1f} | {q[0]:.1f}"); continue
        print(f"  {k:46s} {ci(a, 2)} | {ci(q, 2)} | {ci((a + q) / 2, 2)}" + (f"   ({note['popqa', e, int(k.split()[-1])]}; {note['piqa', e, int(k.split()[-1])]})" if k.startswith("A dose") else f"   (in range {note['popqa', e, 'in range', int(k.split()[-1])]}; {note['piqa', e, 'in range', int(k.split()[-1])]})" if k.startswith("B dose") else ""))
for e in ("s", "S"): k = "P placebo"; print(f"\n{c} placebo in {e} (as a share of the memorized advantage of its exposed twin): {ci(res['popqa', e, k], 3)} | {ci(res['piqa', e, k], 3)}")
