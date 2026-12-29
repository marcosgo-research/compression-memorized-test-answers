"""Task 7: is the pull of rule 3 part of the movement of rule 2? Rule 2 is measured on centred gaps, the pull on what centring takes away (gap - centred)."""
from base import *
rng = np.random.default_rng(1010); N = 1000
g = raw(); g = g[g.bench == "popqa"]; g["u"] = g.gap - g.centred; it = pd.read_csv(R / "items.csv"); it = it[it.bench == "popqa"].set_index("uid")
A = pd.read_pickle(OLD / "d05_tokens_popqa.pkl").drop_duplicates("uid"); T = pd.read_pickle(HERE / "tokens_popqa.pkl"); T = T[T.uid.map(it.dose) == 0].reset_index(drop=True); T["group"] = T.uid.map(A.set_index("uid").group)
key = list(zip(A.group, A["first"].astype(int))); u = {k: j for j, k in enumerate(dict.fromkeys(key))}; cell = np.array([u[k] for k in key]); L = len(u); ri, wi = (np.array([u.get((a, int(t)), L) for a, t in zip(T.group, T[c])]) for c in ("right", "wtok"))
G = pd.factorize(T.group)[0]; K = G.max() + 1; nG = np.bincount(G); within = lambda y: y - (np.bincount(G, y, K) / nG)[G]
dose = A.dose.to_numpy().astype(float); free = ~A.uid.isin(set(T.uid)).to_numpy(); f = lambda d: (lambda q: q[ri] - q[wi])(np.log1p(np.r_[np.bincount(cell, np.log1p(d), L), 0])); Z = []
for _ in range(N): d = dose.copy(); d[free] = rng.permutation(dose[free]); Z.append(f(d))
Z = np.array(Z); mu = Z.mean(0); Z -= mu; x = f(dose) - mu; p = lambda b, n: (1 + (np.abs(n) >= abs(b)).sum()) / (1 + len(n)); Y = {}
for v in ("centred", "u", "gap"):
    P = g.pivot(index=["uid", "wrong"], columns=["m", "condition"], values=v).loc[pd.MultiIndex.from_frame(T[["uid", "wrong"]])]; print({"centred": "\ncentred gap (what rules 1 and 2 use)", "u": "\nusual gap (what rule 3 uses)", "gap": "\nwhole gap"}[v])
    for w, a, b in (("first", "e1", "s"), ("second", "e2", "s"), ("third", "e3", "S"), ("placebo", "S", "s")):
        y = within((P[a, "fp"] - P[b, "fp"]).to_numpy()); Y[v, w] = y; s = x @ y / (x @ x); n = Z @ y / (Z ** 2).sum(1); r2 = s * s * (x @ x) / (y @ y); print(f"  {w:8s} slope {s:+.3f} p {p(s, n):.3f} | share of the shift's variance that exposure explains {r2:.4f} (reassigned doses: mean {np.mean(n ** 2 * (Z ** 2).sum(1) / (y @ y)):.4f}) | sd of the shift {y.std():.2f} logits, sd of exposure {x.std():.2f}")
    print("  correlation of shifts, first-third, second-third, first-second:", *(f"{np.corrcoef(Y[v, a], Y[v, b])[0, 1]:.2f}" for a, b in (("first", "third"), ("second", "third"), ("first", "second"))))
P = g.pivot(index=["uid", "wrong"], columns=["m", "condition"], values="u").loc[pd.MultiIndex.from_frame(T[["uid", "wrong"]])]; y = {c: within((P["e1", c] + P["e2", c] - 2 * P["s", c]).to_numpy() / 2) for c in SET}; b = {c: x @ y[c] / (x @ x) for c in SET}; n = {c: Z @ y[c] / (Z ** 2).sum(1) for c in SET}; k = np.arange(0, 2.5, .01)
for c in SET[1:]: s = k[[(np.abs(n[c] - a * n["fp"]) >= abs(b[c] - a * b["fp"])).mean() > .05 for a in k]]; print(f"\nthe two 100B models averaged, pull kept {c}: {b[c] / b['fp']:.2f} [{s.min():.2f},{s.max():.2f}]", end="")
