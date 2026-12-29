"""Task 5, second half: is 'the pull weakens in the third model' supported? Tests of kept = 1 and of kept = what the rest of the shift keeps, by coding,
by relation left out, with every token pair once, and against the first two models. Not planned in advance: exploratory p values."""
from base import *
rng = np.random.default_rng(707); N = 2500
g = raw(); g = g[g.bench == "popqa"]; g["u"] = g.gap - g.centred; it = pd.read_csv(R / "items.csv"); it = it[it.bench == "popqa"].set_index("uid")
A = pd.read_pickle(OLD / "d05_tokens_popqa.pkl").drop_duplicates("uid"); T = pd.read_pickle(HERE / "tokens_popqa.pkl"); T = T[T.uid.map(it.dose) == 0].reset_index(drop=True)
U = g.pivot(index=["uid", "wrong"], columns=["m", "condition"], values="u").loc[pd.MultiIndex.from_frame(T[["uid", "wrong"]])]; T["group"] = T.uid.map(A.set_index("uid").group)
key = list(zip(A.group, A["first"].astype(int))); u = {k: j for j, k in enumerate(dict.fromkeys(key))}; cell = np.array([u[k] for k in key]); L = len(u); ri, wi = (np.array([u.get((a, int(t)), L) for a, t in zip(T.group, T[c])]) for c in ("right", "wtok"))
G, names = pd.factorize(T.group); K = len(names); nG = np.bincount(G); within = lambda y: y - (np.bincount(G, y, K) / nG)[G]
Y = np.stack([within((U[a, c] - U[b, c]).to_numpy()) for a, b in (("e1", "s"), ("e2", "s"), ("e3", "S")) for c in SET], 1).astype(np.float32)
dose = A.dose.to_numpy().astype(float); free = ~A.uid.isin(set(T.uid)).to_numpy(); D = [dose.copy() for _ in range(N)]
for d in D: d[free] = rng.permutation(dose[free])
bc = lambda v: np.r_[np.bincount(cell, v, L), 0]; CODE = {"rule": lambda d: np.log1p(bc(np.log1p(d))), "log copies": lambda d: np.log1p(bc(d)), "count": lambda d: np.log1p(bc((d > 0) * 1.)), "sqrt": lambda d: np.sqrt(bc(d))}
p = lambda b, n: (1 + (np.abs(n) >= abs(b)).sum()) / (1 + len(n)); o = np.argsort(G, kind="stable"); cut = np.r_[0, np.cumsum(nG)[:-1]]
for nm, f in CODE.items():
    e = lambda d: (lambda q: q[ri] - q[wi])(f(d)); Z = np.stack([e(d) for d in D]).astype(np.float32); mu = Z.mean(0); Z -= mu; x = (e(dose) - mu).astype(np.float32); print(f"\ncoding: {nm}")
    num = np.stack([np.bincount(G, x * Y[:, j], K) for j in range(9)], 1); den = np.bincount(G, x * x, K); zn = np.stack([np.add.reduceat(Z[:, o] * Y[o, j], cut, 1) for j in range(9)], 2); zd = np.add.reduceat(Z[:, o] ** 2, cut, 1); one = ~T.duplicated(["group", "right", "wtok"]).to_numpy()
    def show(tag, a, z, only=None):  # a: 9 slopes, z: null slopes. Lost = intact - compressed; against the rest = intact x rest - compressed
        out = []
        for m, w in enumerate(("first", "second", "third")):
            if only is not None and m != only: continue
            for j in (1, 2):
                i = 3 * m; r = Y[:, i] - a[i] * x; rest = (Y[:, i + j] @ r) / (Y[:, i] @ r); out.append(f"{w} {SET[j]}: {a[i]:+.2f}->{a[i + j]:+.2f}, p(none lost) {p(a[i] - a[i + j], z[:, i] - z[:, i + j]):.3f}, p(as the rest, {rest:.2f}) {p(rest * a[i] - a[i + j], rest * z[:, i] - z[:, i + j]):.3f}")
        print(f"  {tag:24s}", " | ".join(out))
    a, z = num.sum(0) / den.sum(), zn.sum(1) / zd.sum(1)[:, None]
    for m in range(3): show("all reads" if m == 0 else "", a, z, m)
    show("each token pair once", x[one] @ Y[one] / (x[one] @ x[one]), Z[:, one] @ Y[one] / (Z[:, one] ** 2).sum(1)[:, None], 2)
    avg = (a[:3] + a[3:6]) / 2; za = (z[:, :3] + z[:, 3:6]) / 2
    for j in (1, 2): print(f"  loss in logits per unit, third minus mean of the first two, {SET[j]}: {(a[6] - a[6 + j]) - (avg[0] - avg[j]):+.3f}, p {p((a[6] - a[6 + j]) - (avg[0] - avg[j]), (z[:, 6] - z[:, 6 + j]) - (za[:, 0] - za[:, j])):.3f}")
    if nm == "rule":
        for q in range(K): s = np.arange(K) != q; show("without " + names[q], num[s].sum(0) / den[s].sum(), zn[:, s].sum(1) / zd[:, s].sum(1)[:, None], 2)
