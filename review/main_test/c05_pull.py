"""Task 1 (rules 3 to 5) and task 5: own recomputation of the pull toward inserted answers, and how fragile it is.
Usual gap = gap - centred (PopQA, never inserted questions). y = usual gap of a model - that of its standard model, within relation.
Exposure = log(1 + sum of log(1 + times inserted)) of the right answer minus the wrong one, less its mean over reassigned doses. Own shuffles, own seed."""
from base import *
rng = np.random.default_rng(505); N = 3000
g = raw(); g = g[g.bench == "popqa"]; it = pd.read_csv(R / "items.csv"); it = it[it.bench == "popqa"].set_index("uid"); g["u"] = g.gap - g.centred
T = pd.read_pickle(HERE / "tokens_popqa.pkl"); A = pd.read_pickle(OLD / "d05_tokens_popqa.pkl"); A = A.drop_duplicates("uid")
T = T[T.uid.map(it.dose) == 0].reset_index(drop=True); U = g.pivot(index=["uid", "wrong"], columns=["m", "condition"], values="u").loc[pd.MultiIndex.from_frame(T[["uid", "wrong"]])]; grp = A.set_index("uid").group; T["group"] = T.uid.map(grp)
print("reads", len(T), "| questions", T.uid.nunique(), "| relations", T.group.nunique(), "| doses agree", bool((A.set_index("uid").dose.reindex(it.index) == it.dose).all()), "| distinct (relation, right, wrong):", len(T.drop_duplicates(["group", "right", "wtok"])))
key = pd.Series(list(zip(A.group, A["first"].astype(int)))); u = {k: j for j, k in enumerate(dict.fromkeys(key))}; cell = key.map(u).to_numpy(); L = len(u)
ri = np.array([u.get((a, int(t)), L) for a, t in zip(T.group, T.right)]); wi = np.array([u.get((a, int(t)), L) for a, t in zip(T.group, T.wtok)])
dose = A.dose.to_numpy().astype(float); free = ~A.uid.isin(set(T.uid)).to_numpy(); G = pd.factorize(T.group)[0]; names = pd.factorize(T.group)[1]; K = G.max() + 1; nG = np.bincount(G)
def within(y): return y - (np.bincount(G, y, K) / nG)[G]
bc = lambda v: np.r_[np.bincount(cell, v, L), 0]
CODE = {"as in the rule: log(1+sum log(1+n))": lambda d: np.log1p(bc(np.log1p(d))), "log(1 + copies)": lambda d: np.log1p(bc(d)), "sum of log(1+n)": lambda d: bc(np.log1p(d)), "questions inserted, log(1+count)": lambda d: np.log1p(bc((d > 0) * 1.)), "any inserted (0/1)": lambda d: (bc((d > 0) * 1.) > 0) * 1., "square root of copies": lambda d: np.sqrt(bc(d))}
WHO = {"first": ("e1", "s"), "second": ("e2", "s"), "third": ("e3", "S"), "third against the 100B standard": ("e3", "s"), "placebo S - s": ("S", "s")}
Y = {(w, c): within((U[a, c] - U[b, c]).to_numpy()) for w, (a, b) in WHO.items() for c in SET}; Y |= {("mean of three", c): np.mean([Y[w, c] for w in ("first", "second", "third")], 0) for c in SET}
Y |= {("usual gap of the third itself", c): within(U["e3", c].to_numpy()) for c in SET}
ks = list(Y); M = np.stack([Y[k] for k in ks], 1).astype(np.float32); keep = {}
D = [np.where(free, 0, dose) for _ in range(N)]
for q in range(N): D[q][free] = rng.permutation(dose[free])
draw = rng.multinomial(K, np.full(K, 1 / K), 2000)
pv = lambda b, n: (1 + (np.abs(n) >= abs(b)).sum()) / (1 + len(n))
print("\nslope (p) by coding of the dose: intact, 4 bits, 30% pruning. Slopes of different codings are not on the same scale")
for nm, f in CODE.items():
    e = lambda d: (lambda o: o[ri] - o[wi])(f(d)); Z = np.stack([e(d) for d in D]).astype(np.float32); mu = Z.mean(0); Z -= mu; x = (e(dose) - mu).astype(np.float32)
    b = x @ M / (x @ x); n = Z @ M / (Z ** 2).sum(1)[:, None]; keep[nm] = (b, n); print(" ", nm)
    for w in dict.fromkeys(k[0] for k in ks): print(f"     {w:34s}", "  ".join(f"{b[ks.index((w, c))]:+.3f} (p {pv(b[ks.index((w, c))], n[:, ks.index((w, c))]):.3f})" for c in SET))
    if nm.startswith("as in"):
        main = (x, Z.copy() if False else None); X0 = x; num = np.stack([np.bincount(G, x * M[:, j], K) for j in range(len(ks))], 1); den = np.bincount(G, x * x, K)
        # by relation, for the null as well: needed for leaving one relation out
        o = np.argsort(G, kind="stable"); cut = np.r_[0, np.cumsum(nG)[:-1]]; j3 = [ks.index(("third", c)) for c in SET]; dn = np.add.reduceat(Z[:, o] ** 2, cut, 1); nn = [np.add.reduceat(Z[:, o] * M[o, j], cut, 1) for j in j3]
        first1 = ~T.duplicated(["group", "right", "wtok"]).to_numpy(); xw = x[first1]; M1 = M[first1]; b1 = xw @ M1 / (xw @ xw); n1 = Z[:, first1] @ M1 / (Z[:, first1] ** 2).sum(1)[:, None]
b, n = keep["as in the rule: log(1+sum log(1+n))"]; at = lambda w, c: ks.index((w, c))
P = pd.read_csv(R / "leaning.csv").set_index(["who", "condition"]); nam = {"first": "first", "second": "second", "third": "third", "placebo S - s": "placebo", "mean of three": "all models"}
print("\nagainst the printed table: largest difference of slope", max(abs(b[at(w, c)] - P.loc[(q, c), "slope"]) for w, q in nam.items() for c in SET), "| of p", max(abs(pv(b[at(w, c)], n[:, at(w, c)]) - P.loc[(q, c), "p"]) for w, q in nam.items() for c in SET))
print("\nshare of the pull kept, own test inversion, and what is kept of the rest of the shift (own redraws of relations); printed values in brackets")
k = np.arange(-3, 5, .02)
for w, q in nam.items():
    for c in SET[1:]:
        i, j = at(w, "fp"), at(w, c); p = np.array([(np.abs(n[:, j] - a * n[:, i]) >= abs(b[j] - a * b[i])).mean() for a in k]); s = k[p > .05]; r = M[:, i] - b[i] * X0; t, z = np.bincount(G, M[:, j] * r, K), np.bincount(G, M[:, i] * r, K); v = np.percentile(draw @ t / (draw @ z), [2.5, 97.5]); dr = n[:, i] - n[:, j]; pp = P.loc[(q, c)]
        print(f"  {w:14s} {c:5s} pull {b[j] / b[i]:.2f} [{s.min():.2f},{s.max():.2f}] ({pp.kept:.2f} [{pp.kept_lo:.2f},{pp.kept_hi:.2f}]) | rest {t.sum() / z.sum():.3f} [{v[0]:.3f},{v[1]:.3f}] ({pp['rest']:.3f} [{pp.rest_lo:.3f},{pp.rest_hi:.3f}]) | slope lost {b[i] - b[j]:+.3f}, p that nothing is lost {pv(b[i] - b[j], dr):.3f}")
i = at("third", "fp"); print("\nthird minus mean of first and second, intact slope:", round(b[i] - (b[at('first', 'fp')] + b[at('second', 'fp')]) / 2, 3), "p", round(pv(b[i] - (b[at('first', 'fp')] + b[at('second', 'fp')]) / 2, n[:, i] - (n[:, at('first', 'fp')] + n[:, at('second', 'fp')]) / 2), 3), "| two-sided test at 5% needs a slope of", round(np.percentile(np.abs(n[:, i]), 95), 3), "| one-sided p", round((1 + (n[:, i] >= b[i]).sum()) / (N + 1), 4))
print("each distinct token pair once: ", "; ".join(f"{w} {b1[at(w, 'fp')]:+.3f} (p {pv(b1[at(w, 'fp')], n1[:, at(w, 'fp')]):.3f})" for w in ("first", "second", "third", "placebo S - s")))
print("\nthird model, intact, leaving one relation out: slope, p; share of the numerator and of the exposure's variance that the relation carries")
for r in np.argsort(-num[:, i]):
    a = (num[:, i].sum() - num[r, i]) / (den.sum() - den[r]); q = (nn[0].sum(1) - nn[0][:, r]) / (dn.sum(1) - dn[:, r]); print(f"  without {names[r]:14s} {a:+.3f} p {pv(a, q):.3f} | {num[r, i] / num[:, i].sum():+.2f} {den[r] / den.sum():.2f} | own slope third {num[r, i] / den[r]:+.2f}, first {num[r, at('first', 'fp')] / den[r]:+.2f}, second {num[r, at('second', 'fp')] / den[r]:+.2f}; third at 4 bits {num[r, at('third', 'rtn4')] / den[r]:+.2f}")
