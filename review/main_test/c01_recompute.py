"""Task 1: every quantity behind rules 1 and 2, eligibility and the no-verdict tables, own code; compared with results/confirm/confirm.csv."""
from base import *
rng = np.random.default_rng(101); B = 2000; mine = {}
J = lambda C, i, j, p, q: C[:, i, j] - C[:, i, p] * C[:, j, q] / C[:, p, q]
def study(V, rows):
    W = {d: wts(rng, len(i), B) for d, i in rows.items()}; cols = [(m, c) for m in MODELS for c in SET]; ix = {k: j for j, k in enumerate(cols)}
    X = np.stack([V[k][rows[0]] for k in cols], 1); C = covs(W[0], X); q = {}; sh = {}; osz = {}
    for e in EXP:
        s, o = ix[STD[e], "fp"], ix[OTH[e], "fp"]; f = ix[e, "fp"]
        adv = {c: np.mean([W[d] @ (V[e, c] - V[STD[e], c])[rows[d]] for d in HIGH if len(rows[d])], 0) - W[0] @ (V[e, c] - V[STD[e], c])[rows[0]] for c in SET}
        size = C[:, f, s] * C[:, f, o] / C[:, s, o]; own = C[:, f, f] - size; osz[e] = own
        for c in SET:
            i = ix[e, c]; sh[e, c] = (C[:, i, s] / C[:, f, s] + C[:, i, o] / C[:, f, o]) / 2; m = adv[c] / adv["fp"]; u = (W[0] @ X[:, i]) / (W[0] @ X[:, f]); w = (C[:, i, f] - sh[e, c] * size) / own
            for k, v in {"memory kept": m, "shared kept": sh[e, c], "unseen kept": u, "own kept": w, "memory minus shared": m - sh[e, c], "memory minus unseen": m - u, "own minus shared": w - sh[e, c], "memory minus own": m - w, "own size": own / C[:, f, f]}.items(): q[k, e, c] = v
    sums = {c: [0, 0] for c in SET}
    for a, b in (("e1", "e3"), ("e2", "e3"), ("e1", "e2")):
        fa, fb = ix[a, "fp"], ix[b, "fp"]; s, S = ix["s", "fp"], ix["S", "fp"]; ways = [(S, s)] if b == "e3" else [(s, S), (S, s)]
        T = np.mean([J(C, fa, fb, p, r) for p, r in ways], 0)
        for c in SET:
            L = np.mean([J(C, ix[a, c], fb, p, r) + J(C, fa, ix[b, c], p, r) for p, r in ways], 0) / 2; sums[c][0] = sums[c][0] + L; sums[c][1] = sums[c][1] + T
            q["trace share", a + b, c] = T / np.sqrt(osz[a] * osz[b]); q["trace kept", a + b, c] = L / T; q["trace minus shared", a + b, c] = L / T - (sh[a, c] + sh[b, c]) / 2
    for c in SET: q["trace kept", "all", c] = sums[c][0] / sums[c][1]; q["trace minus shared", "all", c] = q["trace kept", "all", c] - (sh["e1", c] + sh["e2", c] + sh["e3", c]) / 3
    return q
for b in BEN:
    V, rows, D = arrays(b); mine[b] = study(V, rows)
    if b == "popqa":
        few = D["items"].group.isin(FEW).to_numpy()
        for nm, k in (("popqa, few answers", few), ("popqa, other relations", ~few)): mine[nm] = study(V, {d: i[k[i]] for d, i in rows.items()})
mine["pooled"] = {k: (mine["popqa"][k] + mine["piqa"][k]) / 2 for k in mine["popqa"]}
t = pd.read_csv(R / "confirm.csv"); who = {"first": "e1", "second": "e2", "third": "e3", "first and third": "e1e3", "second and third": "e2e3", "first and second": "e1e2", "all pairs": "all"}
bad = n = 0; worst = [0, 0, 0]
for r in t.itertuples():
    k = (r.quantity, who.get(r.who), r.condition)
    if r.bench not in mine or k not in mine[r.bench]: continue
    v = mine[r.bench][k]; lo, hi = np.nanpercentile(v[1:], [2.5, 97.5]); se = np.nanstd(v[1:]); n += 1; worst[0] = max(worst[0], abs(v[0] - r.value))
    if se > 1e-9 and "few" not in r.bench and "other" not in r.bench: worst[1] = max(worst[1], abs(lo - r.lo) / se, abs(hi - r.hi) / se)
    if abs(v[0] - r.value) > 1e-6 or (se > 1e-9 and max(abs(lo - r.lo), abs(hi - r.hi)) > .25 * se): bad += 1; print("differs:", r.bench, k, ci(v), "printed", round(r.value, 3), round(r.lo, 3), round(r.hi, 3))
print(f"{n} rows compared; largest difference of a point value {worst[0]:.2e}; largest difference of a limit {worst[1]:.2f} standard errors; flagged {bad}")
for c in SET[1:]:
    for e in EXP: print("rule 1", c, e, *(f"| {q}: {ci(mine['pooled'][q, e, c])}" for q in ("memory minus shared", "memory minus unseen")))
for p in ("e1e3", "e2e3", "e1e2"): print("rule 2", p, *(f"| {b}: {ci(mine[b]['trace share', p, 'fp'])}" for b in ("popqa", "piqa", "popqa, few answers", "popqa, other relations")))
D = load()
for b in BEN:
    k = (D[b]["items"].dose == 0).to_numpy(); n = k.sum(); a = (D[b]["worst"][k] > 0).mean(); print(b, "accuracy", {m: f"{a[m, 'fp']:.3f} (lo {a[m, 'fp'] - 1.96 * np.sqrt(a[m, 'fp'] * (1 - a[m, 'fp']) / n):.3f})" for m in MODELS})
v = pd.read_csv(R / "verdicts.csv"); L = pd.read_csv(R / "leaning.csv").set_index(["who", "condition"]); M = t[(t.bench == "popqa") & (t.who == "all models") & (t.quantity == "memory kept") & (t.condition == "rtn4")].iloc[0]
x = L.loc[("all models", "rtn4")]; th = L.loc[("third", "fp")]; ok = th.slope > 0 and th.p < .05
want = [bool(r.lo > (.25 if "popqa" in r.quantity else .5)) if r.rule == "eligible" else r.hi < -.05 if r.rule[0] == "1" else r.lo > .1 if r.rule[0] == "2" else ok if r.rule[0] == "3" else ok and x.kept_lo > M.hi if r.rule[0] == "4" else ok and x.kept_lo > x.rest_hi for r in v.itertuples()]
print("verdicts by the text of the rules equal to printed:", list(map(bool, want)) == list(v.passed), "| rows", len(v)); (HERE / "c01_boot.pkl").write_bytes(pickle.dumps({k: {q: mine[k][q] for q in mine[k] if "fp" not in q or q[0] == "trace share"} for k in ("popqa", "piqa", "pooled")}))
