"""Task 4: is the larger contrast of the third model an artefact of a small or noisy denominator, of dose 16, or of a few questions?"""
from base import *
rng = np.random.default_rng(404); B = 3000; keep = {}
def shared(V, i0, W0, e, c):
    X = np.stack([V[e, "fp"][i0], V[e, c][i0], V["s", "fp"][i0], V["S", "fp"][i0]], 1); C = covs(W0, X); return (C[:, 1, 2] / C[:, 0, 2] + C[:, 1, 3] / C[:, 0, 3]) / 2
for b in BEN:
    V, rows, D = arrays(b); W = {d: wts(rng, len(i), B) for d, i in rows.items()}; i0 = rows[0]
    print(f"\n== {b}: memorized advantage by dose, logits (z = value over standard error), then kept rtn4, mag30")
    for e in EXP:
        d_ = {c: V[e, c] - V[STD[e], c] for c in SET}; A = {(d, c): W[d] @ d_[c][rows[d]] - W[0] @ d_[c][i0] for d in HIGH for c in SET}
        print(f"  {e}", "; ".join(f"{d}: {A[d, 'fp'][0]:.2f} (z {A[d, 'fp'][0] / A[d, 'fp'][1:].std():.0f}) {A[d, 'rtn4'][0] / A[d, 'fp'][0]:.2f} {A[d, 'mag30'][0] / A[d, 'fp'][0]:.2f}" for d in HIGH))
        for c in SET[1:]:
            sh = shared(V, i0, W[0], e, c); sm = lambda ds, cc: sum(A[d, cc] for d in ds)
            for nm, ds in (("all", HIGH), ("16 only", (16,)), ("64 and 256", (64, 256)), ("256 only", (256,))): keep[b, e, c, nm] = sm(ds, c) / sm(ds, "fp") - sh
            solo = {cc: np.mean([W[d] @ V[e, cc][rows[d]] for d in HIGH], 0) - W[0] @ V[e, cc][i0] for cc in ("fp", c)}; keep[b, e, c, "exposed model alone, no standard model"] = solo[c] / solo["fp"] - sh
            # robust: 10% trimmed at each end on the loss itself, question by question: advantage left minus shared x advantage intact
            tr = lambda v, f=.1: np.sort(v)[int(f * len(v)):len(v) - int(f * len(v))].mean(); loss = d_[c] - sh[0] * d_["fp"]; base = tr(loss[i0]); r = np.mean([tr(loss[rows[d]]) - base for d in HIGH]) / np.mean([tr(d_["fp"][rows[d]]) - tr(d_["fp"][i0]) for d in HIGH]); keep[b, e, c, "trimmed 10% each end"] = np.r_[r, np.full(B, np.nan)]
            md = np.mean([np.median(loss[rows[d]]) - np.median(loss[i0]) for d in HIGH]) / np.mean([np.median(d_["fp"][rows[d]]) - np.median(d_["fp"][i0]) for d in HIGH]); keep[b, e, c, "medians"] = np.r_[md, np.full(B, np.nan)]
            # the questions that push the contrast down most: drop the k worst of each dose
            for frac in (.05, .10):
                rr = {d: rows[d][np.argsort(loss[rows[d]])[int(np.ceil(frac * len(rows[d]))):]] for d in HIGH}; v = np.mean([d_[c][rr[d]].mean() for d in HIGH]) - d_[c][i0].mean(); u = np.mean([d_["fp"][rr[d]].mean() for d in HIGH]) - d_["fp"][i0].mean(); keep[b, e, c, f"without the {frac:.0%} most favourable of each dose"] = np.r_[v / u - sh[0], np.full(B, np.nan)]
            keep[b, e, c, "memory kept"] = sm(HIGH, c) / sm(HIGH, "fp"); keep[b, e, c, "shared kept"] = sh; k = np.concatenate([rows[d] for d in HIGH]); keep[b, e, c, "share of inserted questions that lose more than the shared rate"] = np.r_[(loss[k] < loss[i0].mean()).mean(), np.full(B, np.nan)]
f = lambda v: ci(v, 2) if np.isfinite(v[1:]).any() else f"{v[0]:+.2f}"
for c in SET[1:]:
    print(f"\n== {c}: memory minus shared, pooled: first | second | third   || third by benchmark")
    for nm in dict.fromkeys(k[3] for k in keep): print(f"  {nm:62s}", " | ".join(f((keep["popqa", e, c, nm] + keep["piqa", e, c, nm]) / 2) for e in EXP), " || ", f(keep["popqa", "e3", c, nm]), f(keep["piqa", "e3", c, nm]))
    p = {e: {nm: (keep["popqa", e, c, nm] + keep["piqa", e, c, nm]) / 2 for nm in ("all", "memory kept", "shared kept", "16 only", "64 and 256")} for e in EXP}
    for o in ("e1", "e2"): print(f"  third minus {o}:", "; ".join(f"{nm} {ci(p['e3'][nm] - p[o][nm], 2)}" for nm in p[o]), "(questions resampled together)")
