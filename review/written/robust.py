"""3a, 3d, 3e and the numbers behind the wording: do the verdicts move with the reading, the seed, the interval, the
standard model, the way of averaging the numbers of copies, or the subtraction of the points gained without copies?"""
import sys
from common import *

part = sys.argv[1]
d = scored()
LABEL = {"p_starts": "starts", "p_whole": "whole line", "p_inside": "inside", "p_first": "first form"}
pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 400, "display.max_colwidth", 60)


def verdicts(b, m, who, cd, kind="percentile", doses=HIGH, **kw):
    g = np.mean([b.added(m, who, "fp", k, **kw) for k in doses], 0)
    x = b.share(m, who, cd, doses, **kw)
    s, c = x - b.share("strength", who, cd, doses, **kw), x - b.share("choice", who, cd, doses, **kw)
    return dict(share=txt(x, kind), rule=rule(*ci(x, kind)[1:], ci(g, kind)[1]), minus_choice=txt(c, kind), vs_choice=versus(c, kind),
                minus_strength=txt(s, kind), vs_strength=versus(s, kind))


if part == "seeds":  # another seed, with the project's 2000 draws
    t, rows = wide(d, ["p_starts", "choice", "strength"]), []
    for seed in range(60):
        b = Boot(t, None, B=2000, seed=100 + seed)
        for who in PAIRS:
            for cd in ("rtn4", "mag30"):
                v = verdicts(b, "p_starts", who, cd)
                rows.append(dict(seed=seed, model=who, condition=cd, rule=v["rule"], vs_choice=v["vs_choice"], vs_strength=v["vs_strength"]))
    r = pd.DataFrame(rows)
    r.to_csv(OUT + "seeds.csv", index=False)
    for c in ("rule", "vs_choice", "vs_strength"):
        print(r.groupby(["model", "condition"])[c].value_counts().unstack().fillna(0).astype(int).to_string(), "\n")

if part == "long":  # 100,000 draws
    t, draws = wide(d, ["p_starts", "choice", "strength"]), {}
    for seed in range(20):
        b = Boot(t, None, B=5000, seed=1000 + seed)
        for who in PAIRS:
            x = b.share("p_starts", who, "rtn4")
            for n, y in (("share", x), ("minus strength", x - b.share("strength", who, "rtn4"))):
                draws.setdefault((who, n), []).append(y if seed == 0 else y[1:])
    for k, v in draws.items():
        v = np.concatenate(v)
        p = 2 * min((v[1:] > 0).mean(), (v[1:] < 0).mean()) if k[1] != "share" else np.nan
        print("100,000 draws, 4 bits", *k, "%.4f [%.4f, %.4f]" % ci(v), "two-sided p %.3f" % p, "| share above 0.5 in %.3f of draws" % (v[1:] > .5).mean() if k[1] == "share" else "")

if part == "readings":
    b = Boot(d, [*LABEL, "choice", "strength"], B=6000, seed=5)
    rows = []
    for m, l in LABEL.items():
        for who in PAIRS:
            for cd in ("rtn4", "mag30"):
                for kind in ("percentile", "basic", "normal"):
                    rows.append(dict(variant=f"{l}, {kind}", model=who, condition=cd, **verdicts(b, m, who, cd, kind)))
                rows.append(dict(variant=f"{l}, no standard model", model=who, condition=cd, **verdicts(b, m, who, cd, std=False)))
    r = pd.DataFrame(rows)
    r.to_csv(OUT + "variants.csv", index=False)
    print(r[(r.condition == "rtn4") & r.variant.str.contains("starts|percentile|no standard")].drop(columns="condition").to_string())
    base = r[r.variant == "starts, percentile"].set_index(["model", "condition"])
    print("\nVerdicts that differ from the rule's reading")
    for q in r.itertuples():
        z = base.loc[(q.model, q.condition)]
        ch = [f"{c}: {z[c]} -> {getattr(q, c)}" for c in ("rule", "vs_choice", "vs_strength") if z[c] != getattr(q, c)]
        if ch:
            print(q.model, q.condition, "|", q.variant, "|", "; ".join(ch))

if part == "copies":
    b = Boot(d, ["p_starts", "p_inside", "choice", "strength"], B=6000, seed=6)
    print("By number of copies: share kept, and against strength and choice. Then without 256 copies, and by question instead of by number of copies")
    rows = []
    for who in PAIRS:
        for cd in ("rtn4", "mag30"):
            for n, ks in (("16", [16]), ("64", [64]), ("256", [256]), ("16 and 64", [16, 64]), ("64 and 256", [64, 256]), ("all", HIGH)):
                g = [np.mean([b.added("p_starts", who, c, k) for k in ks], 0) for c in ("fp", cd)]
                rows.append(dict(model=who, condition=cd, copies=n, added_fp=txt(g[0]), added=txt(g[1]), points_lost=txt(g[0] - g[1]), **verdicts(b, "p_starts", who, cd, doses=ks)))
            w = np.array([b.n[k] for k in HIGH]) / sum(b.n[k] for k in HIGH)
            f = lambda m, c: sum(q * b.added(m, who, c, k) for q, k in zip(w, HIGH))
            x, s, c = (f(m, cd) / f(m, "fp") for m in ("p_starts", "strength", "choice"))
            rows.append(dict(model=who, condition=cd, copies="all, by question", added_fp=txt(f("p_starts", "fp")), added=txt(f("p_starts", cd)), points_lost=txt(f("p_starts", "fp") - f("p_starts", cd)),
                             share=txt(x), rule=rule(*ci(x)[1:], ci(f("p_starts", "fp"))[1]), minus_choice=txt(x - c), vs_choice=versus(x - c), minus_strength=txt(x - s), vs_strength=versus(x - s)))
    r = pd.DataFrame(rows)
    r.to_csv(OUT + "copies.csv", index=False)
    print(r[r.condition == "rtn4"].drop(columns="condition").to_string())
    print(r[r.condition == "mag30"][["model", "copies", "share", "rule", "vs_choice", "vs_strength"]].to_string())
    for who in PAIRS:
        a = [b.added("p_starts", who, "fp", k)[0] for k in HIGH]
        l = [a[j] - b.added("p_starts", who, "rtn4", k)[0] for j, k in enumerate(HIGH)]
        print(who, "part of the intact points from 16, 64, 256:", np.round(np.array(a) / sum(a), 3), "| part of the points lost:", np.round(np.array(l) / sum(l), 3))
    print("differences between models in the share at 4 bits, same questions and draws")
    for p, q in (("first", "third"), ("second", "third"), ("first", "second")):
        print(p, "minus", q, {n: txt(b.share("p_starts", p, "rtn4", ks) - b.share("p_starts", q, "rtn4", ks)) for n, ks in (("all", HIGH), ("256", [256]))})

    for w in PAIRS:
        print("share at 4 bits, 256 copies minus 64:", w, txt(b.share("p_starts", w, "rtn4", [256]) - b.share("p_starts", w, "rtn4", [64])))
    print("\n3e. Points on questions never inserted, exposed minus standard")
    for m in ("p_starts", "p_inside", "choice", "strength"):
        for who, (e, s) in PAIRS.items():
            z = {c: b.at(m, e, c, 0) - b.at(m, s, c, 0) for c in CONDS}
            print(f"{m:9} {who:6}", {c: txt(v) for c, v in z.items()}, "| change at 4 bits", txt(z["rtn4"] - z["fp"]),
                  "| exposed's own change", txt(b.at(m, e, "rtn4", 0) - b.at(m, e, "fp", 0)), "| standard's", txt(b.at(m, s, "rtn4", 0) - b.at(m, s, "fp", 0)))
    print("\nShare kept at 4 bits under other subtractions")
    for who, (e, s) in PAIRS.items():
        A = lambda c, k: b.at("p_starts", e, c, k)
        S = lambda c, k: b.at("p_starts", s, c, k)
        mean = lambda f: np.mean([f(k) for k in HIGH], 0)
        ways = {
            "the rule": lambda c: mean(lambda k: A(c, k) - S(c, k) - A(c, 0) + S(c, 0)),
            "exposed minus standard, nothing taken off at zero": lambda c: mean(lambda k: A(c, k) - S(c, k)),
            "exposed minus its own zero": lambda c: mean(lambda k: A(c, k) - A(c, 0)),
            "the intact zero gain taken off in both": lambda c: mean(lambda k: A(c, k) - S(c, k) - A("fp", 0) + S("fp", 0)),
            "out of the room left above zero copies": lambda c: mean(lambda k: (A(c, k) - A(c, 0)) / (1 - A(c, 0))),
            "raw accuracy, nothing taken off": lambda c: mean(lambda k: A(c, k))}
        for n, f in ways.items():
            print(f"{who:6} {n:52}", txt(f("rtn4") / f("fp")))

    print("\nHow much of the weakening the choice shows (4 bits and pruning)")
    for who in PAIRS:
        for cd in ("rtn4", "mag30"):
            c, w, s = (1 - b.share(m, who, cd) for m in ("choice", "p_starts", "strength"))
            print(who, cd, "lost: choice", txt(c), "| written", txt(w), "| strength", txt(s), "| loss of the choice over that of writing", txt(c / w), "| over that of strength", txt(c / s))
