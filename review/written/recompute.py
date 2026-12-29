"""Independent recomputation of the written-answer test. Written from the plan's text only
(docs/plan_investigacion.md, 'The final review and a further test: written answers'),
before opening src/written.py, src/write.py, src/confirm.py or the result tables."""
import gzip, json, os, re, string
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np, pandas as pd

W = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"  # the only line changed: it was the full path
OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
ITEMS = os.path.expanduser("~/.cache/compression-skill-vs-memory/items/testset_popqa_nodup.jsonl.gz")
PAIRS = {"first": ("1b-100b-perturbed", "1b-100b-standard"),
         "second": ("1b-100b-testset", "1b-100b-standard"),
         "third": ("1b-500b-perturbed", "1b-500b-standard")}
CONDS = ["fp", "rtn4", "mag30"]
DOSES = [0, 16, 64, 256]
READ = ["starts", "whole", "inside", "first"]
PUNCT = set(string.punctuation)


def norm(s):
    """lower case, no punctuation, no articles, single spaces (SQuAD style)"""
    s = "".join(c for c in s.lower() if c not in PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def load():
    meta = {}
    for l in gzip.open(ITEMS, "rt", encoding="utf8"):
        r = json.loads(l)
        m = json.loads(r["meta"])
        meta["popqa:%d" % m["orig_idx"]] = dict(
            question=m["question"], prop=m["prop"], forms=json.loads(m["possible_answers"]),
            inserted=r["text"].split("\nAnswer:", 1)[1].strip(), s_pop=m["s_pop"], o_pop=m["o_pop"],
            subj=m["subj"], counts=m["duplicates"])
    items = pd.read_csv(W + "results/confirm/items.csv")
    items = items[items.bench == "popqa"].reset_index(drop=True)
    ans = pd.read_csv(W + "results/written/answers.csv.gz", keep_default_na=False)
    gaps = pd.read_csv(W + "results/confirm/gaps.csv.gz")
    return meta, items, ans, gaps[gaps.bench == "popqa"]


def score(text, forms):
    t = norm(text.split("\n")[0])
    fs = [f for f in (norm(x) for x in forms) if f]
    first = norm(forms[0])
    return dict(starts=any(t.startswith(f) for f in fs), whole=t in fs, inside=any(f in t for f in fs),
                first=bool(first) and t == first,
                starts_word=any((t + " ").startswith(f + " ") for f in fs),
                inside_word=any((" " + f + " ") in (" " + t + " ") for f in fs), empty=t == "")


def table():
    meta, items, ans, gaps = load()
    s = pd.DataFrame([score(t, meta[u]["forms"]) for t, u in zip(ans.text, ans.uid)]).astype(float)
    d = pd.concat([ans.reset_index(drop=True), s], axis=1)
    g = gaps.groupby(["model", "condition", "uid"]).agg(mingap=("gap", "min"), strength=("centred", "mean")).reset_index()
    g["choice"] = (g.mingap > 0).astype(float)
    d = d.merge(g, on=["model", "condition", "uid"], how="left", validate="1:1")
    d = d.merge(items[["uid", "dose", "group"]], on="uid", validate="m:1")
    return meta, items, d


def cube(d, items, metrics):
    """metric -> (model, condition) -> vector over questions, in the order of items"""
    out = {}
    for m in metrics:
        p = d.pivot(index="uid", columns=["model", "condition"], values=m).loc[items.uid]
        out[m] = {k: p[k].to_numpy() for k in p.columns}
    return out


def points(cell, idx, cond, exp, std=None):
    """points added by copies at 16, 64, 256. idx: dose -> (B, n) resampled positions"""
    f = lambda model, k: cell[(model, cond)][idx[k]].mean(-1)
    e = {k: f(exp, k) - (f(std, k) if std else 0) for k in DOSES}
    return np.stack([e[k] - e[0] for k in DOSES[1:]], -1)


def interval(b, est=None, kind="percentile"):
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    if kind == "percentile":
        return lo, hi
    if kind == "basic":
        return 2 * est - hi, 2 * est - lo
    s = np.nanstd(b)
    return est - 1.96 * s, est + 1.96 * s


def rule(lo, hi, gainlo):
    if gainlo <= .05:
        return "no gain"
    return "most stays" if lo > .5 else "most is lost" if hi < .5 else "cannot be told"


def resample(items, B, seed):
    rng = np.random.default_rng(seed)
    dose = items.dose.to_numpy()
    true, boot = {}, {}
    for k in DOSES:
        w = np.where(dose == k)[0]
        true[k] = w[None]
        boot[k] = w[rng.integers(0, len(w), (B, len(w)))]
    return true, boot


def analyse(c, items, B=4000, seed=1, use_std=True, readings=READ, kinds=("percentile",)):
    true, boot = resample(items, B, seed)
    rows = []
    every = list(readings) + ["choice", "strength"]
    for name, (e, s) in PAIRS.items():
        s = s if use_std else None
        P = {(m, cd): (points(c[m], true, cd, e, s)[0], points(c[m], boot, cd, e, s)) for m in every for cd in CONDS}
        sh = lambda m, cd: (P[m, cd][0].mean() / P[m, "fp"][0].mean(), P[m, cd][1].mean(-1) / P[m, "fp"][1].mean(-1))
        for m in every:
            gain, gb = P[m, "fp"][0].mean(), P[m, "fp"][1].mean(-1)
            for cd in CONDS:
                est, b = P[m, cd]
                lo, hi = interval(b.mean(-1))
                r = dict(model=name, reading=m, condition=cd, p16=est[0], p64=est[1], p256=est[2], points=est.mean(), points_lo=lo, points_hi=hi)
                if cd == "fp":
                    rows.append(r)
                    continue
                x, xb = sh(m, cd)
                for kd in kinds:
                    lo, hi = interval(xb, x, kd)
                    q = dict(r, kind=kd, share=x, lo=lo, hi=hi)
                    q["rule"] = rule(lo, hi, interval(gb, gain, kd)[0]) if m != "strength" else ""
                    for j, k in enumerate(DOSES[1:]):
                        q[f"share{k}"] = est[j] / P[m, "fp"][0][j]
                        q[f"lo{k}"], q[f"hi{k}"] = interval(b[:, j] / P[m, "fp"][1][:, j])
                    for other in ("strength", "choice"):
                        if m == other:
                            continue
                        y, yb = sh(other, cd)
                        dl, dh = interval(xb - yb, x - y, kd)
                        q[f"minus_{other}"], q[f"minus_{other}_lo"], q[f"minus_{other}_hi"] = x - y, dl, dh
                        q[f"vs_{other}"] = "keeps more" if dl > 0 else "keeps less" if dh < 0 else "no clear difference"
                    rows.append(q)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    meta, items, d = table()
    assert len(d) == 5 * 3 * 2523 and d.notna().all().all()
    ms = READ + ["starts_word", "inside_word"]
    acc = d.groupby(["model", "condition", "dose"])[ms + ["choice", "strength", "empty"]].mean().reset_index()
    acc.to_csv(OUT + "accuracy.csv", index=False)
    c = cube(d, items, ms + ["choice", "strength"])
    r = analyse(c, items, readings=ms)
    r.to_csv(OUT + "shares.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_rows", 500)
    show = lambda t, cols: print(t[cols].round(3).to_string(), "\n")
    print(acc.round(3).to_string(), "\n")
    f, k = r[r.condition == "fp"], r[r.condition != "fp"]
    show(f, ["model", "reading", "p16", "p64", "p256", "points", "points_lo", "points_hi"])
    show(k, ["model", "reading", "condition", "points", "share", "lo", "hi", "rule", "minus_strength", "minus_strength_lo", "minus_strength_hi", "vs_strength", "minus_choice", "minus_choice_lo", "minus_choice_hi", "vs_choice"])
    show(k, ["model", "reading", "condition", "p16", "p64", "p256", "share16", "lo16", "hi16", "share64", "lo64", "hi64", "share256", "lo256", "hi256"])
