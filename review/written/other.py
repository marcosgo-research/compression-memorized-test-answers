"""3f: length limit, empty answers, short forms and chance matches, duplicated questions and answers, few-answer relations."""
import glob
from collections import Counter
from common import *
from tokenizers import Tokenizer

d, (meta, items, *_ ) = scored(), load()
tok = Tokenizer.from_file(sorted(glob.glob(os.path.expanduser("~/.cache/compression-skill-vs-memory/models/**/tokenizer.json"), recursive=True))[0])
pd.set_option("display.width", 230, "display.max_columns", 50, "display.max_rows", 300, "display.max_colwidth", 70)
F = {u: [f for f in map(norm, meta[u]["forms"]) if f] for u in items.uid}

d["tokens"] = [len(x.ids) for x in tok.encode_batch(d.text.tolist())]
d["newline"] = d.text.str.lstrip().str.contains("\n")
d["cut"] = (d.tokens >= 16) & ~d.newline
print("reach 16 tokens without a new line:", int(d.cut.sum()), "of", len(d), "\n", d.assign(hi=d.dose > 0).groupby(["model", "condition", "hi"]).cut.agg(["sum", "mean"]).round(3).unstack().to_string())
c = d[d.cut]
could = [any(f.startswith(norm(t.strip().split("\n")[0])) and f != norm(t.strip().split("\n")[0]) for f in F[u]) for t, u in zip(c.text, c.uid)]
print("cut answers that could still have become right by starting (what is written is the beginning of a form):", sum(could)); print(c[could][["model", "condition", "dose", "text"]].to_string())
print("cut and right by starting:", int(c.p_starts.sum()), "| cut and right inside only:", int(((c.p_inside == 1) & (c.p_starts == 0)).sum()))
long = {u: min(len(tok.encode(" " + f).ids) for f in meta[u]["forms"]) for u in items.uid}
print("questions whose shortest form has more than 16 tokens:", sum(v > 16 for v in long.values()))
print("empty answers:", {k: int(v) for k, v in d[d.text.str.strip() == ""].groupby(["model", "condition"]).size().items()}, "| start with a new line:", {k: int(v) for k, v in d[d.text.str.lstrip(" ").str.startswith("\n")].groupby(["model", "condition"]).size().items()})
print("blank or 'Answer:'/'Question:' inside:", int(d.text.str.contains("Answer:|Question:").sum()))

short = {u for u in F if min(len(f) for f in F[u]) <= 3}
one = {u for u in F if min(len(f) for f in F[u]) <= 5}
print("\nquestions with a form of 3 letters or fewer:", len(short), items[items.uid.isin(short)].groupby("dose").size().to_dict(), "| 5 or fewer:", len(one), items[items.uid.isin(one)].groupby("dose").size().to_dict())
r = d[d.p_starts == 1].copy()
r["by"] = [max((f for f in F[u] if (norm(t.strip().split("\n")[0]) + " ").startswith(f + " ")), key=len) for t, u in zip(r.text, r.uid)]
q = r[r.by.str.len() <= 3]
print("right answers owed to a form of 3 letters or fewer only:", len(q), "of", len(r), Counter(q.by).most_common(12)); print(q.groupby(["model", "condition"]).size().to_dict())

print("\nchance: each answer against the forms of another question of the same relation and number of copies (20 shuffles)")
rng = np.random.default_rng(0); out = []
sub = d[d.condition.isin(["fp", "rtn4"])]
T = {(m, c): dict(zip(g.uid, g.text)) for (m, c), g in sub.groupby(["model", "condition"])}
S = {k: {u: norm(t.strip().split("\n")[0]) + " " for u, t in v.items()} for k, v in T.items()}
groups = [g.uid.to_numpy() for _, g in items[items.dose > 0].groupby(["group"])] ; dose = dict(zip(items.uid, items.dose))
for k, s in S.items():
    hit = n = 0
    for _ in range(20):
        for g in groups:
            if len(g) > 1:
                for u, o in zip(g, np.roll(g[rng.permutation(len(g))], 0)):
                    if u != o:
                        n += 1; hit += any(s[u].startswith(f + " ") for f in F[o])
    out.append(dict(model=k[0], condition=k[1], chance=hit / n))
print(pd.DataFrame(out).pivot(index="model", columns="condition", values="chance").round(4).to_string())

full = pd.DataFrame([dict(uid=u, q=m["question"], prop=m["prop"], obj=norm(m["forms"][0]), counts=m["counts"], inserted=norm(m["inserted"]), subj=m["subj"]) for u, m in meta.items()])
print("\ncopies in items.csv equal the suite's counts:", bool((items.set_index("uid").dose == full.set_index("uid").counts.loc[items.uid]).all()), "| inserted text is the first form:", float((full.inserted == full.obj).mean().round(4)))
print("counts in the suite:", full.counts.value_counts().sort_index().to_dict())
here = full[full.uid.isin(set(items.uid))]
dup = here[here.duplicated("q", keep=False)]
print("same question text twice in the test:", len(dup), "| same question text as another inserted question of the suite:", end=" ")
ins = full[full.counts > 0].groupby("q").uid.apply(set).to_dict()
other = here[[bool(ins.get(q, set()) - {u}) for q, u in zip(here.q, here.uid)]]
print(len(other), other.groupby("counts").size().to_dict())
ans_in = full[full.counts > 0].groupby("obj").counts.sum().to_dict()
here = here.assign(total=[ans_in.get(o, 0) - (c if c > 0 else 0) for o, c in zip(here.obj, here.counts)])
print("answer also inserted through other questions:", here.assign(yes=here.total > 0).groupby("counts").yes.agg(["sum", "mean"]).round(3).to_dict("index"))
z = d[(d.dose == 0) & (d.condition == "fp")].merge(here[["uid", "total"]], on="uid")
print("zero copies, intact, by whether the answer itself was inserted elsewhere:\n", z.assign(elsewhere=z.total > 0).groupby(["model", "elsewhere"]).p_starts.agg(["size", "mean"]).round(3).unstack().to_string())

FEW = {"genre", "sport", "religion", "country", "occupation"}
sets = {"all": set(items.uid), "no form of 3 letters or fewer": set(items.uid) - short, "no form of 5 letters or fewer": set(items.uid) - one,
        "answer not inserted elsewhere": set(here[here.total == 0].uid), "without few-answer relations": set(items[~items.group.isin(FEW)].uid),
        "question text not shared with an inserted one": set(items.uid) - set(other.uid) - set(dup.uid)}
print("\nshare kept at 4 bits on parts of the questions")
for n, keep in sets.items():
    b = Boot(d, ["p_starts", "strength"], B=3000, seed=3, keep=keep)
    print(f"{n:46}", b.n, {w: txt(b.share("p_starts", w, "rtn4")) + " " + versus(b.share("p_starts", w, "rtn4") - b.share("strength", w, "rtn4")) for w in PAIRS})

print("\nresampling answers (all questions with one answer together) instead of questions")
obj = full.set_index("uid").obj; it = items.assign(obj=obj.loc[items.uid].to_numpy())
for w, (e, s) in PAIRS.items():
    x = {c: (d[(d.model == e) & (d.condition == c)].set_index("uid").p_starts - d[(d.model == s) & (d.condition == c)].set_index("uid").p_starts).loc[it.uid].to_numpy() for c in ("fp", "rtn4")}
    m = {}
    for k in DOSES:
        g = it.dose.to_numpy() == k; code = pd.factorize(it.obj[g])[0]; n = code.max() + 1
        size, tot = np.bincount(code), {c: np.bincount(code, x[c][g]) for c in x}
        W_ = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), 4000)])
        m[k] = {c: (W_ @ tot[c]) / (W_ @ size) for c in x}
    f = lambda c: np.mean([m[k][c] - m[0][c] for k in HIGH], 0)
    print(w, txt(f("rtn4") / f("fp")))
