"""3e, the cause: is the gain on questions never inserted a matter of format, or of answers inserted through other questions?"""
from common import *

d, (meta, items, *_ ) = scored(), load()
pd.set_option("display.width", 230, "display.max_columns", 50, "display.max_rows", 300)
total, own = {}, {}
for u, m in meta.items():
    f = norm(m["inserted"])
    total[f] = total.get(f, 0) + m["counts"]
    own[u] = (f, m["counts"])
here = pd.DataFrame([dict(uid=u, obj=own[u][0], elsewhere=total[own[u][0]] - own[u][1]) for u in items.uid])
FEW = {"genre", "sport", "religion", "country", "occupation"}
d = d.merge(here, on="uid")
d["few"] = np.where(d.group.isin(FEW), "few-answer relations", "names and places")
d["other"] = np.where(d.elsewhere > 0, "answer inserted elsewhere", "answer never inserted elsewhere")
z = d[d.dose == 0]
rng = np.random.default_rng(0)


def gain(t, m, e, s, c, B=4000):
    x = t[(t.model == e) & (t.condition == c)].set_index("uid")[m]
    v = (x - t[(t.model == s) & (t.condition == c)].set_index("uid")[m].loc[x.index]).to_numpy(float)
    b = np.r_[v.mean(), v[rng.integers(0, len(v), (B, len(v)))].mean(1)]
    return "%.3f [%.3f, %.3f]" % ci(b)


rows = []
for (few, other), t in [(("all", "all"), z), *[((a, "all"), g) for a, g in z.groupby("few")], *[(("all", a), g) for a, g in z.groupby("other")], *z.groupby(["few", "other"])]:
    for w, (e, s) in PAIRS.items():
        a = t[t.condition == "fp"].groupby("model")[["p_starts", "p_inside"]].mean()
        rows.append(dict(relations=few, answer=other, n=t.uid.nunique(), model=w, exposed=round(a.p_starts[e], 3), standard=round(a.p_starts[s], 3),
                         starts=gain(t, "p_starts", e, s, "fp"), starts_4bit=gain(t, "p_starts", e, s, "rtn4"), inside=gain(t, "p_inside", e, s, "fp"), choice=gain(t, "choice", e, s, "fp")))
r = pd.DataFrame(rows)
r.to_csv(OUT + "zero_copies.csv", index=False)
print(r.to_string())
f = z[z.condition == "fp"]
cut = pd.cut(f.elsewhere, [-1, 0, 16, 64, 256, 1e9], labels=["0", "1-16", "17-64", "65-256", "over 256"])
print("\nzero copies, intact, starts, by the copies its answer got through other questions\n", f.groupby([cut, "model"], observed=False).p_starts.mean().unstack().round(3).assign(n=f[f.model == "1b-100b-standard"].groupby(cut[f.model == "1b-100b-standard"], observed=False).size()).to_string())
print("\nhow many of the exposed models' right answers at zero copies have an answer inserted elsewhere:", f[f.p_starts == 1].groupby("model").elsewhere.agg(lambda v: round((v > 0).mean(), 3)).to_dict(), "| of all questions", round((here[here.uid.isin(z.uid)].elsewhere > 0).mean(), 3))
# is what is written an inserted answer at all, right or wrong?
ins = {k for k, v in total.items() if v > 0}
f = f.assign(said=[norm(t.strip().split("\n")[0]) for t in f.text])
print("answers written at zero copies that are an inserted answer, word for word:", f.assign(i=f.said.isin(ins)).groupby("model").i.mean().round(3).to_dict())

print("\nthe share kept at 4 bits when the zero-copy gain is taken off within each kind of question (answer inserted elsewhere or not)")
for w, (e, s) in PAIRS.items():
    for name, t in d.groupby("other"):
        b = Boot(t, ["p_starts"], B=4000, seed=8)
        print(w, name, b.n, txt(b.share("p_starts", w, "rtn4")), "| points", txt(np.mean([b.added("p_starts", w, "fp", k) for k in HIGH], 0)))
