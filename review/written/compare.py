"""Step 2: my estimates against results/written/written.csv and verdict.csv."""
from common import *

d = scored()
t = pd.read_csv(W + "results/written/written.csv", dtype={"copies": str})
v = pd.read_csv(W + "results/written/verdict.csv")
print(t.groupby(["reading", "quantity"]).size().unstack(0).fillna(0).astype(int).to_string())
mine = {"starts": "p_starts", "exact": "p_whole", "inside": "p_inside", "first form": "p_first", "choice": "choice", "strength": "strength"}
literal = {"starts": "starts", "exact": "whole", "inside": "inside", "first form": "first", "choice": "choice", "strength": "strength"}
b = Boot(d, sorted(set(mine.values()) | set(literal.values())), B=4000, seed=11)


def value(names, r):
    m, q = names[r.reading], r.quantity
    ks = HIGH if r.copies == "16 to 256" else [int(r.copies)]
    if q == "accuracy":
        return b.at(m, r.who, r.condition, ks[0])
    if q == "added":
        return np.mean([b.added(m, r.who, r.condition, k, zero=k != 0) for k in ks], 0)
    x = b.share(m, r.who, r.condition, ks)
    if q == "share kept":
        return x
    return x - b.share(names[q.split("minus ")[1]], r.who, r.condition, ks)


rows = []
for r in t.itertuples():
    a, l = ci(value(mine, r)), value(literal, r)[0]
    rows.append(dict(who=r.who, condition=r.condition, reading=r.reading, copies=r.copies, quantity=r.quantity, theirs=r.value, their_lo=r.lo, their_hi=r.hi,
                     whole_words=a[0], my_lo=a[1], my_hi=a[2], literal=l))
c = pd.DataFrame(rows)
c["diff_whole_words"], c["diff_literal"] = (c.whole_words - c.theirs), (c.literal - c.theirs)
c["diff_lo"], c["diff_hi"] = c.my_lo - c.their_lo, c.my_hi - c.their_hi
c.to_csv(OUT + "compare.csv", index=False)
print("rows", len(c), "| same definition: largest difference", c.diff_whole_words.abs().max(), "| above 0.001:", int((c.diff_whole_words.abs() > .001).sum()))
print("interval ends, one number (16 to 256): largest difference", c[c.copies == "16 to 256"][["diff_lo", "diff_hi"]].abs().max().round(4).to_dict())
big = c[c.diff_literal.abs() > .001]
print("literal reading of the text: above 0.001:", len(big), "of", len(c), "; largest by quantity\n", big.assign(a=big.diff_literal.abs()).groupby(["reading", "quantity"]).a.agg(["size", "max"]).round(3).to_string())
print(big[(big.copies == "16 to 256")][["who", "condition", "reading", "quantity", "theirs", "literal", "diff_literal"]].round(3).to_string())
print(v.round(4).to_string())
for who in PAIRS:
    for cd in ("rtn4", "mag30"):
        g = np.mean([b.added("p_starts", who, "fp", k) for k in HIGH], 0)
        x = b.share("p_starts", who, cd)
        print(who, cd, "points", txt(g), "share", txt(x), rule(*ci(x)[1:], ci(g)[1]), "| choice", txt(x - b.share("choice", who, cd)), versus(x - b.share("choice", who, cd)),
              "| strength", txt(x - b.share("strength", who, cd)), versus(x - b.share("strength", who, cd)))
s = d[(d.p_starts != d.starts_word) | (d.p_whole != d.whole) | (d.p_inside != d.inside_word)]
print("answers read otherwise because the project strips the text first:", len(s), s.groupby(["model", "condition"]).size().to_dict())
s = d[d.p_starts != d.starts]
print("answers right only as a cut word (literal start):", len(s)); print(s[["model", "condition", "dose", "text"]].sample(min(12, len(s)), random_state=0).to_string())
