"""3b and 3c: what is written instead of an answer lost at 4 bits, where it is lost, and whether the intact lead tells which."""
import re, glob
from common import *
from tokenizers import Tokenizer

d, (meta, *_ ) = scored(), load()
tok = Tokenizer.from_file(sorted(glob.glob(os.path.expanduser("~/.cache/compression-skill-vs-memory/models/**/tokenizer.json"), recursive=True))[0])
NAME = {e: w for w, (e, _) in PAIRS.items()}
kinds = {}
for m in meta.values():
    kinds.setdefault(m["prop"], set()).update(norm(f) for f in m["forms"])
VERB = re.compile(r"\b(is|was|are|were|has|had|have|be|been|plays|played|became|wrote|directed|by|he|she|it|they|you)\b")


def common(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def classify(text, uid):
    t, forms, prop = norm(text.strip().split("\n")[0]), [norm(f) for f in meta[uid]["forms"]], meta[uid]["prop"]
    w = t.split()
    if not w or any(w[i] == w[i + 1] == w[i + 2] for i in range(len(w) - 2)) or "Answer:" in text or "Question:" in text or sum(c.isalnum() or c.isspace() for c in t) < .8 * len(t):
        return "broken or empty"
    if VERB.search(t) or len(w) > 7:
        return "sentence" + (" with the answer in it" if any(f" {f} " in f" {t} " for f in forms) else "")
    if any(f and w[0] == f.split()[0] for f in forms):
        return "right first word, then something else"
    if any(f and len(os.path.commonprefix([t, f])) >= 3 for f in forms):
        return "right first letters (3 or more), then something else"
    if t in kinds[prop]:
        return "short, an accepted answer of another question of the relation"
    return "short, another name"


p = d.pivot(index=["uid", "dose", "group"], columns=["model", "condition"], values=["p_starts", "p_inside", "text", "mingap", "strength"])
rows = []
for model, who in NAME.items():
    for (uid, dose, group), r in p.iterrows():
        a, b = r["p_starts", model, "fp"], r["p_starts", model, "rtn4"]
        if a == b:
            continue
        x, y = r["text", model, "fp"].strip().split("\n")[0], r["text", model, "rtn4"].strip().split("\n")[0]
        right, wrong = (x, y) if a else (y, x)
        gold = max((norm(f) for f in meta[uid]["forms"] if (norm(right) + " ").startswith(norm(f) + " ")), key=len)
        ta, tb = tok.encode(" " + right).ids, tok.encode(" " + wrong).ids
        rows.append(dict(model=who, dose=dose, group=group, uid=uid, change="lost" if a else "won", question=meta[uid]["question"], intact=x, four_bits=y,
                         forms=" | ".join(meta[uid]["forms"][:4]), kind=classify(wrong, uid), same_words=common(norm(right).split(), norm(wrong).split()), same_tokens=common(ta, tb),
                         gold_words=len(gold.split()), gap_fp=r["mingap", model, "fp"], gap_rtn4=r["mingap", model, "rtn4"], choice_rtn4=r["mingap", model, "rtn4"] > 0))
e = pd.DataFrame(rows)
e.drop(columns=["question", "forms"]).to_csv(OUT + "changed.csv", index=False)  # without the text of the questions, which belongs to PopQA
pd.set_option("display.width", 260, "display.max_columns", 50, "display.max_rows", 500, "display.max_colwidth", 44)
h = e[e.dose > 0]
print("answers right when intact, lost and won at 4 bits")
base = d[d.model.isin(NAME) & (d.condition == "fp")].groupby(["model", "dose"]).p_starts.agg(["size", "sum"]).reset_index()
base["model"] = base.model.map(NAME)
n = e.groupby(["model", "dose", "change"]).size().unstack().reset_index()
print(base.merge(n, how="left").fillna(0).rename(columns={"size": "questions", "sum": "right_intact"}).to_string(), "\n")
for ch in ("lost", "won"):
    q = h[h.change == ch]
    print(ch.upper(), "16 to 256 copies:", len(q)); print(q.groupby(["kind", "model"]).size().unstack().fillna(0).astype(int).assign(all=lambda t: t.sum(axis=1), part=lambda t: (t["all"] / t["all"].sum()).round(3)).to_string())
    for col in ("same_words", "same_tokens"):
        print(f"  {col} before they part: 0 = {int((q[col] == 0).sum())} ({(q[col] == 0).mean():.3f}), 1 = {int((q[col] == 1).sum())}, 2 or more = {int((q[col] > 1).sum())};  by model at 0:", q.groupby("model")[col].apply(lambda v: round((v == 0).mean(), 3)).to_dict())
    print("  choice among four still right at 4 bits:", q.groupby("model").choice_rtn4.agg(["sum", "size", "mean"]).round(3).to_dict("index"), "\n")
z = e[(e.dose == 0)]
print("ZERO copies", z.groupby(["change", "kind"]).size().unstack(0).fillna(0).astype(int).to_string(), "\n")

print("3c. Lost in writing at 4 bits, by the intact nearest gap (answers right when intact, 16 to 256 copies)")
r = d[d.model.isin(NAME) & (d.dose > 0)].pivot(index=["uid", "dose", "model"], columns="condition", values=["p_starts", "mingap"]).reset_index()
k = pd.DataFrame(dict(uid=r["uid"], dose=r["dose"], model=r["model"].map(NAME), fp=r["p_starts", "fp"], rt=r["p_starts", "rtn4"], gap=r["mingap", "fp"], gap4=r["mingap", "rtn4"])).query("fp == 1").reset_index(drop=True)
k["lost"] = 1 - k.rt
k["bin"] = pd.cut(k.gap, [-99, 2, 4, 6, 8, 99])
print(k.groupby(["model", "bin"], observed=False).lost.agg(["size", "mean"]).round(3).unstack(0).to_string())
print(k.groupby(["dose", "bin"], observed=False).lost.agg(["size", "mean"]).round(3).unstack(0).to_string())


def auc(x, y):
    rk = pd.Series(x).rank().to_numpy(); n1 = y.sum(); n0 = len(y) - n1
    return (rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def logit(X, y):
    X = np.column_stack([np.ones(len(y)), X]); b = np.zeros(X.shape[1])
    for _ in range(60):
        q = 1 / (1 + np.exp(-X @ b)); H = X.T @ (X * (q * (1 - q))[:, None]) + 1e-9 * np.eye(len(b)); s = np.linalg.solve(H, X.T @ (y - q)); b += s
        if abs(s).max() < 1e-9:
            break
    q = np.clip(1 / (1 + np.exp(-X @ b)), 1e-12, 1 - 1e-12)
    return b, np.sqrt(np.diag(np.linalg.inv(H))), 2 * (y * np.log(q) + (1 - y) * np.log(1 - q)).sum()


from scipy.stats import chi2
for who, g in [*k.groupby("model"), ("all", k)]:
    y = g.lost.to_numpy(); dose = np.column_stack([g.dose == 64, g.dose == 256]).astype(float)
    b1, s1, l1 = logit(g[["gap"]].to_numpy(), y); _, _, ld = logit(dose, y); b2, s2, l2 = logit(np.column_stack([g.gap, dose]), y); l0 = logit(np.zeros((len(y), 0)), y)[2]
    print(f"{who:6} n {len(y)} lost {int(y.sum())} | AUC of the gap (low = lost) {auc(-g.gap.to_numpy(), y):.3f} | per logit of lead, log-odds {b1[1]:.3f} (se {s1[1]:.3f}) | deviance explained: gap {1 - l1 / l0:.3f}, copies {1 - ld / l0:.3f}, both {1 - l2 / l0:.3f}"
          f" | copies beyond gap p {chi2.sf(l2 - l1, 2):.2g}, gap beyond copies p {chi2.sf(l2 - ld, 1):.2g} | with both: gap {b2[1]:.3f}, 64 copies {b2[2]:.2f}, 256 copies {b2[3]:.2f}")
m = np.column_stack([k.model == "second", k.model == "third"]).astype(float); dose = np.column_stack([k.dose == 64, k.dose == 256]).astype(float)
b, s, l = logit(np.column_stack([k.gap, m]), k.lost.to_numpy()); print("gap + model:", b.round(3), "se", s.round(3))
b, s, l = logit(np.column_stack([k.gap, dose, m]), k.lost.to_numpy()); print("gap + copies + model:", b.round(3), "se", s.round(3))
print("mean intact lead of the answers written right:", k.groupby(["model", "dose"]).gap.agg(["size", "median"]).round(2).unstack(0).to_string())
print("lost in writing, choice still right at 4 bits:", k[k.lost == 1].groupby("model").gap4.apply(lambda v: (int((v > 0).sum()), len(v))).to_dict())
