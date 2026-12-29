"""Task 2: where the break of the paused block (S, intact, piqa) sits, against the explore half; and the two pairs of equal gaps."""
import sys; __import__("os").environ["HF_HUB_OFFLINE"] = "1"
from base import *
sys.path.insert(0, "src"); import fetch, items as I, score as Sc; from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(fetch.DATA / "models" / "1b-100b-standard")); ln = {i.uid: len(Sc.probe(tok, i)[0]) for i in I.load("piqa") if Sc.probe(tok, i)}
e = pd.concat([pd.read_csv(Path("results") / d / "gaps.csv.gz") for d in ("pilot", "third", "second")]); e = e[e.bench == "piqa"]; e = e[e.condition == "fp"].assign(m=lambda q: q.model.map(SHORT)).dropna(subset=["m"]).pivot_table(index="uid", columns="m", values="centred"); V = load()["piqa"]["c"].xs("fp", axis=1, level=1)
print("\nPIQA intact, S minus its line on s (dose 0 and inserted alike, standard models saw none), by position in the block (20 slices, first scored = longest). Mean, then sd")
for nm, x in (("explore", e), ("reserved (paused)", V)):
    x = x.assign(l=x.index.map(ln)).sort_values("l", ascending=False, kind="stable"); k = np.polyfit(x.s, x.S, 1); r = (x.S - np.polyval(k, x.s)).to_numpy(); print(f"  {nm:18s}", len(r), " ".join(f"{q.mean():+.2f}" for q in np.array_split(r, 20)), "|", " ".join(f"{q.std():.2f}" for q in np.array_split(r, 20)), f"| 95% limit of a slice mean {1.96 * r.std() / np.sqrt(len(r) / 20):.2f}")
v = raw(); v["k"] = v.gap.round(5); t = v.groupby(["bench", "uid", "wrong", "k"]).filter(lambda q: len(q) > 1) if False else v[v.duplicated(["bench", "uid", "wrong", "k"], keep=False)]; print("\nsame gap in two blocks (two pairs in 151,678, by chance):"); print(t[["uid", "wrong", "m", "condition", "gap", "centred"]].to_string(index=False))
# the last part of the block (shortest questions), where the pause fell: same slices in the explore half, and other pairs of models in the reserved half
print("\nmean residual of the shortest 5%, 10% and 20% of PIQA questions (standard error), each pair fitted by a line on all its questions")
def last(x, a, z): x = x[[a, z]].dropna(); x = x.assign(l=x.index.map(ln)).sort_values("l", ascending=False, kind="stable"); r = (x[a] - np.polyval(np.polyfit(x[z], x[a], 1), x[z])).to_numpy(); return " ".join(f"{r[-int(f * len(r)):].mean():+.2f} ({r.std() / np.sqrt(f * len(r)):.2f})" for f in (.05, .1, .2)) + f"  n {len(r)}, slope on length rank {np.polyfit(np.linspace(0, 1, len(r)), r, 1)[0]:+.2f}"
for nm, x in (("explore", e), ("reserved", V)):
    for a, z in (("S", "s"), ("e1", "s"), ("e2", "s"), ("e3", "s"), ("e3", "S")):
        if a in x and z in x: print(f"  {nm:9s} {a} on {z}: {last(x, a, z)}")
C = load()["piqa"]["c"]
for m in ("S", "s", "e1"): print(f"  reserved, {m} at 4 bits on {m} intact: {last(pd.DataFrame({'a': C[m, 'rtn4'], 'z': C[m, 'fp']}), 'a', 'z')}")
# what a fault in that slice could do to the third model's memory: drop the shortest 10% and 20%, or the whole paused block (use s as its standard)
it = load()["piqa"]["items"].dose; L = pd.Series(it.index.map(ln), it.index); 
def mem(k, st): d = {c: C["e3", c] - C[st, c] for c in SET}; f = lambda c: np.mean([d[c][k & (it == q)].mean() for q in HIGH]) - d[c][k & (it == 0)].mean(); return f("rtn4") / f("fp"), f("mag30") / f("fp")
al = pd.Series(True, it.index)
for nm, k, st in (("all questions, S (printed)", al, "S"), ("without the shortest 10%", L > L.quantile(.1), "S"), ("without the shortest 20%", L > L.quantile(.2), "S"), ("s instead of S, paused block not used", al, "s")): print(f"  third model, PIQA memory kept at 4 bits and 30% pruning, {nm}: " + " ".join(f"{v:.3f}" for v in mem(k, st)))
