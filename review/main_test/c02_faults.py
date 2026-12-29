"""Task 2: anything odd in the 12 blocks of the first launch, above all (S, fp, piqa) and (e1, rtn4, piqa).
Checks: completeness, repeated values, saved blocks against gaps.csv, residual spread and slope against neighbours, changes along the order of scoring
(batches go from the longest question to the shortest, so a fault in the middle of a block shows as a break along length), and the explore half as a yardstick."""
import sys, json, hashlib, collections, time
os_env = __import__("os").environ; os_env["HF_HUB_OFFLINE"] = "1"
from base import *
sys.path.insert(0, "src")
import torch; torch.set_num_threads(1)
import fetch, items as I, score as S
from transformers import AutoTokenizer
g = raw(); it = pd.read_csv(R / "items.csv")
n = g.groupby(["bench", "m", "condition"]).agg(rows=("gap", "size"), q=("uid", "nunique"), nan=("gap", lambda x: x.isna().sum()), inf=("gap", lambda x: np.isinf(x).sum()), top=("gap", "max"), low=("gap", "min"))
print("rows per block:", n.groupby("bench")[["rows", "q", "nan", "inf"]].agg(["min", "max"]).to_string()); print("duplicated keys", g.duplicated(["model", "condition", "uid", "wrong"]).sum(), "| items repeated", it.uid.duplicated().sum(), "| piqa centred == gap:", bool((g[g.bench == "piqa"].gap == g[g.bench == "piqa"].centred).all()))
cfg = json.loads(Path("config.json").read_text()); tok = AutoTokenizer.from_pretrained(str(fetch.DATA / "models" / "1b-100b-standard")); CODE = [Path("src", f).read_text(encoding="utf8") for f in ("score.py", "compress.py")]; pos = {}; blocks = []; toks = {}
for b in cfg["benchmarks"]:
    byid = {i.uid: i for i in I.load(b)}; its = [byid[u] for u in it[it.bench == b].uid]; probes = [S.probe(tok, i) for i in its]
    print(b, "dose and half agree with the published items:", [i.dose for i in its] == list(it[it.bench == b].dose), {i.half for i in its})
    order = sorted(range(len(its)), key=lambda i: -len(probes[i][0])); pos[b] = pd.Series(np.argsort(order), index=[i.uid for i in its]); toks[b] = pd.DataFrame([(i.uid, k, r, w) for i, p in zip(its, probes) for k, (_, r, w) in enumerate(p[1])], columns=["uid", "wrong", "right", "wtok"])
    for m in cfg["models"]:
        for c in cfg["conditions"]:
            key = hashlib.sha256(json.dumps([CODE, torch.__version__, fetch.MODELS[m][1], c, probes, [i.group or None for i in its], [i.dose == 0 for i in its]]).encode()).hexdigest()[:24]; f = fetch.DATA / "blocks" / f"{key}.json"
            if not f.exists(): print("no saved block for", SHORT[m], c, b); continue
            v = np.array([x for r in json.loads(f.read_text()) for x in r]); mine = g[(g.model == m) & (g.condition == c) & (g.bench == b)][["gap", "centred"]].to_numpy(); blocks.append((f.stat().st_mtime, SHORT[m], c, b, float(np.abs(v - mine).max())))
print("\nsaved blocks in time order (finished at; largest difference from gaps.csv)")
for t, *x in sorted(blocks): print("  ", time.strftime("%d %H:%M", time.localtime(t)), *x)
toks["popqa"].to_csv(HERE / "tokens_popqa.csv", index=False)
vals = collections.Counter();
for (b, m, c), x in g.groupby(["bench", "m", "condition"]): vals.update({(b, u, w, round(v, 5)): 1 for u, w, v in zip(x.uid, x.wrong, x.gap)})
print("identical gaps for the same question in two different blocks:", sum(1 for v in vals.values() if v > 1), "of", len(vals))


def breaks(r):  # r in order of scoring: largest standardised jump of the mean and of log|r| between the two sides of any cut
    n = len(r); out = []
    for x in (r, np.log(np.abs(r - np.median(r)) + .05)):
        x = (x - x.mean()) / x.std(); k = np.arange(1, n); out.append(np.max(np.abs(np.cumsum(x)[:-1]) / np.sqrt(k * (n - k) / n) * ((k > 30) & (k < n - 30))))
    return out


print("\nresiduals of each intact block on the other four intact models, and of each compressed block on its own intact scores")
print("block; slope or R2; sd of residual; kurtosis; worst |residual| in sd; break in mean, in spread along the scoring order (about 3.2 is the 95% point for noise, checked below)")
rng = np.random.default_rng(1); null = np.array([breaks(rng.standard_t(6, 2000)) for _ in range(400)]); print("   95% point of the break statistics for pure noise:", np.percentile(null, 95, axis=0).round(2))
for b in BEN:
    V, rows, D = arrays(b); o = pos[b].loc[D["items"].index].to_numpy(); o = np.argsort(o)
    for c in SET:
        for m in MODELS:
            y = V[m, c]; z = np.stack([V[k, "fp"] for k in MODELS if k != m], 1) if c == "fp" else V[m, "fp"][:, None]
            dose = D["items"].dose.to_numpy(); Z = np.column_stack([np.ones(len(y)), z, *(dose == d for d in HIGH)]).astype(float); be = np.linalg.lstsq(Z, y, rcond=None)[0]; r = y - Z @ be; br = breaks(r[o])
            mark = " <== paused 8 h" if (b, m, c) == ("piqa", "S", "fp") else " <== last before the crash" if (b, m, c) == ("piqa", "e1", "rtn4") else ""
            print(f"   {b:5s} {c:5s} {m:2s} {(be[1] if c != 'fp' else 1 - r.var() / y.var()):.3f}  sd {r.std():.2f}  kurt {((r / r.std())**4).mean():.1f}  max {np.abs(r).max() / r.std():.1f}  breaks {br[0]:.1f} {br[1]:.1f}{mark}")
# the same residuals in the explore half, for the two suspicious blocks
e = pd.concat([pd.read_csv(Path("results") / d / "gaps.csv.gz") for d in ("pilot", "third", "second")]); e = e[(e.bench == "piqa") & e.condition.isin(["fp", "rtn4"])]; e["m"] = e.model.map({**SHORT, "1b-100b-copyright": "t"}); X = e.pivot(index="uid", columns=["m", "condition"], values="centred")
D = load()["piqa"]; Y = D["c"]
for nm, a, z in (("S fp on s fp", ("S", "fp"), ("s", "fp")), ("e1 rtn4 on e1 fp", ("e1", "rtn4"), ("e1", "fp")), ("e2 rtn4 on e2 fp", ("e2", "rtn4"), ("e2", "fp"))):
    out = []
    for Q in (X[[a, z]].dropna(), Y.loc[D["items"].dose == 0, [a, z]]): k = np.polyfit(Q[z], Q[a], 1); out.append(f"slope {k[0]:.3f}, level {k[1]:+.2f}, sd {np.std(Q[a] - np.polyval(k, Q[z])):.2f}")
    print("piqa", nm, "| explore:", out[0], "| reserved:", out[1])
