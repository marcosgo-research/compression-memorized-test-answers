"""The numbers of the text that no table shows, each with the place that uses it. From the repository root:

    uv run --locked python -X utf8 tables/text_numbers.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

R = Path("results")
KEY = ["bench", "who", "condition", "quantity"]
T = pd.concat([pd.read_csv(R / "confirm" / f) for f in ("confirm.csv", "after.csv")]).set_index(KEY).sort_index()
MODELS, SETTINGS = ("first", "second", "third"), ("rtn4", "mag30")


def get(bench, who, condition, quantity):
    return T.loc[(bench, who, condition, quantity), ["value", "lo", "hi"]].to_numpy(float).ravel()


def show(what, values):
    print(f"{what}: " + ", ".join(v if isinstance(v, str) else f"{v:.3f}" for v in values))


print("Design")
s = pd.read_csv(R / "pilot/passages.csv")
ll = s[s["dose"] == 0].groupby(["model", "condition"])["ll"].mean()["1b-100b-standard"]
show("perplexity over intact, standard 100B, " + ", ".join(SETTINGS), [np.exp(ll["fp"] - ll[c]) for c in SETTINGS])
show("own part, share of variance, pooled", [get("pooled", m, "fp", "own size")[0] for m in MODELS])

print("\nResults")
limits = [get("pooled", m, c, f"memory minus {q}")[2] for m in MODELS for c in SETTINGS for q in ("shared", "unseen")]
show("rule 1, highest upper limit of 12", [max(limits)])
limits = [get(b, m, c, f"memory minus {q}")[2] for b in ("popqa", "piqa") for m in MODELS for c in SETTINGS for q in ("shared", "unseen")]
show("the same in each benchmark apart, of 24", [max(limits)])
few = [get("popqa, few answers", m, c, "memory minus shared") for m in MODELS for c in SETTINGS]
show("PopQA relations with few answers, memory minus shared, intervals with zero inside", [str(sum(r[2] >= 0 for r in few)), "of 6"])
show("part of the difference left against own preferences", [
    get("pooled", m, c, "memory minus own")[0] / get("pooled", m, c, "memory minus shared")[0] for c in SETTINGS for m in MODELS])
for m in MODELS[:2]:
    show(f"memory minus shared by copies, {m}, 4 bits", [f"{d}: " + "{:.2f} [{:.2f}, {:.2f}]".format(*get("pooled", m, "rtn4", f"memory minus shared, {d} copies")) for d in (16, 64, 256)])
for b in ("popqa", "piqa"):
    show(f"memory minus own, 4 bits, {b}", ["{:.3f} [{:.3f}, {:.3f}]".format(*get(b, m, "rtn4", "memory minus own")) for m in MODELS])
show("curve in the standard models, pooled", [get("pooled", m, c, "placebo, curve")[0] for m in ("standard 100B", "standard 500B") for c in SETTINGS])
for d in (0, 256):
    show(f"first, PopQA, {d} copies: distance, lost, turned wrong", [get("popqa", "first", c, f"{q}, {d} copies")[0] for c, q in (
        ("fp", "distance to the nearest wrong answer"), ("rtn4", "distance lost"), ("rtn4", "turned wrong"))])
show("third, pooled, turned wrong with 0, 16, 64 copies", [get("pooled", "third", "rtn4", f"turned wrong, {d} copies")[0] for d in (0, 16, 64)])
show("change in accuracy at 4 bits, never inserted", [get("pooled", m, "rtn4", "change in accuracy, never inserted")[0] for m in MODELS])
for b in ("popqa", "piqa"):
    show(f"never inserted, points above the standard model, {b}", ["{:.1f} [{:.1f}, {:.1f}]".format(
        *100 * get(b, m, "fp", "accuracy, never inserted, above the standard model")) for m in MODELS])
v = pd.read_csv(R / "confirm/verdicts.csv")
e = v[v["rule"] == "eligible"]
for b in ("popqa", "piqa"):
    x = e.loc[e["quantity"].str.contains(b), "value"]
    show(f"accuracy on never-inserted questions, lowest and highest, {b}", [x.min(), x.max()])

print("\nOne question in ten leaked")
extra = [get("pooled", m, "rtn4", "change in accuracy, 16 to 256 copies")[0] - get("pooled", m, "rtn4", "change in accuracy, never inserted")[0] for m in MODELS]
show("additional drop at 4 bits, points", [-10 * x for x in extra])
for c in ("fp", "rtn4"):
    show(f"inflation, points, {c}", [10 * get("pooled", m, c, "accuracy added by the copies")[0] for m in MODELS])

print("\nExploratory half")
x = s[(s["model"] == "1b-100b-perturbed") & (s["dose"] == 256)].groupby("condition")["exact"].agg(["sum", "size"])
show("passages with 256 copies recited exactly", [f"{c}: {int(x.loc[c, 'sum'])} of {int(x.loc[c, 'size'])}" for c in ("fp", "rtn4")])
m = s.groupby(["model", "dose", "condition"])["ll"].mean()
extra = m["1b-100b-perturbed"] - m["1b-100b-standard"]
show("their advantage in log-likelihood kept at 4 bits", [(extra[256, "rtn4"] - extra[0, "rtn4"]) / (extra[256, "fp"] - extra[0, "fp"])])
