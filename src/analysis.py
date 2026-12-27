"""How much of a model's memorized advantage and of its skill survives compression.

    uv run --locked python -X utf8 src/analysis.py results/<name>

Everything is measured in logits, on the gap between the right answer's token and a wrong one's.

Skill: the mean gap in the standard model, which saw none of the items.
Memory at dose d: how much larger the gap is in the exposed model than in the standard one, for items inserted
d times, minus the same difference for items never inserted.
Kept: the value under compression divided by the value in the intact model.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HIGH = (16, 64, 256)  # doses in the main contrast, each weighted alike
COLLAPSE = 3.0  # perplexity over three times the intact model's
REACH = 0.5  # the equal-strength check counts for a dose when this share of its items is within reach
TARGET = 1.25  # the primary setting of each family is the one whose perplexity ratio is closest to this


class Bench:
    """One benchmark: conditions x items arrays for both models, items in the same order everywhere."""

    def __init__(self, gaps, items, bench):
        its = items[items["bench"] == bench].set_index("uid")
        g = gaps[gaps["bench"] == bench]
        per = g.groupby(["model", "condition", "uid"]).agg(gap=("centred", "mean"), worst=("gap", "min"),
                                                         wrong=("gap", "size")).reset_index()
        per["right"] = (per["worst"] > 0).astype(float)
        both = per.groupby("condition")["model"].nunique()
        self.name = bench
        self.conditions = [c for c in dict.fromkeys(g["condition"]) if both[c] == 2]
        self.dose = its["dose"].to_numpy()
        self.chance = float((1 / (per.groupby("uid")["wrong"].first() + 1)).mean())

        def cube(role, value):
            m = per[per["model"].str.endswith(role)].pivot(index="condition", columns="uid", values=value)
            m = m.loc[self.conditions, its.index]
            assert m.notna().all(axis=None), f"{bench}: missing scores"
            return m.to_numpy()

        self.gap = {r: cube(r, "gap") for r in ("perturbed", "standard")}
        self.right = {r: cube(r, "right") for r in ("perturbed", "standard")}
        self.where = {int(d): np.flatnonzero(self.dose == d) for d in np.unique(self.dose)}

    def resample(self, rng):
        return {d: rng.choice(w, len(w)) for d, w in self.where.items()}


def _skill_memory(p, s, take, chance=0.0):
    """Skill per condition, and memory as {dose: per condition}."""
    skill = s[:, np.concatenate(list(take.values()))].mean(1) - chance
    unexposed = (p[:, take[0]] - s[:, take[0]]).mean(1)
    return skill, {d: (p[:, i] - s[:, i]).mean(1) - unexposed for d, i in take.items() if d}


def _bend(x):
    return np.stack([np.ones_like(x), x, x * np.abs(x)])


def equal_strength(p, s, take):
    """{dose: gap that exposed items keep beyond what never-inserted ones of the same intact strength keep}.

    A curve gap left = a + b g + c g|g| is fitted on never-inserted items and applied to each exposed item's
    intact gap g. The extra is zero when damage depends only on how strong an answer is.

    The curve for one model is fitted with the other model's gap as instrument. A plain fit would take gaps that
    are large by luck for skill, and compression would seem to shrink skill.
    """
    never = take[0]
    curves = []
    for other, own in ((p, s), (s, p)):
        z = _bend(other[0, never])
        # Least squares gives the exact solution, and does not stop the run on a degenerate draw of few items.
        curves.append(np.linalg.lstsq(z @ _bend(own[0, never]).T, z @ own[:, never].T, rcond=None)[0])
    curve = np.mean(curves, 0)
    return {d: (p[:, i] - curve.T @ _bend(p[0, i])).mean(1) for d, i in take.items() if d}


def within_reach(b):
    """Per dose, the share of exposed items whose intact gap lies in the range of the never-inserted ones.

    In simulations the equal-strength check is off by under 1 point above one half, and by 5 to 9 below 0.3."""
    p = b.gap["perturbed"][0]
    top = np.quantile(p[b.where[0]], 0.99)
    return {d: float((p[i] <= top).mean()) for d, i in b.where.items() if d}


def estimate(b, take):
    """All quantities for one draw of items, as {name: value per condition}. The intact model comes first."""
    p, s = b.gap["perturbed"], b.gap["standard"]
    skill, memory = _skill_memory(p, s, take)
    high = [d for d in HIGH if d in memory]
    out = {"skill": skill, "memory": np.mean([memory[d] for d in high], 0)}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["skill_kept"] = skill / skill[0]
        out["memory_kept"] = np.mean([memory[d] / memory[d][0] for d in high], 0)
        out["contrast"] = out["memory_kept"] - out["skill_kept"]
        own = p[:, take[0]].mean(1)  # check: skill measured in the exposed model itself
        out["contrast_own_skill"] = out["memory_kept"] - own / own[0]
        acc_skill, acc_memory = _skill_memory(b.right["perturbed"], b.right["standard"], take, b.chance)
        out["accuracy_skill_kept"] = acc_skill / acc_skill[0]
        out["accuracy_memory_kept"] = np.mean([acc_memory[d] / acc_memory[d][0] for d in high], 0)
        extra = equal_strength(p, s, take)
        for d in memory:
            out[f"kept_{d}"] = memory[d] / memory[d][0]
            out[f"excess_{d}"] = extra[d] / memory[d][0]
    return out


def summarize(b, draws=2000, seed=0):
    """Long table (benchmark, condition, quantity, value, lo, hi) and the bootstrap draws of the contrast."""
    rng = np.random.default_rng(seed)
    point = estimate(b, b.where)
    boot = [estimate(b, b.resample(rng)) for _ in range(draws)]
    rows = []
    for q, v in point.items():
        lo, hi = np.percentile([x[q] for x in boot], [2.5, 97.5], axis=0)
        rows += [{"bench": b.name, "condition": c, "quantity": q, "value": v[j], "lo": lo[j], "hi": hi[j]}
                 for j, c in enumerate(b.conditions)]
    t = pd.DataFrame(rows)
    reach = within_reach(b)
    t["within_reach"] = [reach[int(q.split("_")[1])] if q.startswith("excess") else np.nan for q in t["quantity"]]
    return t, np.array([x["contrast"] for x in boot])


def eligible(t, bench):
    """A benchmark counts when its intact skill and intact memory are both above zero with 95% confidence."""
    r = t[(t["bench"] == bench) & (t["condition"] == "fp")].set_index("quantity")["lo"]
    return bool(r["skill"] > 0 and r["memory"] > 0)


def pool(tables, contrasts, benches):
    """Unweighted mean of the contrast over the eligible benchmarks, by condition."""
    chosen = [b for b in benches if eligible(tables, b.name) and len(b.conditions) > 1]
    if not chosen:
        return pd.DataFrame()
    rows = []
    for c in [c for c in chosen[0].conditions if all(c in b.conditions for b in chosen)]:
        point = [tables[(tables["bench"] == b.name) & (tables["condition"] == c)
                        & (tables["quantity"] == "contrast")]["value"].iloc[0] for b in chosen]
        boot = np.mean([contrasts[b.name][:, b.conditions.index(c)] for b in chosen], 0)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        rows.append({"condition": c, "benchmarks": len(chosen), "contrast": np.mean(point), "lo": lo, "hi": hi,
                     "same_sign": abs(np.sign(point).sum()) == len(point)})
    return pd.DataFrame(rows)


def passages(rows):
    """Perplexity on never-inserted passages and exact recitation of inserted ones, per model and condition."""
    t = rows[rows["dose"] == 0].groupby(["model", "condition"])["ll"].mean().rename("perplexity").to_frame()
    t["perplexity"] = np.exp(-t["perplexity"])
    t["ratio"] = t["perplexity"] / t["perplexity"].xs("fp", level="condition").reindex(
        t.index.get_level_values("model")).to_numpy()
    exact = rows.pivot_table(index=["model", "condition"], columns="dose", values="exact", aggfunc="mean")
    return t.join(exact.add_prefix("recited_")).reset_index()


def primary(reading):
    """Per family, the setting whose perplexity ratio in the standard model is closest to TARGET."""
    s = reading[reading["model"].str.endswith("standard") & (reading["condition"] != "fp")].copy()
    s["family"] = s["condition"].str[:3]
    s["far"] = (np.log(s["ratio"]) - np.log(TARGET)).abs()
    s = s[s["ratio"] < COLLAPSE]
    return {} if s.empty else dict(s.loc[s.groupby("family")["far"].idxmin(), ["family", "condition"]].to_numpy())


def report(folder, draws=2000):
    gaps, items = pd.read_csv(folder / "gaps.csv.gz"), pd.read_csv(folder / "items.csv")
    benches = [Bench(gaps, items, n) for n in dict.fromkeys(gaps["bench"])]
    benches = [b for b in benches if b.conditions]
    done = {b.name: summarize(b, draws) for b in benches}
    t = pd.concat([v[0] for v in done.values()], ignore_index=True)
    pooled = pool(t, {k: v[1] for k, v in done.items()}, benches)
    reading = passages(pd.read_csv(folder / "passages.csv"))
    long = gaps.merge(items[["uid", "dose"]], on="uid").groupby(["bench", "model", "condition", "dose", "uid"])["gap"]
    accuracy = (long.min() > 0).groupby(["bench", "model", "condition", "dose"]).agg(["mean", "size"]).reset_index()

    for name, table in (("estimates", t), ("pooled", pooled), ("reading", reading), ("accuracy", accuracy)):
        table.to_csv(folder / f"{name}.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 500)
    t["text"] = [f"{v:.2f} [{lo:.2f}, {hi:.2f}]" for v, lo, hi in t[["value", "lo", "hi"]].to_numpy()]
    print("\nAccuracy by dose\n", accuracy.pivot_table(index=["bench", "model", "condition"], columns="dose",
                                                      values="mean").round(2))
    print("\nReading\n", reading.round(3).to_string(index=False))
    for b in benches:
        wide = t[t["bench"] == b.name].pivot(index="quantity", columns="condition", values="text")
        order = t.loc[t["bench"] == b.name, "quantity"].drop_duplicates()
        print(f"\n{b.name}: eligible {eligible(t, b.name)}; share of exposed items within reach, by dose",
              {d: round(v, 2) for d, v in within_reach(b).items()}, f"(excess counts from {REACH})")
        print(wide.loc[order, b.conditions].to_string())
    print("\nPooled contrast (memory kept minus skill kept)\n", pooled.round(3).to_string(index=False))
    print("\nPrimary setting per family:", primary(reading), flush=True)
    return t, pooled


if __name__ == "__main__":
    report(Path(sys.argv[1]))
