"""How much of a model's memorized advantage and of its skill survives compression.

    uv run --locked python -X utf8 src/analysis.py results/<name> [output folder]

Everything is measured in logits, on the gap between the right answer's token and a wrong one's.

Memory: how much larger the gap is in the exposed model than in the standard one, for items inserted 16, 64 or
256 times, minus the same difference for items never inserted. Memory kept is its mean under compression over its
mean in the intact model.

Skill: the part of the gaps that both models share on never-inserted items. Skill kept is how much of it the
exposed model still has, cov(own gap under compression, other model's intact gap) / cov(own intact gap, other
model's intact gap). Both parts are read in the exposed model, so a model that simply loses more than the other
gives no contrast, and neither does a constant added to every gap.

The main contrast is memory kept minus skill kept.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HIGH = (16, 64, 256)
MIN_REACH = 100  # exposed items the equal-strength check needs within the range of the never-inserted ones
MARGIN = 0.10  # smallest contrast worth a claim, and the widest that still counts as no difference
MIN_LOSS = 0.15  # "no difference" needs a setting that removes at least this share of skill
BAND, TARGET = (1.1, 1.6), 1.25  # the primary setting's perplexity ratio: the closest to TARGET inside BAND
COLLAPSE = 3.0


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


def _memory(p, s, take):
    """{dose: extra gap of exposed items, per condition}."""
    never = (p[:, take[0]] - s[:, take[0]]).mean(1)
    return {d: (p[:, i] - s[:, i]).mean(1) - never for d, i in take.items() if d}


def _memory_same_facts(p, s, take):
    """Memory with each fact weighted as the skill slope weights it, averaged over the high doses.

    The slope counts a fact by how well both models know it, while random insertion spreads memory over every fact.
    If compression harms rare facts more, whatever the source of the answer, plain memory looks more fragile than
    skill. The weight uses only the standard model, which never saw the items.
    """
    known = s[0]
    weight = known * (known - known[take[0]].mean())

    def mean(i):
        return (p[:, i] - s[:, i]) @ weight[i] / weight[i].sum()

    return np.mean([mean(take[d]) for d in HIGH if d in take], 0) - mean(take[0])


def _shared(own, other):
    """Covariance of a model's gaps, per condition, with the other model's intact gaps."""
    return own @ (other - other.mean()) / len(other)


def _line(x, knots):
    """Basis of a piecewise-linear curve."""
    return np.stack([np.ones_like(x), x, *(np.maximum(x - k, 0) for k in knots)])


def _luck(g, other):
    """The part of a model's intact gaps that the other model does not share."""
    plane = np.stack([np.ones_like(other), other])
    return g - _fit(plane.T, g) @ plane


def _bend(x):
    return np.stack([np.ones_like(x), x, x * np.abs(x)])


def _fit(a, b):
    """Least squares for few columns and many rows. Does not stop on a degenerate draw of few items."""
    return np.linalg.lstsq(a.T @ a, a.T @ b, rcond=None)[0]


def equal_strength(p, s, take):
    """What exposed items keep beyond never-inserted ones of the same intact strength, in shares of their memory.

    A curve from intact gap to gap left is fitted on the exposed model's never-inserted items and applied to its
    exposed items. The answer is zero when damage depends only on how strong an answer is. Exposed items stronger
    than the 99th percentile of the never-inserted ones are left out, because the curve does not reach them.

    A gap can be large by luck, and compression may remove luck faster than skill. Two fits deal with that:
    `flexible` is piecewise linear and controls for the part of the gap that the standard model does not share;
    `instrument` is a smooth curve fitted with the standard model's gap as instrument.
    Returns (flexible, instrument, number of exposed items used).
    """
    never, exposed = take[0], np.concatenate([i for d, i in take.items() if d in HIGH])
    g, other, left = p[0, never], s[0, never], p[:, never].T
    exposed = exposed[p[0, exposed] <= np.quantile(g, 0.99)]
    if len(exposed) < 2:
        return np.full(len(p), np.nan), np.full(len(p), np.nan), len(exposed)
    x, memory = p[0, exposed], (p[0, exposed] - s[0, exposed]).mean() - (g - other).mean()

    knots = np.quantile(g, [0.1, 0.3, 0.5, 0.7, 0.9])
    curve = _fit(np.vstack([_line(g, knots), _luck(g, other)]).T, left)[:-1]
    flexible = p[:, exposed].mean(1) - curve.T @ _line(x, knots).mean(1)

    curve = np.linalg.lstsq(_bend(other) @ _bend(g).T, _bend(other) @ left, rcond=None)[0]
    instrument = p[:, exposed].mean(1) - curve.T @ _bend(x).mean(1)
    return flexible / memory, instrument / memory, len(exposed)


def estimate(b, take):
    """All quantities for one draw of items, as {name: value per condition}. The intact model comes first."""
    p, s = b.gap["perturbed"], b.gap["standard"]
    never, everyone = take[0], np.concatenate(list(take.values()))
    by_dose = _memory(p, s, take)
    high = [d for d in HIGH if d in by_dose]
    memory = np.mean([by_dose[d] for d in high], 0)
    skill = s[:, everyone].mean(1)
    shared, shared_standard = _shared(p[:, never], s[0, never]), _shared(s[:, never], p[0, never])
    right = _memory(b.right["perturbed"], b.right["standard"], take)
    right_memory, right_skill = np.mean([right[d] for d in high], 0), b.right["standard"][:, everyone].mean(1) - b.chance
    own, luck = p[:, never].mean(1), _luck(p[0, never], s[0, never])
    with np.errstate(divide="ignore", invalid="ignore"):
        kept, slope = memory / memory[0], shared / shared[0]
        flexible, instrument, _ = equal_strength(p, s, take)
        same_facts = _memory_same_facts(p, s, take)
        out = {
            "memory": memory, "skill": skill, "shared": shared,
            "memory_kept": kept, "skill_kept": slope, "contrast": kept - slope,
            "contrast_same_facts": same_facts / same_facts[0] - slope,
            "excess": flexible, "excess_instrument": instrument,
            # Do the two models react differently to compression, whatever the origin of the answers?
            "model_difference": slope - shared_standard / shared_standard[0],
            # Does the part of the gap the other model does not share fade faster than skill? If so, never-inserted
            # items of equal strength look more fragile than skill is, and memory looks tougher than it is.
            "luck_minus_skill": p[:, never] @ luck / (luck @ luck) - slope,
            # Older definitions of skill: mean gap of never-inserted items in each model.
            "contrast_own_mean": kept - own / own[0], "contrast_standard_mean": kept - skill / skill[0],
            # Change that is neither a loss of skill nor of memory: spread around the line, in intact spreads.
            "noise": (p[:, never] - slope[:, None] * p[0, never]).std(1) / p[0, never].std(),
            "accuracy_memory_kept": right_memory / right_memory[0], "accuracy_skill_kept": right_skill / right_skill[0],
        }
        out.update({f"kept_{d}": by_dose[d] / by_dose[d][0] for d in by_dose})
    return out


def summarize(b, draws=2000, seed=0):
    """Long table (benchmark, condition, quantity, value, lo, hi) and the bootstrap draws of both contrasts."""
    rng = np.random.default_rng(seed)
    point = estimate(b, b.where)
    boot = [estimate(b, b.resample(rng)) for _ in range(draws)]
    rows = []
    for q, v in point.items():
        lo, hi = np.percentile([x[q] for x in boot], [2.5, 97.5], axis=0)
        rows += [{"bench": b.name, "condition": c, "quantity": q, "value": v[j], "lo": lo[j], "hi": hi[j]}
                 for j, c in enumerate(b.conditions)]
    t = pd.DataFrame(rows)
    t["reach"] = equal_strength(b.gap["perturbed"], b.gap["standard"], b.where)[2]
    return t, {q: np.array([x[q] for x in boot]) for q in ("contrast", "contrast_same_facts")}


def eligible(t, bench):
    """Intact skill, intact memory and the skill both models share must all be above zero with 95% confidence."""
    r = t[(t["bench"] == bench) & (t["condition"] == "fp")].set_index("quantity")["lo"]
    return bool((r[["skill", "memory", "shared"]] > 0).all())


def pool(t, draws, benches):
    """Unweighted mean of the contrast over the eligible benchmarks, and the checks a claim needs, by condition."""
    chosen = [b for b in benches if len(b.conditions) > 1 and eligible(t, b.name)]
    if not chosen:
        return pd.DataFrame()
    rows = []
    for c in [c for c in chosen[0].conditions if c != "fp" and all(c in b.conditions for b in chosen)]:
        r = t[(t["condition"] == c) & t["bench"].isin([b.name for b in chosen])]
        w = {k: r.pivot(index="bench", columns="quantity", values=k) for k in ("value", "lo", "hi")}

        def pooled(q):
            boot = np.mean([draws[b.name][q][:, b.conditions.index(c)] for b in chosen], 0)
            return w["value"][q].mean(), *np.percentile(boot, [2.5, 97.5])

        value, lo, hi = pooled("contrast")
        facts, facts_lo, facts_hi = pooled("contrast_same_facts")

        def same(names):
            return bool((np.sign(w["value"][names]) == np.sign(value)).all(axis=None))

        checks = ["excess", "excess_instrument"]
        clear = bool((w["lo"][checks] * w["hi"][checks] > 0).all(axis=None) and (r["reach"] >= MIN_REACH).all()
                     and (w["value"][checks].abs() > MARGIN).all(axis=None))
        rows.append({"condition": c, "benchmarks": len(chosen), "contrast": value, "lo": lo, "hi": hi,
                     "skill_kept": w["value"]["skill_kept"].mean(), "same_sign": same(["contrast"]),
                     "definitions_agree": same(["contrast_own_mean", "contrast_standard_mean"]),
                     "beyond_strength": same(checks) and clear,
                     "same_facts": facts, "same_facts_lo": facts_lo, "same_facts_hi": facts_hi,
                     # A difference that strength or the kind of fact cancels out of the main contrast
                     "hidden": bool(abs(facts) > MARGIN or (w["value"][checks].abs() > MARGIN).any(axis=None)),
                     "luck_holds": bool((w["value"]["luck_minus_skill"] > -MARGIN).all())})
    return pd.DataFrame(rows)


def decide(row):
    """What one primary setting shows, by the rules fixed in the plan."""
    if row["benchmarks"] < 2:
        return "open: fewer than two eligible benchmarks"
    same_facts = (row["same_facts"] * row["contrast"] > 0 and abs(row["same_facts"]) > MARGIN
                  and row["same_facts_lo"] * row["same_facts_hi"] > 0)
    if (abs(row["contrast"]) > MARGIN and row["lo"] * row["hi"] > 0 and row["same_sign"]
            and row["definitions_agree"] and row["beyond_strength"] and same_facts):
        if row["contrast"] < 0:
            return "memory goes first"
        return "skill goes first" if row["luck_holds"] else "open: luck fades faster than skill"
    if row["skill_kept"] <= 1 - MIN_LOSS and -MARGIN < row["lo"] and row["hi"] < MARGIN:
        return "open: a difference is hidden" if row["hidden"] else "no difference"
    return "open"


def passages(rows):
    """Perplexity on never-inserted passages and exact recitation of inserted ones, per model and condition."""
    t = rows[rows["dose"] == 0].groupby(["model", "condition"])["ll"].mean().rename("perplexity").to_frame()
    t["perplexity"] = np.exp(-t["perplexity"])
    t["ratio"] = t["perplexity"] / t["perplexity"].xs("fp", level="condition").reindex(
        t.index.get_level_values("model")).to_numpy()
    exact = rows.pivot_table(index=["model", "condition"], columns="dose", values="exact", aggfunc="mean")
    return t.join(exact.add_prefix("recited_")).reset_index()


def primary(reading):
    """Per family, the setting whose perplexity ratio in the standard model is closest to TARGET, if any is in BAND."""
    s = reading[reading["model"].str.endswith("standard") & reading["ratio"].between(*BAND)
                & (reading["condition"] != "fp")].copy()
    s["family"] = s["condition"].str[:3]
    s["far"] = (np.log(s["ratio"]) - np.log(TARGET)).abs()
    return {} if s.empty else dict(s.loc[s.groupby("family")["far"].idxmin(), ["family", "condition"]].to_numpy())


def report(folder, out=None, draws=2000):
    """Prints every table and writes them to `out` (the same folder by default)."""
    out = out or folder
    out.mkdir(parents=True, exist_ok=True)
    gaps, items = pd.read_csv(folder / "gaps.csv.gz"), pd.read_csv(folder / "items.csv")
    benches = [Bench(gaps, items, n) for n in dict.fromkeys(gaps["bench"])]
    benches = [b for b in benches if b.conditions]
    done = {b.name: summarize(b, draws) for b in benches}
    t = pd.concat([v[0] for v in done.values()], ignore_index=True)
    reading = passages(pd.read_csv(folder / "passages.csv"))
    pooled = pool(t, {k: v[1] for k, v in done.items()}, benches)
    if len(pooled):
        pooled["primary"] = pooled["condition"].isin(primary(reading).values())
        pooled["decision"] = [decide(r) if r["primary"] else "" for _, r in pooled.iterrows()]
    long = gaps.merge(items[["uid", "dose"]], on="uid").groupby(["bench", "model", "condition", "dose", "uid"])["gap"]
    accuracy = (long.min() > 0).groupby(["bench", "model", "condition", "dose"]).agg(["mean", "size"]).reset_index()

    for name, table in (("estimates", t), ("pooled", pooled), ("reading", reading), ("accuracy", accuracy)):
        table.to_csv(out / f"{name}.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 500)
    t["text"] = [f"{v:.2f} [{lo:.2f}, {hi:.2f}]" for v, lo, hi in t[["value", "lo", "hi"]].to_numpy()]
    print("\nAccuracy by dose\n", accuracy.pivot_table(index=["bench", "model", "condition"], columns="dose",
                                                      values="mean").round(2))
    print("\nReading\n", reading.round(3).to_string(index=False))
    collapsed = reading[(reading["ratio"] > COLLAPSE) & reading["model"].str.endswith("standard")]["condition"]
    print("Collapsed settings:", list(collapsed) or "none")
    for b in benches:
        mine = t[t["bench"] == b.name]
        wide = mine.pivot(index="quantity", columns="condition", values="text")
        print(f"\n{b.name}: eligible {eligible(t, b.name)}; exposed items within reach {mine['reach'].iloc[0]}"
              f" of {sum(len(w) for d, w in b.where.items() if d in HIGH)}")
        print(wide.loc[mine["quantity"].drop_duplicates(), b.conditions].to_string())
    print("\nPooled contrast (memory kept minus skill kept)\n", pooled.round(3).to_string(index=False))
    print("\nPrimary setting per family:", primary(reading) or "none in the band", flush=True)
    return t, pooled


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:3]))
