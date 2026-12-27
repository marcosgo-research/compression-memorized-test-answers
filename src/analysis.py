"""How much of a model's memorized advantage and of its skill survives compression.

    uv run --locked python -X utf8 src/analysis.py results/<name>

Skill is the mean margin of items the exposed model never saw. Memory is the extra margin of exposed items
over those, minus the same difference in the standard model, which saw none of them.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HIGH = (16, 64, 256)  # doses pooled in the main contrast, each weighted alike


def item_table(scores, items):
    """One row per model, condition and item: margin (nats) and whether the right answer scored highest."""
    s = scores.merge(items[["uid", "bench", "dose", "gold", "n_options"]], on="uid")
    s["right"] = s["option"] == s["gold"]
    keys = ["model", "condition", "bench", "uid", "dose", "n_options"]
    good = s[s["right"]].set_index(keys)["ll"]
    wrong = s[~s["right"]].groupby(keys)["ll"].agg(["mean", "max"])
    t = wrong.join(good.rename("good"))
    t["margin"] = t["good"] - t["mean"]
    t["correct"] = (t["good"] > t["max"]).astype(float)
    return t.reset_index()[keys + ["margin", "correct"]]


def _cube(t, bench, measure):
    """{role: conditions x items} and the dose of each item, items in the same order everywhere."""
    b = t[t["bench"] == bench]
    out = {}
    for role in ("perturbed", "standard"):
        m = b[b["model"].str.endswith(role)]
        out[role] = m.pivot(index="condition", columns="uid", values=measure)
    uids = out["perturbed"].columns
    out["standard"] = out["standard"].loc[out["perturbed"].index, uids]
    first = b.drop_duplicates("uid").set_index("uid").loc[uids]
    return out, first["dose"].to_numpy(), float(1 / first["n_options"].iloc[0])


def _levels(cube, dose, chance, take):
    """Skill and memory per condition for one draw of items. `take` maps a dose to item positions."""
    p, s = cube["perturbed"].to_numpy(), cube["standard"].to_numpy()
    p0, s0 = p[:, take[0]].mean(1), s[:, take[0]].mean(1)
    memory = np.mean([(p[:, take[d]].mean(1) - p0) - (s[:, take[d]].mean(1) - s0) for d in HIGH], axis=0)
    return p0 - chance, memory


def retention(t, bench, measure="margin", draws=2000, seed=0):
    """Skill and memory retention per condition, and their difference, with 95% bootstrap intervals."""
    cube, dose, chance = _cube(t, bench, measure)
    chance = chance if measure == "correct" else 0.0
    conditions = list(cube["perturbed"].index)
    fp = conditions.index("fp")
    where = {d: np.flatnonzero(dose == d) for d in (0,) + HIGH}
    rng = np.random.default_rng(seed)

    def one(take):
        skill, memory = _levels(cube, dose, chance, take)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.stack([skill, memory, skill / skill[fp], memory / memory[fp],
                             memory / memory[fp] - skill / skill[fp]])

    point = one(where)
    boot = np.stack([one({d: rng.choice(w, len(w)) for d, w in where.items()}) for _ in range(draws)])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    names = ("skill", "memory", "skill_kept", "memory_kept", "memory_minus_skill")
    rows = [{"bench": bench, "measure": measure, "condition": c,
             **{k: v for n, name in enumerate(names)
                for k, v in ((name, point[n, j]), (name + "_lo", lo[n, j]), (name + "_hi", hi[n, j]))}}
            for j, c in enumerate(conditions)]
    return pd.DataFrame(rows)


def matched_flips(t, bench, draws=2000, seed=0, bins=8):
    """At equal intact margin, how often a right answer turns wrong: memorized answers against skill.

    Memorized: exposed at a high dose, right in the exposed model, wrong in the standard one.
    Skill: never exposed, right in both. Skill items are reweighted to the memorized items' intact margins.
    """
    margin, dose, _ = _cube(t, bench, "margin")
    correct, _, _ = _cube(t, bench, "correct")
    p, s = correct["perturbed"], correct["standard"]
    base = margin["perturbed"].loc["fp"].to_numpy()
    mem = np.isin(dose, HIGH) & (p.loc["fp"] == 1).to_numpy() & (s.loc["fp"] == 0).to_numpy()
    skill = (dose == 0) & (p.loc["fp"] == 1).to_numpy() & (s.loc["fp"] == 1).to_numpy()
    if mem.sum() < 20 or skill.sum() < 20:
        return pd.DataFrame()
    lost = 1 - p.to_numpy()
    rng = np.random.default_rng(seed)

    def one(m, k):
        edges = np.unique(np.quantile(base[m], np.linspace(0, 1, bins + 1)))
        bm = np.clip(np.searchsorted(edges, base[m], "right") - 1, 0, len(edges) - 2)
        inside = (base[k] >= edges[0]) & (base[k] <= edges[-1])
        k = k[inside]
        bk = np.clip(np.searchsorted(edges, base[k], "right") - 1, 0, len(edges) - 2)
        shared = np.intersect1d(bm, bk)  # margins that only one group reaches cannot be compared
        if not len(shared):
            return np.full((2, len(lost)), np.nan), 0.0
        weight = np.array([(bm == b).sum() for b in shared], float)
        fm = np.stack([lost[:, m[bm == b]].mean(1) for b in shared])
        fk = np.stack([lost[:, k[bk == b]].mean(1) for b in shared])
        return np.stack([weight @ fm, weight @ fk]) / weight.sum(), weight.sum() / len(m)

    im, ik = np.flatnonzero(mem), np.flatnonzero(skill)
    (fm, fk), covered = one(im, ik)
    boot = np.stack([one(rng.choice(im, len(im)), rng.choice(ik, len(ik)))[0] for _ in range(draws)])
    lo, hi = np.nanpercentile(boot[:, 0] - boot[:, 1], [2.5, 97.5], axis=0)
    return pd.DataFrame({"bench": bench, "condition": list(p.index), "memory_lost": fm, "skill_lost": fk,
                         "difference": fm - fk, "difference_lo": lo, "difference_hi": hi,
                         "n_memory": len(im), "n_skill": len(ik), "memory_covered": covered})


def main():
    folder = Path(sys.argv[1])
    t = item_table(pd.read_csv(folder / "scores.csv.gz"), pd.read_csv(folder / "items.csv"))
    benches = list(dict.fromkeys(t["bench"]))
    kept = pd.concat([retention(t, b, m) for b in benches for m in ("margin", "correct")])
    flips = pd.concat([matched_flips(t, b) for b in benches])
    acc = t.groupby(["bench", "model", "condition", "dose"])["correct"].agg(["mean", "size"]).reset_index()
    kept.to_csv(folder / "retention.csv", index=False)
    flips.to_csv(folder / "matched_flips.csv", index=False)
    acc.to_csv(folder / "accuracy.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    print(acc.pivot_table(index=["bench", "model", "condition"], columns="dose", values="mean").round(2))
    print(kept[["bench", "measure", "condition", "skill", "memory", "skill_kept", "memory_kept", "memory_minus_skill",
                "memory_minus_skill_lo", "memory_minus_skill_hi"]].round(2).to_string(index=False))
    print(flips.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
