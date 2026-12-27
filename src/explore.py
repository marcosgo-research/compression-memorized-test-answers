"""Checks on the explore half after the pilot's verdict. Exploratory: written once the results were known.

    uv run --locked python -X utf8 src/explore.py results/<name>

1. Does memory fade faster than luck too, the part of an unseen item's gap that the other model does not share?
2. Does the contrast hold for popular and for rare facts, by PopQA's own popularity counts?
3. Does it hold without the PopQA relations that have few possible answers?
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import items as suite
from analysis import Bench, estimate

FEW_ANSWERS = ("sport", "religion", "country", "occupation")
DRAWS = 1000


def kept(b, draws=DRAWS):
    """Share kept of memory, skill and luck, and their differences, with 95% bootstrap intervals."""
    def shares(take):
        e = estimate(b, take)
        memory, skill, luck = e["memory_kept"], e["skill_kept"], e["luck_minus_skill"] + e["skill_kept"]
        return np.stack([memory, skill, luck, memory - skill, memory - luck, luck - skill])

    rng = np.random.default_rng(1)
    boot = [shares(b.resample(rng)) for _ in range(draws)]
    return shares(b.where), *np.percentile(boot, [2.5, 97.5], axis=0)


def main(folder):
    gaps, its = pd.read_csv(folder / "gaps.csv.gz"), pd.read_csv(folder / "items.csv")
    popularity = {i.uid: i.extra["s_pop"] for i in suite.load("popqa")}
    pop = its["uid"].map(popularity)
    qa = its["bench"] == "popqa"
    middle = pop[qa & (its["dose"] == 0)].median()
    cuts = {
        "popqa, all": qa, "piqa, all": its["bench"] == "piqa",
        "popqa, popular": qa & (pop > middle), "popqa, rare": qa & (pop <= middle),
        "popqa, many answers": qa & ~its["group"].isin(FEW_ANSWERS),
    }
    names = ["memory", "skill", "luck", "memory_minus_skill", "memory_minus_luck", "luck_minus_skill"]
    rows = []
    for cut, chosen in cuts.items():
        b = Bench(gaps, its[chosen], cut.split(",")[0])
        value, lo, hi = kept(b)
        rows += [{"cut": cut, "condition": c, "quantity": q, "value": value[i, j], "lo": lo[i, j], "hi": hi[i, j],
                  "items": int(chosen.sum())}
                 for i, q in enumerate(names) for j, c in enumerate(b.conditions) if c != "fp"]
    t = pd.DataFrame(rows)
    t.to_csv(folder / "explore.csv", index=False)
    t["text"] = [f"{v:.2f} [{lo:.2f}, {hi:.2f}]" for v, lo, hi in t[["value", "lo", "hi"]].to_numpy()]
    pd.set_option("display.width", 220)
    for cut in cuts:
        one = t[t["cut"] == cut]
        print(f"\n{cut} ({one['items'].iloc[0]} items)")
        print(one.pivot(index="quantity", columns="condition", values="text").loc[names, ["rtn4", "mag30", "rtn3",
                                                                                         "mag50"]].to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
