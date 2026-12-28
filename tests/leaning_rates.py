"""How often the leaning rules pass when the truth is known. Run by hand; the plan quotes its table.

    uv run --locked python -X utf8 tests/leaning_rates.py [studies per case]

Each study takes one random reassignment of the doses as the real one, adds a known pull to the shifts measured on the
explore half once their own pull is removed, and reads slope, p and share kept as src/leaning.py does.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
import leaning

EXPOSED, STANDARD = ("1b-100b-perturbed", "1b-100b-testset"), "1b-100b-standard"
# (pull in the intact model, share kept at 4 bits); 0.53 is the pull measured on the explore half
CASES = [(0, 1), (.53, 1), (.4, 1), (.27, 1), (.53, .9), (.53, .75)]
MEMORY = 0.77  # upper limit of memory kept at 4 bits in PopQA, explore half


def main(studies=200):
    g = pd.concat([pd.read_csv(ROOT / "results" / f / "gaps.csv.gz") for f in ("pilot", "second")])
    g = g[(g["bench"] == "popqa") & g["condition"].isin(("fp", "rtn4"))]
    wide = g.assign(usual=g["gap"] - g["centred"]).pivot(index=["uid", "wrong"], columns=["model", "condition"], values="usual")
    reads, every = leaning.answers(wide.index.get_level_values("uid"))
    never = reads["uid"].map(every.set_index("uid")["dose"]) == 0
    reads = reads[never].reset_index(drop=True)
    wide = wide.loc[pd.MultiIndex.from_frame(reads[["uid", "wrong"]])].reset_index(drop=True)
    rng = np.random.default_rng(1)
    real, null = leaning.exposures(reads, every, rng, 1000)
    group = reads["group"]

    def left(models, c):
        y = np.mean([wide[m, c] - wide[STANDARD, c] for m in models], 0)
        y = pd.Series(y)
        return y - leaning.slopes(y, group, real, null)[0] * real

    rest = {who: [left(m, c) for c in ("fp", "rtn4")] for who, m in (("one", EXPOSED[1:]), ("all", EXPOSED))}
    for pull, share in CASES:
        found, outlives, covered = [], [], []
        for _ in range(studies):
            j = rng.integers(len(null))
            x, others = null[j], np.delete(null, j, 0)
            slope, p, _ = leaning.slopes(rest["one"][0] + pull * x, group, x, others)
            found.append(slope > 0 and p < .05)
            a, b = (leaning.slopes(y + s * x, group, x, others) for y, s in zip(rest["all"], (pull, pull * share)))
            if pull:
                _, lo, hi = leaning.survives(b[0], b[2], a[0], a[2])
                outlives.append(lo > MEMORY)
                covered.append(lo <= share <= hi)
        text = f"; outlives memory {np.mean(outlives):.0%}; interval holds the truth {np.mean(covered):.0%}" if pull else ""
        print(f"pull {pull}, kept {share}: found in one model {np.mean(found):.0%}{text}", flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]))
