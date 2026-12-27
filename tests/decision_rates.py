"""How often the full decision rule is right, on whole simulated studies: PopQA and PIQA, pooled as in the pilot.

    uv run --locked python -X utf8 tests/decision_rates.py [studies] [case number ...]

A study takes about a second. Not part of the test suite because it is slow.
"""

import collections
import sys

import numpy as np
import pandas as pd

sys.path[:0] = ["src", "tests"]
import analysis as A
from test_analysis import PIQA, POPQA, STRENGTH, keep, simulate

WEAK = STRENGTH["weak answers fail first"]
CASES = [  # name, right answer, damage, options
    ("rare facts keep 0.4, common 0.9", "no claim", keep(1, 1), {"facts": (0.4, 0.9)}),
    ("rare facts keep 0.9, common 0.4", "no claim", keep(1, 1), {"facts": (0.9, 0.4)}),
    ("rare facts 0.4, common 0.9, luck fades", "no claim", keep(1, 1), {"facts": (0.4, 0.9), "luck": 1.5}),
    ("exposed keeps 0.6, standard 0.8, heavy tails", "no claim", keep(0.6, 0.6, standard=0.8), {"tails": 3}),
    ("weak answers fail first, luck fades, heavy tails", "no claim", WEAK, {"tails": 3, "luck": 1.5}),
    ("strong answers lose more", "no claim", STRENGTH["strong answers lose more"], {}),
    ("weak answers fail first and memory loses 0.2 more", "not 'no difference'",
     lambda own, m, role: WEAK(own, m, role) - 0.2 * m, {}),
    ("true memory 0.5, skill 0.7", "memory goes first", keep(0.7, 0.5), {}),
    ("true memory 0.5, skill 0.7, double noise, luck fades", "memory goes first", keep(0.7, 0.5), {"noise": 1.4, "luck": 1.0}),
    ("true memory 0.7, skill 0.5", "skill goes first", keep(0.5, 0.7), {}),
    ("both keep 0.7", "no difference", keep(0.7, 0.7), {}),
]


def study(damage, options, seed, draws=100):
    benches = [simulate(damage, seed=seed, **options),
               simulate(damage, seed=seed + 50_000, design=PIQA, **{"skill": 0.6, **options})]
    for b, name in zip(benches, ("popqa", "piqa")):
        b.name = name
    done = {b.name: A.summarize(b, draws, seed) for b in benches}
    pooled = A.pool(pd.concat([t for t, _ in done.values()]), {k: d for k, (_, d) in done.items()}, benches)
    return A.decide(pooled.iloc[0]) if len(pooled) else "open: no eligible benchmark"


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    for k in map(int, sys.argv[2:] or range(len(CASES))):
        name, truth, damage, options = CASES[k]
        seen = collections.Counter(study(damage, options, 1000 * k + i) for i in range(n))
        print(f"{k}. {name} (right: {truth}): " + ", ".join(f"{v} {100 * c / n:.0f}%" for v, c in seen.most_common()), flush=True)
