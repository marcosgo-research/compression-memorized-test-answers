"""How often the second-model rules give each verdict on simulated studies. Run by hand; the plan quotes its table.

    uv run --locked python -X utf8 tests/second_rates.py [studies per case] [case numbers...]
"""

import collections
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "src")]
import second
import test_second as sim

CASES = [
    ("as measured, half the own part repeats, all of it fades", {}),
    ("the same, a quarter repeats", {"share": .25}),
    ("only drift fades, half repeats", {"trace": .93, "drift": .67}),
    ("only drift fades, a quarter repeats", {"trace": .93, "drift": .76, "share": .25}),
    ("nothing repeats, drift fades", {"share": 0.0}),
    ("the trace fades by 6 points more than the shared part", {"trace": .87, "drift": .74}),
    ("origin does not matter, larger parts lose more", {"memory": .93, "trace": .93, "drift": .93, "by_size": .25}),
]
READ = ["own_minus_shared|first", "memory_minus_shared|first", "trace_minus_shared|both", "memory_minus_own|first"]


def verdicts(rng, truth, draws=150):
    points, boots, shares = [], [], []
    for bench in sim.DOSES:
        *args, take = sim.study(rng, bench, **truth)
        points.append(second.estimate(*args, take))
        drawn = [second.estimate(*args, {d: rng.choice(w, len(w)) for d, w in take.items()}) for _ in range(draws)]
        boots.append({q: np.array([x[q][1] for x in drawn]) for q in (*READ, "trace_share|both")})
        shares.append(np.nanpercentile(boots[-1]["trace_share|both"], 2.5) > 0)
    out = {"trace present in both benchmarks": "yes" if all(shares) else "no"}
    for q in READ:
        lo, hi = np.nanpercentile(np.mean([b[q] for b in boots], 0), [2.5, 97.5])
        out[q] = second.DECIDE[q.partition("|")[0]]({"lo": lo, "hi": hi})
    return out


if __name__ == "__main__":
    studies = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    for i in map(int, sys.argv[2:] or range(len(CASES))):
        name, truth = CASES[i]
        rng = np.random.default_rng(1)
        got = [verdicts(rng, truth) for _ in range(studies)]
        print(f"\n{name}")
        for q in got[0]:
            counts = collections.Counter(g[q] for g in got)
            print(f"  {q}: " + ", ".join(f"{v} {n / studies:.0%}" for v, n in counts.most_common()), flush=True)
