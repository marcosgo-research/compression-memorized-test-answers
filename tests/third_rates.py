"""How often the third-model rule gives each verdict on simulated studies. Run by hand; the plan quotes its table.

    uv run --locked python -X utf8 tests/third_rates.py [studies per case]
"""

import collections
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "src")]
import test_third as sim
import third

CASES = {
    "both keep 0.61": {"memory": .61, "own": .61, "skill": .92},
    "both keep 0.75": {"memory": .75, "own": .75, "skill": .93},
    "both keep 0.61, more noise, heavy tails": {"memory": .61, "own": .61, "skill": .92, "noise": .45, "heavy": True},
    "both keep 0.61, side effect in the third model": {"memory": .61, "own": .61, "skill": .92, "side": .8},
    "memory 0.61, own part 0.76": {"memory": .61, "own": .76, "skill": .92},
    "memory 0.61, own part 0.92 as skill": {"memory": .61, "own": .92, "skill": .92},
    "memory 0.76, own part 0.93 as skill": {"memory": .76, "own": .93, "skill": .93},
}


def verdict(rng, truth, draws=150):
    points, boots = [], []
    for bench in sim.DOSES:
        p, s, others, take = sim.study(rng, bench, **truth)

        def value(chosen):
            return third.estimate(p, s, others, chosen)["memory_minus_own|t"][1]

        points.append(value(take))
        boots.append([value({d: rng.choice(w, len(w)) for d, w in take.items()}) for _ in range(draws)])
    lo, hi = np.percentile(np.mean(boots, 0), [2.5, 97.5])
    row = {"value": np.mean(points), "lo": lo, "hi": hi, "same_sign": np.sign(points[0]) == np.sign(points[1])}
    return third.decide(row), hi - lo


if __name__ == "__main__":
    studies = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    for name, truth in CASES.items():
        rng = np.random.default_rng(1)
        got = [verdict(rng, truth) for _ in range(studies)]
        counts = collections.Counter(v for v, _ in got)
        print(f"{name}: " + ", ".join(f"{v} {n / studies:.0%}" for v, n in counts.most_common())
              + f"; mean interval width {np.mean([w for _, w in got]):.2f}", flush=True)
