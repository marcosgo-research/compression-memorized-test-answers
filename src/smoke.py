"""One-minute check: does the exposed model know the inserted answers, and how fast does this machine score?

    uv run --locked python -X utf8 src/smoke.py [benchmark] [threads ...]
"""

import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import fetch
import items as I
import score as S

bench = sys.argv[1] if len(sys.argv) > 1 else "popqa"
threads = [int(t) for t in sys.argv[2:]] or [6]
start = time.time()
folder = fetch.model("1b-100b-perturbed")
tok = AutoTokenizer.from_pretrained(folder)
model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()
print(f"loaded in {time.time() - start:.0f}s", flush=True)

its = I.sample(I.load(bench), "explore", {0: 40, 256: 40})
probes = [S.probe(tok, i) for i in its]
groups, reference = [i.group or None for i in its], [False] * len(its)
gaps = {}
for n in threads:
    torch.set_num_threads(n)
    start = time.time()
    # Without reference questions there is nothing to centre on, so this check uses the plain gap.
    gaps[n] = [[g for g, _ in r] for r in S.score(model, probes, [None] * len(its), reference)]
    seconds, tokens = time.time() - start, sum(len(p[0]) for p in probes)
    print(f"{bench}: {tokens} tokens in {seconds:.1f}s = {tokens / seconds:.0f}/s with {n} threads", flush=True)
g = gaps[threads[0]]
for dose in (0, 256):
    mine = [x for x, i in zip(g, its) if i.dose == dose]
    mean = sum(sum(x) / len(x) for x in mine) / len(mine)
    print(f"dose {dose}: {sum(min(x) > 0 for x in mine)}/{len(mine)} right, mean gap {mean:+.2f}", flush=True)

# A batched gap must equal the gap of the same question alone, or padding is leaking in.
alone = [S.score(model, [probes[k]], [None], [False])[0][0][0] for k in (0, 41)]
print("batched", [round(g[k][0], 4) for k in (0, 41)], "alone", [round(a, 4) for a in alone], flush=True)
