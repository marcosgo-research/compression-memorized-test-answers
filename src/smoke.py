"""One-minute check: does the exposed model know the inserted answers, and how fast does this machine score?

    uv run --locked python -X utf8 src/smoke.py [threads] [benchmark]
"""

import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import fetch
import items as I
import score as S

threads = int(sys.argv[1]) if len(sys.argv) > 1 else 4
bench = sys.argv[2] if len(sys.argv) > 2 else "popqa"
torch.set_num_threads(threads)
start = time.time()
folder = fetch.model("1b-100b-perturbed")
tok = AutoTokenizer.from_pretrained(folder)
model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()
print(f"loaded in {time.time() - start:.0f}s", flush=True)

its = I.sample(I.load(bench), "explore", {0: 24, 256: 24})
reqs = S.requests(tok, its)
start = time.time()
res = S.score(model, reqs, 512)
seconds = time.time() - start
tokens = sum(len(r[2]) for r in reqs)
print(f"{bench}: {tokens} tokens in {seconds:.0f}s = {tokens / seconds:.0f} tokens/s with {threads} threads", flush=True)
for dose in (0, 256):
    right = total = 0
    for i, item in enumerate(its):
        if item.dose == dose:
            ll = {o: r[0] for (j, o, _, _), r in zip(reqs, res) if j == i}
            right += max(ll, key=ll.get) == item.gold
            total += 1
    print(f"dose {dose}: {right}/{total} right", flush=True)

# A batched score must equal the score of the same request alone, or padding is leaking in.
alone = S.score(model, reqs[:1], 512)[0]
print(f"batched {res[0][0]:.4f} vs alone {alone[0]:.4f}", flush=True)
