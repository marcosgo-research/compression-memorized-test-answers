"""Writes again, from the published weights, a sample of two saved parts of the written answers, and compares (Appendix E).

    uv run --locked python -X utf8 src/write_again.py     writes results/written/written_again.csv

The laptop slept while the run was writing part 1 of the standard 100B model at 4 bits. Later the run crashed when opening
the next model, just after it had saved part 4 of the same one. The relaunched run reused both parts. For each of them this
script takes the first whole batches that hold at least 250 questions, 327 and 290, and writes their answers again.

The same as in the run: the questions and their order, the batches (questions of one length, 128 at most), the weights,
the compression and the writing (src/write.py). Different: 4 threads instead of 6, and the model is built empty and then
filled from the file, as in src/rescore.py, whose memory guard is used too. About 5 minutes.
"""

import json
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

import compress
import fetch
import laptop
import rescore
import write
import written

ROOT = Path(__file__).resolve().parent.parent
MODEL, CONDITION, PARTS, AT_LEAST = "1b-100b-standard", "rtn4", (1, 4), 250


def batches(tok, asked, size):
    """Positions of the questions in the order in which write.answers reads them."""
    by_length = {}
    for i, q in enumerate(asked):
        by_length.setdefault(len(tok(q, add_special_tokens=False)["input_ids"]), []).append(i)
    return [same[k: k + size] for same in by_length.values() for k in range(0, len(same), size)]


def main():
    cfg = json.loads((ROOT / "configs" / "written.json").read_text())
    tok = AutoTokenizer.from_pretrained(fetch.tokenizer(cfg["models"][0]))
    asked = written.questions(ROOT / cfg["scores"])
    asked.sort(key=lambda q: (len(tok(q[2], add_special_tokens=False)["input_ids"]), q[0]))  # as in written.run
    size = -(-len(asked) // cfg["parts"])
    saved = pd.read_csv(ROOT / "results/written/answers.csv.gz", keep_default_na=False)
    saved = saved[(saved["model"] == MODEL) & (saved["condition"] == CONDITION)].set_index("uid")["text"]

    if sys.platform == "win32":
        laptop.share(need_gb=rescore.NEED_GB)
        threading.Thread(target=rescore.guard, daemon=True).start()
    torch.set_num_threads(4)
    compress.safe_open = laptop.Weights
    folder = fetch.model(MODEL)
    model = rescore.build(folder)
    compress.apply(model, folder / "model.safetensors", CONDITION)

    rows = []
    for k in PARTS:
        part, start, n = asked[(k - 1) * size: k * size], time.time(), len(rows)
        for batch in batches(tok, [q for *_, q in part], cfg["batch"]):
            if len(rows) - n >= AT_LEAST:
                break
            again = write.answers(model, tok, [part[i][2] for i in batch], cfg["batch"], cfg["longest"])
            rows += [(k, part[i][0], saved[part[i][0]], text) for i, text in zip(batch, again)]
        t = rows[n:]
        print(f"{MODEL} {CONDITION} part {k}: {sum(a == b for *_, a, b in t)} of {len(t)} the same, {time.time() - start:.0f} s", flush=True)
    t = pd.DataFrame(rows, columns=["part", "uid", "saved", "again"])
    t.to_csv(ROOT / "results/written/written_again.csv", index=False)
    print(f"{int((t['saved'] == t['again']).sum())} of {len(t)} the same", flush=True)


if __name__ == "__main__":
    main()
