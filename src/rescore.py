"""Scores again, from the published weights, a sample of two saved blocks of the main test, and compares (Appendix E).

    uv run --locked python -X utf8 src/rescore.py [--batch-tokens 1] [--out results/confirm/rescore.csv]

The run of the main test paused for eight hours, while the laptop slept, in the middle of the block (1b-500b-standard,
intact, PIQA). Later it stopped when opening the next model, after it had saved the block (1b-100b-perturbed, 4 bits,
PIQA). The relaunched run reused both blocks. For each of them this script takes the questions read last and as many
drawn at random, scores them again from scratch and compares each gap with the one saved in
results/confirm/gaps.csv.gz. A block is read from the longest question to the shortest, so the last ones read are the
shortest.

    block                                          read last   drawn at random (seed 1)   questions
    1b-500b-standard, intact, PIQA, paused             60                 60              119 (one is in both)
    1b-100b-perturbed, 4 bits, PIQA, before stop       40                 40              80

These are the samples of Appendix E. Two earlier versions of this code scored them, one block each, and found largest
differences of 0.000006 and 0.00002 logits. This version does both in one run and gives the same samples.

The same as in the main run: the questions, in the order of results/confirm/items.csv, and their token ids; the
published weights; compression by src/compress.py; scoring by src/score.py; 1024 tokens per batch (configs/confirm.json).
Different: only the sampled questions are read, so each batch holds other questions with other padding. With
--batch-tokens 1 each question is read alone, without padding. The model is built empty and compress.apply fills every
weight from the file, as it does in the run after from_pretrained. 4 threads instead of 6. Only the plain gap is
compared: a centred gap needs every reference question of its relation, and in PIQA the two are the same.

Memory: one copy of the weights in 32 bits, about 4.7 GB. On Windows it waits for 6 GB free, and it stops by itself if
free memory falls below 0.7 GB or free disk below 5 GB (Windows grows its page file on that disk). About 6 minutes.

Writes one row per question and wrong answer (block, model, condition, bench, uid, wrong, saved, again, difference) and
prints, per block, the questions, the largest difference, the mean size of the saved gaps, the relative change of the
compressed weights and the seconds taken.
"""

import argparse
import json
import os
import random
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import compress
import fetch
import items as I
import laptop
import score as S

ROOT = Path(__file__).resolve().parent.parent
BLOCKS = (  # (model, setting, benchmark, questions read last, questions drawn at random, what happened to the block)
    ("1b-500b-standard", "fp", "piqa", 60, 60, "paused in the middle"),
    ("1b-100b-perturbed", "rtn4", "piqa", 40, 40, "saved before the stop"),
)
SEED = 1
NEED_GB, STOP_GB, STOP_DISK_GB = 6, 0.7, 5


def questions(tok, items_csv, bench):
    """[(item, probe)] of one benchmark, in the order of the run's items.csv, which is the order of its blocks."""
    uids = pd.read_csv(items_csv).query("bench == @bench")["uid"].tolist()
    by_uid = {i.uid: i for i in I.load(bench)}
    pairs = [(by_uid[u], S.probe(tok, by_uid[u])) for u in uids]
    assert all(p is not None for _, p in pairs), "a saved question has no probe: other token ids than in the run"
    return pairs


def pick(lengths, last, drawn, seed=SEED):
    """Positions, in block order, of the `last` questions score.score reads last and of `drawn` more at random."""
    order = [k for batch in S._batches(lengths, 1) for k in batch]  # one question per batch: the reading order
    return sorted(set(order[len(order) - last:]) | set(random.Random(seed).sample(range(len(lengths)), drawn)))


def build(folder):
    """A model of the folder's shape with no weights drawn: compress.apply then fills every parameter from the file."""
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(folder), dtype=torch.float32)
    model = model.to_empty(device="cpu").eval()
    model.model.rotary_emb = type(model.model.rotary_emb)(config=model.config)  # computed, not stored in the file
    return model


def again(model, pairs, chosen, saved, batch_tokens):
    """Rows (uid, wrong, saved gap, gap scored now) for the chosen questions. `saved`: gap by (uid, wrong)."""
    probes = [pairs[k][1] for k in chosen]
    new = S.score(model, probes, [None] * len(probes), [False] * len(probes), batch_tokens=batch_tokens)
    return [(pairs[k][0].uid, w, saved[pairs[k][0].uid, w], g[0]) for k, r in zip(chosen, new) for w, g in enumerate(r)]


def run(blocks, results, out, batch_tokens, folder_of=fetch.model, tok=None):
    """Scores the blocks again and writes the comparison to `out`. Returns it."""
    cfg = json.loads((ROOT / "configs" / "confirm.json").read_text())
    tok = tok or AutoTokenizer.from_pretrained(fetch.tokenizer(cfg["models"][0]))  # run.py's tokenizer
    gaps = pd.read_csv(results / "gaps.csv.gz")
    model, rows, pairs = None, [], {}
    for name, condition, bench, last, drawn, what in blocks:
        start = time.time()
        if bench not in pairs:
            pairs[bench] = questions(tok, results / "items.csv", bench)
        block = pairs[bench]
        chosen = pick([len(p[0]) for _, p in block], last, drawn)
        folder = folder_of(name)
        if model is None:  # the same model object for every block: compress.apply always starts from the file
            model = build(folder)
        change = compress.apply(model, folder / "model.safetensors", condition)
        g = gaps[(gaps["model"] == name) & (gaps["condition"] == condition) & (gaps["bench"] == bench)]
        found = again(model, block, chosen, g.set_index(["uid", "wrong"])["gap"], batch_tokens)
        t = pd.DataFrame(found, columns=["uid", "wrong", "saved", "again"])
        print(f"{name} {condition} {bench} ({what}): {len(chosen)} questions, largest difference "
              f"{(t['again'] - t['saved']).abs().max():.2g}, mean saved gap {t['saved'].abs().mean():.2f}, "
              f"weights changed {change:.3f}, {time.time() - start:.0f} s", flush=True)
        rows.append(t.assign(block=what, model=name, condition=condition, bench=bench))
    t = pd.concat(rows, ignore_index=True)
    t["difference"] = t["again"] - t["saved"]
    t = t[["block", "model", "condition", "bench", "uid", "wrong", "saved", "again", "difference"]]
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    print(f"largest difference over all: {t['difference'].abs().max():.2g} logits; wrote {out}", flush=True)
    return t


def guard():
    """Stops the process before the laptop runs out of memory or of disk for its page file."""
    disk = os.environ.get("SystemDrive", "C:") + "/"
    while True:
        ram, free = laptop.free_gb(), shutil.disk_usage(disk).free / 2 ** 30
        if ram < STOP_GB or free < STOP_DISK_GB:
            print(f"stopped: {ram:.1f} GB of memory and {free:.1f} GB of disk free", flush=True)
            os._exit(3)
        time.sleep(2)


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--results", type=Path, default=ROOT / "results" / "confirm")
    a.add_argument("--out", type=Path, default=None, help="default: <results>/rescore.csv")
    a.add_argument("--batch-tokens", type=int, default=None, help="default: the run's, 1024; 1 reads each question alone")
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--block", nargs=5, action="append", metavar=("MODEL", "SETTING", "BENCH", "LAST", "DRAWN"),
                   help="another block instead of the two of Appendix E; can be repeated")
    args = a.parse_args()
    blocks = [(m, c, b, int(n), int(k), "chosen") for m, c, b, n, k in args.block] if args.block else BLOCKS
    batch = args.batch_tokens or json.loads((ROOT / "configs" / "confirm.json").read_text())["batch_tokens"]
    if sys.platform == "win32":
        laptop.share(need_gb=NEED_GB)
        threading.Thread(target=guard, daemon=True).start()
    torch.set_num_threads(args.threads)
    compress.safe_open = laptop.Weights  # the same tables, read one at a time: opening the whole file takes 2.2 GB more
    run(blocks, args.results, args.out or args.results / "rescore.csv", batch)


if __name__ == "__main__":
    main()
