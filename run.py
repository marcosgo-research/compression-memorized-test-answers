"""Scores Hubble benchmark items under each compression setting, for the exposed and the standard model.

    uv run --locked python -X utf8 run.py [config.json]

Writes results/<name>/: gaps.csv.gz (one row per model, condition, item and wrong answer), passages.csv, and the
tables of src/analysis.py, or those of src/third.py when the config names a pilot to compare with, or those of
src/second.py when it also names the third models' folder, or those of src/confirm.py for the reserved half, which shows
no estimate before every score exists. A config with "written" has the models write their answers instead (src/written.py).
Each finished block is also kept in the shared data folder
under a hash of everything that determines it, so an interrupted run resumes and a changed one never reuses an old
block.
"""

import collections
import faulthandler
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
import analysis
import compress
import confirm
import fetch
import items as I
import laptop
import score as S
import second
import third
import written

try:
    import orx_run as orx
except Exception:  # no helper: the run goes on and reports nothing
    sys.stderr.write("orx_run.py (an optional OpenResearch helper) is not here: the run works the same, without a progress report\n")

    class _Off:
        def __getattr__(self, name): return self
        def __call__(self, *args, **kwargs): return self
        def __enter__(self): return self
        def __exit__(self, *exc): return False

    sys.modules["orx_run"] = _Off()
    import orx_run as orx

NEXT_GB = 1.5  # opening the next model's weights into the one in memory takes up to 1 GB more
CODE = [(ROOT / "src" / f).read_text(encoding="utf8") for f in ("score.py", "compress.py")]


def block_path(*what):
    key = hashlib.sha256(json.dumps([CODE, torch.__version__, *what]).encode()).hexdigest()[:24]
    return fetch.DATA / "blocks" / f"{key}.json"


def preview(out, benches, condition, bar):
    gaps, items = pd.read_csv(out / "gaps.csv.gz"), pd.read_csv(out / "items.csv")
    for bench in benches:
        t = analysis.summarize(analysis.Bench(gaps, items, bench), draws=500)[0]
        v = t[t["condition"] == condition].set_index("quantity")
        bar.row("retention", setting=f"{condition} {bench}",
                skill_kept=v.loc["skill_kept", "value"], memory_kept=v.loc["memory_kept", "value"],
                memory_minus_skill=v.loc["contrast", "value"], low=v.loc["contrast", "lo"],
                high=v.loc["contrast", "hi"])


def write_answers(cfg, out):
    laptop.share(cfg["need_gb"])
    torch.set_num_threads(cfg["threads"])
    compress.safe_open = laptop.Weights  # the same tables for less memory; compress.py is part of every block's key
    held = []

    def open_model(name, condition):
        laptop.share(NEXT_GB if held else cfg["need_gb"])
        folder = fetch.model(name)
        if not held:
            held.append(AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).eval())
        error = compress.apply(held[0], folder / "model.safetensors", condition)
        print(f"{name} {condition}: weights changed by {error:.3f}", flush=True)
        return held[0]

    total = len(written.questions(Path(cfg["scores"]))) * len(cfg["models"]) * len(cfg["conditions"])
    orx.plan([{"phase": "write", "of": total, "unit": "answers"}, {"phase": "analyse", "of": 1, "unit": "report"}])
    bar = orx.progress(total=total, unit="answers", phase="write")
    written.run(cfg, out, bar, block_path, open_model)
    with bar.phase("analyse", total=1, unit="report") as last:
        written.report(out, Path(cfg["scores"]))
        last.step(1)
    print(f"wrote {out.resolve()}", flush=True)


def main():
    faulthandler.enable()  # a crash inside a library says where it happened
    cfg = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else "config.json").read_text())
    out = Path("results") / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    (fetch.DATA / "blocks").mkdir(parents=True, exist_ok=True)
    if cfg.get("written"):
        return write_answers(cfg, out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        laptop.share(need_gb=6)
        torch.set_num_threads(cfg["threads"])

    folders = {m: fetch.model(m) for m in cfg["models"]}
    tok = AutoTokenizer.from_pretrained(folders[cfg["models"][0]])
    chosen = {}
    for bench, per_dose in {**cfg["benchmarks"], **cfg["intact_only"]}.items():
        its = I.sample(I.load(bench), cfg["half"], {int(d): n for d, n in per_dose.items()}, cfg["seed"])
        known = collections.Counter(i.group for i in its if i.dose == 0)  # the usual answer needs enough questions
        pairs = [(i, p) for i in its if (p := S.probe(tok, i)) and (not i.group or known[i.group] >= cfg["min_reference"])]
        chosen[bench] = [i for i, _ in pairs], [p for _, p in pairs]
        print(f"{bench}: {len(pairs)} of {len(its)} items usable", flush=True)
    pd.DataFrame([{"uid": i.uid, "bench": b, "dose": i.dose, "group": i.group}
                  for b, (its, _) in chosen.items() for i in its]).to_csv(out / "items.csv", index=False)
    texts = I.passages(cfg["half"], {int(d): n for d, n in cfg["passages"].items()}, cfg["seed"])
    texts = [(u, d, tok(t, add_special_tokens=False)["input_ids"][: cfg["passage_tokens"]]) for u, d, t in texts]
    texts = [t for t in texts if len(t[2]) == cfg["passage_tokens"]]

    # Whole settings come first, each for both models, so a run that is cut short still answers something.
    # "only" limits a model to some of the settings.
    blocks = [*(["passages"] if texts else []), *cfg["benchmarks"]]
    jobs = [(c, m, blocks) for c in cfg["conditions"] for m in cfg["models"]
            if c in cfg.get("only", {}).get(m, cfg["conditions"])]
    jobs += [("fp", m, list(cfg["intact_only"])) for m in cfg["models"] if cfg["intact_only"]]
    size = {b: sum(len(p[0]) for p in probes) for b, (_, probes) in chosen.items()}
    size["passages"] = sum(len(t[2]) for t in texts)
    total = sum(size[b] for _, _, names in jobs for b in names)
    print(f"{total} tokens to read: {size}", flush=True)
    orx.plan([{"phase": "score", "of": total, "unit": "tokens"}, {"phase": "analyse", "of": 1, "unit": "report"}])
    bar = orx.progress(total=total, unit="tokens", phase="score")
    done, model, gaps, reading = 0, None, [], []

    def tick(n):
        nonlocal done
        done += n
        bar.step(done)

    for condition, name, blocks in jobs:
        revision, ready = fetch.MODELS[name][1], False
        for bench in blocks:
            if bench == "passages":
                path = block_path(revision, condition, [t[2] for t in texts])
            else:
                its, probes = chosen[bench]
                groups, reference = [i.group or None for i in its], [i.dose == 0 for i in its]
                path = block_path(revision, condition, probes, groups, reference)
            if path.exists():
                result = json.loads(path.read_text())
                tick(size[bench])
            else:
                if not ready:
                    if model is None:
                        model = AutoModelForCausalLM.from_pretrained(folders[name], dtype=torch.float32).to(device).eval()
                    elif device == "cpu":
                        laptop.share(need_gb=4)  # opening the next weights with memory exhausted crashed a run
                    error = compress.apply(model, folders[name] / "model.safetensors", condition)
                    print(f"{name} {condition}: weights changed by {error:.3f}", flush=True)
                    ready = True
                start = time.time()
                options = {"batch_tokens": cfg["batch_tokens"], "device": device, "tick": tick}
                result = (S.recite(model, [t[2] for t in texts], **options) if bench == "passages"
                          else S.score(model, probes, groups, reference, **options))
                part = path.with_suffix(".part")
                part.write_text(json.dumps(result, allow_nan=False))
                part.replace(path)
                print(f"{name} {condition} {bench}: {size[bench] / (time.time() - start):.0f} tokens/s", flush=True)
            if bench == "passages":
                reading += [(name, condition, u, d, *r) for (u, d, _), r in zip(texts, result)]
            else:
                gaps += [(name, condition, bench, i.uid, k, *g) for i, r in zip(its, result) for k, g in enumerate(r)]
                right = {high: [min(g[0] for g in r) > 0 for i, r in zip(its, result) if (i.dose >= 64) == high]
                         for high in (False, True)}
                shown = {k: sum(right[high]) / len(right[high])
                         for k, high in (("accuracy_seen", True), ("accuracy_other", False)) if right[high]}
                if cfg["half"] == "confirm":  # nothing about the reserved half is shown before every score exists
                    shown = {"questions": len(its)}
                bar.row("blocks", block=f"{condition} {bench} {name}", **shown)
        if name == cfg["models"][-1] or "pilot" in cfg:  # write what there is and show the first estimates
            pd.DataFrame(gaps, columns=["model", "condition", "bench", "uid", "wrong", "gap", "centred"]
                         ).to_csv(out / "gaps.csv.gz", index=False)
            pd.DataFrame(reading, columns=["model", "condition", "uid", "dose", "ll", "exact"]
                         ).to_csv(out / "passages.csv", index=False)
            if condition != "fp" and "pilot" not in cfg and cfg["half"] == "explore":
                try:
                    preview(out, cfg["benchmarks"], condition, bar)
                except Exception:  # a preview must not stop hours of scoring; the final report does raise
                    traceback.print_exc()

    with bar.phase("analyse", total=1, unit="report") as last:
        if cfg["half"] == "confirm":
            confirm.report(out)
        elif "third" in cfg:
            second.report(ROOT / cfg["pilot"], ROOT / cfg["third"], out)
        elif "pilot" in cfg:
            third.report(ROOT / cfg["pilot"], out)
        else:
            analysis.report(out)
        last.step(1)
    print(f"wrote {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
