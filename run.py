"""Scores Hubble benchmark items under each compression condition, for the exposed and the clean model.

    uv run --locked python -X utf8 run.py [config.json]

Writes results/<name>/scores.csv.gz (one row per model, condition, item and option) and conditions.csv.
A finished (model, condition, benchmark) block is kept on disk, so an interrupted run resumes.
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent / "src"))
import compress
import fetch
import items as I
import score as S

try:
    import orx_run as orx
except Exception:  # no helper: the run goes on and reports nothing
    sys.stderr.write("orx_run.py is missing, so this run reports no progress\n")

    class _Off:
        def __getattr__(self, name): return self
        def __call__(self, *args, **kwargs): return self
        def __enter__(self): return self
        def __exit__(self, *exc): return False

    sys.modules["orx_run"] = _Off()
    import orx_run as orx


def main():
    cfg = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else "config.json").read_text())
    out = Path("results") / cfg["name"]
    blocks = out / "blocks"
    blocks.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if cfg.get("threads") and device == "cpu":
        torch.set_num_threads(cfg["threads"])

    per_dose = {int(d): n for d, n in cfg["per_dose"].items()}
    chosen = {b: I.sample(I.load(b), cfg["half"], per_dose, cfg["seed"]) for b in cfg["benchmarks"]}
    pd.DataFrame([{"uid": i.uid, "bench": b, "dose": i.dose, "half": i.half, "gold": i.gold, "n_options": len(i.options),
                   "group": i.group} for b, its in chosen.items() for i in its]).to_csv(out / "items.csv", index=False)

    cells = [(m, c) for m in cfg["models"] for c in cfg["conditions"]]
    total = len(cells) * len(cfg["benchmarks"])
    bar = orx.progress(total=total, unit="blocks", phase="score")
    errors, done, loaded = [], 0, None
    for name, condition in cells:
        if name != loaded:
            folder = fetch.model(name)
            tok = AutoTokenizer.from_pretrained(folder)
            model = None  # frees the previous model before the next one loads
            model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).to(device).eval()
            original = {n: m.weight.detach().to(torch.bfloat16).clone() for n, m in compress.targets(model)}
            drift = max(float((original[n].float() - m.weight).abs().max()) for n, m in compress.targets(model))
            print(f"{name}: {len(original)} matrices, bf16 copy differs by at most {drift:.2e}", flush=True)
            loaded = name
        error = compress.apply(model, original, condition)
        errors.append({"model": name, "condition": condition, "weight_error": error})
        for bench, its in chosen.items():
            path = blocks / f"{name}__{condition}__{bench}.csv"
            if not path.exists():
                start = time.time()
                reqs = S.requests(tok, its)
                res = S.score(model, reqs, cfg["batch_tokens"], device=device)
                rows = pd.DataFrame([{"uid": its[i].uid, "option": o, "ll": r[0], "n_tok": r[1], "n_top": r[2]}
                                     for (i, o, _, _), r in zip(reqs, res)])
                rows.insert(0, "condition", condition)
                rows.insert(0, "model", name)
                rows.to_csv(path.with_suffix(".tmp"), index=False)
                path.with_suffix(".tmp").replace(path)
                gold = {it.uid: it.gold for it in its}
                pick = rows.loc[rows.groupby("uid")["ll"].idxmax()]
                acc = float((pick["option"].values == pick["uid"].map(gold).values).mean())
                tokens = sum(len(r[2]) for r in reqs)
                print(f"{name} {condition} {bench}: acc {acc:.3f} | {tokens} tokens in {time.time() - start:.0f}s "
                      f"({tokens / (time.time() - start):.0f}/s) | weight error {error:.3f}", flush=True)
                bar.row("blocks", model=name, condition=condition, benchmark=bench, accuracy=acc)
            done += 1
            bar.step(done, weight_error=error)

    pd.DataFrame(errors).to_csv(out / "conditions.csv", index=False)
    everything = pd.concat([pd.read_csv(blocks / f"{m}__{c}__{b}.csv") for m, c in cells for b in cfg["benchmarks"]])
    everything.to_csv(out / "scores.csv.gz", index=False)
    print(f"wrote {out / 'scores.csv.gz'}: {len(everything)} rows", flush=True)


if __name__ == "__main__":
    main()
