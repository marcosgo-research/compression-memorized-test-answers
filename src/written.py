"""Written answers to the PopQA questions of the reserved half: how much of what the copies add survives compression
when the model has to write the answer instead of choosing one among four.

    uv run --locked python -X utf8 run.py configs/written.json      writes the answers, then the tables below
    uv run --locked python -X utf8 src/written.py results/written   repeats the tables from the saved answers

An answer is read in four ways (`write.right`): it starts with any form of the answer that PopQA accepts (the reading of
the rule), it is one of those forms and nothing else, it is the first form, the only one the suite inserted, or it has an
accepted form somewhere, which is kinder to the standard models: they never saw the format and often write a sentence.

Beside each of them, on the same questions and the same resamples: the choice among four answers of the main test, and
the strength of the memorized answers in logits. The rule is in docs/plan_investigacion.md and in `verdict` below.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import confirm
import fetch
import items as I
import write
from after import interval
from confirm import EXPOSED, HIGH, SETTINGS

READINGS = ("starts", "exact", "inside", "first form")
ENOUGH = 0.05  # points that the copies must add in the intact model, beyond doubt, for a share of them to mean something
MOST = 0.5


def questions(folder):
    """[(id, copies, question)] of the PopQA questions scored in the main test, in the same order."""
    kept = pd.read_csv(folder / "items.csv").query("bench == 'popqa'")
    text = {i.uid: i.options[i.gold][0] for i in I.load("popqa")}
    return [(uid, int(d), text[uid]) for uid, d in zip(kept["uid"], kept["dose"])]


def accepted():
    import gzip
    with gzip.open(fetch.items("popqa"), "rt", encoding="utf8") as f:
        return write.forms(json.loads(line) for line in f)


def read(answers, forms):
    """One row per question, one column per (reading, model, setting), 1 when right."""
    marks = [(*write.right(text, forms[uid]), write.right(text, forms[uid][:1])[1])
             for uid, text in zip(answers["uid"], answers["text"].fillna(""))]
    wide = answers[["uid", "model", "condition"]].assign(**{r: [float(m[k]) for m in marks] for k, r in enumerate(READINGS)})
    return wide.pivot(index="uid", columns=["model", "condition"], values=list(READINGS))


def added(right, rows, weights):
    """{(model, setting, copies): draws} of what copies add: exposed minus standard model, less the same at zero copies.

    With copies = 0 it is the exposed model minus the standard one on questions never inserted.
    """
    out = {}
    for name, (model, standard, _) in EXPOSED.items():
        for c in SETTINGS:
            v = (right[model, c] - right[standard, c]).to_numpy()
            mean = {d: weights[d] @ v[i] for d, i in rows.items()}
            out[name, c, 0] = mean[0]
            out |= {(name, c, d): mean[d] - mean[0] for d in HIGH}
            out[name, c, "16 to 256"] = np.mean([mean[d] - mean[0] for d in HIGH], 0)
    return out


def table(right, gaps, dose, draws=2000, seed=0):
    """`right`: see `read`. `gaps`: {"gap" | "centred": questions x (model, setting)}, the nearest and the mean gap."""
    rows = {d: np.flatnonzero(dose == d) for d in (0, *HIGH)}
    weights = confirm.resample(rows, draws, np.random.default_rng(seed))
    out = []

    def put(who, condition, reading, copies, quantity, v):
        out.append({"who": who, "condition": condition, "reading": reading, "copies": str(copies), "quantity": quantity,
                    **interval(v)})

    measures = {r: right[r] for r in READINGS} | {"choice": (gaps["gap"] > 0).astype(float), "strength": gaps["centred"]}
    kept = {}
    for reading, x in measures.items():
        if reading != "strength":
            for m, c in x.columns:
                for d, i in rows.items():
                    put(m, c, reading, d, "accuracy", weights[d] @ x[m, c].to_numpy()[i])
        size = added(x, rows, weights)
        for (name, c, d), v in size.items():
            put(name, c, reading, d, "added", v)
            if c != "fp" and d != 0:
                kept[reading, name, c, d] = v / size[name, "fp", d]
                put(name, c, reading, d, "share kept", kept[reading, name, c, d])
    for (reading, name, c, d), v in kept.items():
        if reading in READINGS:
            for other in ("choice", "strength"):
                put(name, c, reading, d, f"share kept, minus {other}", v - kept[other, name, c, d])
    return pd.DataFrame(out)


def verdict(t, condition="rtn4"):
    """The rule fixed before any written answer was seen."""
    t = t[(t["reading"] == "starts") & (t["copies"] == "16 to 256")].set_index(["who", "condition", "quantity"])
    out = []
    for name in EXPOSED:
        points, share = t.loc[(name, "fp", "added")], t.loc[(name, condition, "share kept")]
        row = {"who": name, "condition": condition, "points added": points["value"], "share kept": share["value"],
               "lo": share["lo"], "hi": share["hi"]}
        if points["lo"] <= ENOUGH:
            out.append({**row, "most stays": "too few points to follow", "against choice": "", "against strength": ""})
            continue
        row["most stays"] = "yes" if share["lo"] > MOST else "no" if share["hi"] < MOST else "cannot tell"
        for other in ("choice", "strength"):
            d = t.loc[(name, condition, f"share kept, minus {other}")]
            row[f"against {other}"] = "keeps more" if d["lo"] > 0 else "keeps less" if d["hi"] < 0 else "cannot tell"
        out.append(row)
    return pd.DataFrame(out)


def report(folder, scores, draws=2000):
    answers = pd.read_csv(folder / "answers.csv.gz", keep_default_na=False)
    kept = pd.read_csv(scores / "items.csv").query("bench == 'popqa'")
    right = read(answers, accepted()).reindex(kept["uid"])
    assert right.notna().all(axis=None), "missing answers"
    g = pd.read_csv(scores / "gaps.csv.gz").query("bench == 'popqa'").groupby(["uid", "model", "condition"])
    gaps = {"gap": g["gap"].min(), "centred": g["centred"].mean()}
    gaps = {k: v.unstack(["model", "condition"]).reindex(kept["uid"]) for k, v in gaps.items()}
    t = table(right, gaps, kept["dose"].to_numpy(), draws)
    result = pd.concat([verdict(t, c) for c in SETTINGS[1:]])
    t.to_csv(folder / "written.csv", index=False)
    result.to_csv(folder / "verdict.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 900)
    t["text"] = [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in t[["value", "lo", "hi"]].to_numpy()]
    for quantity, one in t.groupby("quantity", sort=False):
        print(f"\n{quantity}\n", one.pivot(index=["reading", "who", "copies"], columns="condition", values="text").reindex(
            columns=list(SETTINGS)).fillna("").to_string())
    print("\nThe rule (4 bits); the same reading under pruning has no rule\n", result.round(3).to_string(index=False), flush=True)
    return t, result


def run(cfg, out, bar, block_path, open_model):
    """Writes the answers setting by setting. No accuracy is computed before every answer exists."""
    from transformers import AutoTokenizer
    asked = questions(Path(cfg["scores"]))
    tok = AutoTokenizer.from_pretrained(fetch.model(cfg["models"][0]))
    # By length, so that questions of one length meet in a batch, and in parts, so that a crash costs one part
    asked.sort(key=lambda q: (len(tok(q[2], add_special_tokens=False)["input_ids"]), q[0]))
    size = -(-len(asked) // cfg["parts"])
    parts = [asked[k: k + size] for k in range(0, len(asked), size)]
    code = Path(write.__file__).read_text(encoding="utf8")
    done, answers = 0, []
    for condition in cfg["conditions"]:
        for name in cfg["models"]:
            model = None
            for k, part in enumerate(parts, 1):
                path = block_path("written", code, fetch.MODELS[name][1], condition, [q for *_, q in part], cfg["longest"], cfg["batch"])
                if path.exists():
                    texts = json.loads(path.read_text(encoding="utf8"))
                    done += len(part)
                else:
                    model = model or open_model(name, condition)

                    def tick(n):
                        nonlocal done
                        done += n
                        bar.step(done)

                    texts = write.answers(model, tok, [q for *_, q in part], cfg["batch"], cfg["longest"], tick)
                    temporary = path.with_suffix(".part")
                    temporary.write_text(json.dumps(texts), encoding="utf8")
                    temporary.replace(path)
                bar.step(done)
                answers += [(name, condition, uid, text) for (uid, *_), text in zip(part, texts)]
                bar.row("blocks", block=f"{condition} {name} part {k} of {len(parts)}", questions=len(part))
    pd.DataFrame(answers, columns=["model", "condition", "uid", "text"]).to_csv(
        out / "answers.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results/confirm"))
