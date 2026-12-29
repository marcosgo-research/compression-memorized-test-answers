"""The results tables of the paper, from results/confirm/. From the repository root:

    uv run --locked python -X utf8 tables/make_tables.py
"""

from pathlib import Path

import pandas as pd

R, OUT = Path("results/confirm"), Path("tables")
KEY = ["bench", "who", "condition", "quantity"]
T = pd.concat([pd.read_csv(R / f) for f in ("confirm.csv", "after.csv")]).set_index(KEY)[["value", "lo", "hi"]]
LEAN = pd.read_csv(R / "leaning.csv").set_index(["who", "condition"])
MODELS = {"first": "100B, first", "second": "100B, second", "third": "500B"}
SETTINGS = {"rtn4": "4 bits", "mag30": "30\\% pruning"}
BENCHES = {"popqa": "PopQA", "piqa": "PIQA", "pooled": "Both"}


def number(v, digits=2):
    text = f"{v:.{digits}f}"
    return f"$-${text[1:]}" if text.startswith("-") and float(text) else text.lstrip("-")


def cell(r, digits=2, scale=1):
    v, lo, hi = (scale * x for x in r)
    return f"{number(v, digits)} [{number(lo, digits)}, {number(hi, digits)}]"


def write(name, columns, head, rows, notes=""):
    """`rows` holds lists of cells, or None for a rule between blocks."""
    body = "\n".join("\\midrule" if r is None else " & ".join(r) + " \\\\" for r in rows)
    (OUT / f"{name}.tex").write_text(
        f"% Made by tables/make_tables.py\n\\begin{{tabular}}{{{columns}}}\n\\toprule\n{' & '.join(head)} \\\\\n\\midrule\n{body}\n"
        f"\\bottomrule\n\\end{{tabular}}\n{notes}", encoding="utf8", newline="\n")


def get(bench, who, condition, quantity, **how):
    return cell(T.loc[(bench, who, condition, quantity)], **how)


def blocks(build):
    """One block of rows per setting, a rule between them."""
    out = []
    for i, c in enumerate(SETTINGS):
        out += [None] * bool(i) + [r for m in MODELS for r in build(c, m)]
    return out


write("strength", "llcccc", ["Setting", "Model", "Memorized", "Own", "Never inserted", "Shared"],
      blocks(lambda c, m: [[SETTINGS[c], MODELS[m], *(get("pooled", m, c, f"{q} kept") for q in ("memory", "own", "unseen", "shared"))]]))

write("contrasts", "llccc",
      ["Setting", "Model", "Memorized $-$ shared", "Memorized $-$ never inserted", "Memorized $-$ own"],
      blocks(lambda c, m: [[SETTINGS[c], MODELS[m], *(get("pooled", m, c, f"memory minus {q}") for q in ("shared", "unseen", "own"))]]))

write("size", "llcccc",
      ["", "", "\\multicolumn{2}{c}{Never-inserted questions of the same size}", "\\multicolumn{2}{c}{Own preferences of the same size}"],
      [["Setting", "Model", "Matched", "Curve", "Matched", "Curve"], None] + blocks(
          lambda c, m: [[SETTINGS[c], MODELS[m], *(get("pooled", m, c, f"minus {q}") for q in (
              "same size, chosen", "same size, curve", "own part, chosen", "own part, curve"))]]))

write("accuracy", "lccccc", ["Model", "Intact", "4 bits", "30\\% pruning", "Share kept, 4 bits", "Share kept, pruning"],
      [[MODELS[m], *(get("pooled", m, c, "accuracy added by the copies", digits=0, scale=100) for c in ("fp", "rtn4", "mag30")),
        *(get("pooled", m, c, "share kept of the accuracy added") for c in SETTINGS)] for m in MODELS])

write("by_benchmark", "lllcccc", ["Setting", "Model", "Benchmark", "Memorized", "Own", "Never inserted", "Shared"],
      blocks(lambda c, m: [[SETTINGS[c] if b == "popqa" and m == "first" else "", MODELS[m] if b == "popqa" else "", BENCHES[b],
                            *(get(b, m, c, f"{q} kept") for q in ("memory", "own", "unseen", "shared"))] for b in ("popqa", "piqa")]))

write("size_by_benchmark", "lllcccc", ["", "", "", "\\multicolumn{2}{c}{Same size}", "\\multicolumn{2}{c}{Own, same size}"],
      [["Setting", "Model", "Benchmark", "Matched", "Curve", "Matched", "Curve"], None] + blocks(
          lambda c, m: [[SETTINGS[c] if b == "popqa" and m == "first" else "", MODELS[m] if b == "popqa" else "", BENCHES[b],
                         *(get(b, m, c, f"minus {q}") for q in ("same size, chosen", "same size, curve", "own part, chosen",
                                                              "own part, curve"))] for b in ("popqa", "piqa")]))

write("accuracy_by_benchmark", "llccccc",
      ["Model", "Benchmark", "Setting", "Never inserted", "16 to 256 copies", "Added by the copies"],
      [r for i, m in enumerate(MODELS) for r in [None] * bool(i) + [
          [MODELS[m] if (b, c) == ("popqa", "fp") else "", BENCHES[b] if c == "fp" else "", {"fp": "Intact", **SETTINGS}[c],
           *(get(b, m, c, q, digits=1, scale=100) for q in ("accuracy, never inserted", "accuracy, 16 to 256 copies",
                                                          "accuracy added by the copies"))]
          for b in ("popqa", "piqa") for c in ("fp", "rtn4", "mag30")]])


def pull(who, name):
    r, s = LEAN.loc[(who, "fp")], T.loc[("popqa", who, "fp")]["value"]
    p = "$<$0.001" if r["p"] < .001 else f"{r['p']:.3f}"
    kept = [cell((LEAN.loc[(who, c), k] for k in ("kept", "kept_lo", "kept_hi"))) for c in SETTINGS] if who != "placebo" else ["", ""]
    kept = [k.replace("$-$inf", "none") for k in kept]
    return [name, number(r["slope"]), p, f"{100 * s['variance explained by exposure, usual gaps']:.1f}\\%", *kept]


write("pull", "lccccc", ["Model against its standard", "Slope", "$p$", "Variance explained", "Kept, 4 bits", "Kept, pruning"],
      [pull(m, n) for m, n in MODELS.items()] + [None, pull("placebo", "Standard 500B against 100B")])
print(*(p.name for p in sorted(OUT.glob("*.tex"))))
for name in ("strength", "contrasts", "size", "accuracy", "pull"):
    print(f"\n{name}\n" + (OUT / f"{name}.tex").read_text(encoding="utf8"))
