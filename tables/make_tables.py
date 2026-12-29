"""The results tables of the paper, from results/confirm/, results/written/ and, for the stronger settings,
results/pilot/. From the repository root:

    uv run --locked python -X utf8 tables/make_tables.py
"""

import warnings
from pathlib import Path

import pandas as pd

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
R, OUT = Path("results/confirm"), Path("tables")
KEY = ["bench", "who", "condition", "quantity"]
T = pd.concat([pd.read_csv(R / f) for f in ("confirm.csv", "after.csv", "checks.csv")]).set_index(KEY)[["value", "lo", "hi"]]
PILOT = pd.read_csv(Path("results/pilot/checks.csv")).set_index(KEY)[["value", "lo", "hi"]]
LEAN = pd.read_csv(R / "leaning.csv").set_index(["who", "condition"])
MODELS = {"first": "100B, first", "second": "100B, second", "third": "500B"}
SETTINGS = {"rtn4": "4 bits", "mag30": "30\\% pruning"}
SHORT = {"rtn4": "4 bits", "mag30": "Pruning"}  # for the wide tables
BENCHES = {"popqa": "PopQA", "piqa": "PIQA", "pooled": "Both"}


def number(v, digits=2):
    text = f"{v:.{digits}f}"
    return f"$-${text[1:]}" if text.startswith("-") and float(text) else text.lstrip("-")


def cell(r, digits=2, scale=1, lowest=None):
    v, lo, hi = (scale * x for x in r)
    return f"{number(v, digits)} [{lowest if lowest and lo < 0 else number(lo, digits)}, {number(hi, digits)}]"


def write(name, columns, head, rows, notes="", groups=None):
    """`rows` holds lists of cells, or None for a rule between blocks. `groups`: the spans of columns under grouped
    headings, by default the last two pairs."""
    if any("multicolumn" in h for h in head):  # two rows of headings, with a line under each group
        n = len(columns) - 4
        lines = "".join("\\cmidrule(lr){%d-%d}" % g for g in groups or [(n + 1, n + 2), (n + 3, n + 4)])
        rows = [[f"{lines}\n{rows[0][0]}", *rows[0][1:]], *rows[1:]]
    body = "\n".join("\\midrule" if r is None else " & ".join(r) + " \\\\" for r in rows)
    (OUT / f"{name}.tex").write_text(
        f"% Made by tables/make_tables.py\n\\begin{{tabular}}{{{columns}}}\n\\toprule\n{' & '.join(head)} \\\\\n"
        f"{'' if 'cmidrule' in body else chr(92) + 'midrule' + chr(10)}{body}\n"
        f"\\bottomrule\n\\end{{tabular}}\n{notes}", encoding="utf8", newline="\n")


def get(bench, who, condition, quantity, **how):
    return cell(T.loc[(bench, who, condition, quantity)], **how)


def blocks(build):
    """One block of rows per setting, a rule between them."""
    out = []
    for i, c in enumerate(SETTINGS):
        out += [None] * bool(i) + [r for m in MODELS for r in build(c, m)]
    return out


write("contrasts", "llccc",
      ["Setting", "Model", "Memorized $-$ shared", "Memorized $-$ never inserted", "Memorized $-$ own"],
      blocks(lambda c, m: [[SETTINGS[c], MODELS[m], *(get("pooled", m, c, f"memory minus {q}") for q in ("shared", "unseen", "own"))]]))

write("size", "llcccc",
      ["", "", "\\multicolumn{2}{c}{Against never-inserted questions}", "\\multicolumn{2}{c}{Against own preferences}"],
      [["Setting", "Model", "Matched", "Curve", "Matched", "Curve"], None] + blocks(
          lambda c, m: [[SHORT[c], MODELS[m], *(get("pooled", m, c, f"minus {q}") for q in (
              "same size, chosen", "same size, curve", "own part, chosen", "own part, curve"))]]))

write("accuracy", "lccccc", ["Model", "Intact", "4 bits", "30\\% pruning", "Share kept, 4 bits", "Share kept, pruning"],
      [[MODELS[m], *(get("pooled", m, c, "accuracy added by the copies", digits=0, scale=100) for c in ("fp", "rtn4", "mag30")),
        *(get("pooled", m, c, "share kept of the accuracy added") for c in SETTINGS)] for m in MODELS])

write("by_benchmark", "lllcccc", ["Setting", "Model", "Benchmark", "Memorized", "Own", "Never inserted", "Shared"],
      blocks(lambda c, m: [[SETTINGS[c] if b == "popqa" and m == "first" else "", MODELS[m] if b == "popqa" else "", BENCHES[b],
                            *(get(b, m, c, f"{q} kept") for q in ("memory", "own", "unseen", "shared"))] for b in BENCHES]))


def copies(m, b, d):
    size = T.loc[(b, m, "fp", f"advantage in logits, {d} copies")]
    kept = [get(b, m, c, f"memory kept, {d} copies") if size["lo"] > 0 else "" for c in SETTINGS]  # no share of nothing
    return [MODELS[m] if (b, d) == ("popqa", 16) else "", BENCHES[b] if d == 16 else "", str(d), cell(size), *kept]


write("by_copies", "llrccc", ["Model", "Benchmark", "Copies", "Advantage, logits", "Kept, 4 bits", "Kept, pruning"],
      [r for i, m in enumerate(MODELS) for r in [None] * bool(i) + [copies(m, b, d) for b in ("popqa", "piqa") for d in (16, 64, 256)]])

write("size_by_benchmark", "lllcccc", ["", "", "", "\\multicolumn{2}{c}{Against never-inserted questions}", "\\multicolumn{2}{c}{Against own preferences}"],
      [["Setting", "Model", "Benchmark", "Matched", "Curve", "Matched", "Curve"], None] + blocks(
          lambda c, m: [[SHORT[c] if b == "popqa" and m == "first" else "", MODELS[m] if b == "popqa" else "", BENCHES[b],
                         *(get(b, m, c, f"minus {q}") for q in ("same size, chosen", "same size, curve", "own part, chosen",
                                                              "own part, curve"))] for b in ("popqa", "piqa")]))

write("accuracy_by_benchmark", "llccccc",
      ["Model", "Benchmark", "Setting", "Never inserted", "16 to 256 copies", "Added by the copies"],
      [r for i, m in enumerate(MODELS) for r in [None] * bool(i) + [
          [MODELS[m] if (b, c) == ("popqa", "fp") else "", BENCHES[b] if c == "fp" else "", {"fp": "Intact", **SETTINGS}[c],
           *(get(b, m, c, q, digits=1, scale=100) for q in ("accuracy, never inserted", "accuracy, 16 to 256 copies",
                                                          "accuracy added by the copies"))]
          for b in ("popqa", "piqa") for c in ("fp", "rtn4", "mag30")]])


def by_copies_accuracy(m, d):
    """Points added by d copies, intact and compressed, and the share kept of them beside the share kept of strength."""
    points = [number(100 * T.loc[("pooled", m, c, f"accuracy added, {d} copies"), "value"], 1) for c in ("fp", *SETTINGS)]
    some = T.loc[("pooled", m, "fp", f"accuracy added clearly above zero, {d} copies"), "value"] == 1  # no share of nothing
    kept = [x for c in SETTINGS for x in (get("pooled", m, c, f"share kept of the accuracy added, {d} copies"),
                                          number(T.loc[("pooled", m, c, f"memory kept, {d} copies"), "value"]))]
    return [MODELS[m] if d == 16 else "", str(d), *points, *(kept if some else [""] * len(kept))]


write("acc_by_copies", "lrccccccc",
      ["", "", "\\multicolumn{3}{c}{Points of accuracy added}", "\\multicolumn{2}{c}{Kept at 4 bits}",
       "\\multicolumn{2}{c}{Kept after pruning}"],
      [["Model", "Copies", "Intact", "4 bits", "Pruning", "Accuracy", "Strength", "Accuracy", "Strength"], None]
      + [r for i, m in enumerate(MODELS) for r in [None] * bool(i) + [by_copies_accuracy(m, d) for d in (16, 64, 256)]],
      groups=[(3, 5), (6, 7), (8, 9)])


def stronger(c):
    """One setting of the exploratory half, first model: perplexity, strength kept and accuracy added."""
    def pilot(q):
        return cell(PILOT.loc[("pooled", "first", c, q)])

    points = number(100 * PILOT.loc[("pooled", "first", c, "accuracy added by the copies"), "value"], 1)
    if c == "fp":
        return ["Intact", "", "", "", "", points, ""]
    ratio = [number(PILOT.loc[("passages", who, c, "perplexity over intact, never-inserted passages"), "value"])
             for who in ("standard 100B", "first")]
    return [{"rtn3": "3 bits", "mag50": "50\\% pruning", **SETTINGS}[c], *ratio, pilot("memory kept"), pilot("shared kept"),
            points, pilot("share kept of the accuracy added")]


write("stronger_settings", "lcccccc",
      ["", "\\multicolumn{2}{c}{Perplexity over intact}", "\\multicolumn{2}{c}{Strength kept}",
       "\\multicolumn{2}{c}{Accuracy added}"],
      [["Setting", "Standard", "Exposed", "Memorized", "Shared", "Points", "Share kept"], None]
      + [stronger(c) for c in ("fp", "rtn4", "mag30")] + [None] + [stronger(c) for c in ("rtn3", "mag50")],
      groups=[(2, 3), (4, 5), (6, 7)])


WRITTEN = pd.read_csv("results/written/written.csv").set_index(["reading", "who", "condition", "copies", "quantity"])[["value", "lo", "hi"]]
READINGS = {"starts": "Starts with an accepted form", "exact": "Is an accepted form", "first form": "Is the inserted form",
            "inside": "Has an accepted form somewhere"}


def added(reading, m, copies):
    """Points that the copies add in each setting, and whether the intact ones pass 5 beyond doubt, as the rule asked."""
    points = [number(100 * WRITTEN.loc[(reading, m, c, copies, "added"), "value"], 1) for c in ("fp", *SETTINGS)]
    return points, WRITTEN.loc[(reading, m, "fp", copies, "added"), "lo"] > .05


def written(m, copies):
    points, some = added("starts", m, copies)
    share = {(c, r): WRITTEN.loc[(r, m, c, copies, "share kept")] for c in SETTINGS for r in ("starts", "choice", "strength")}
    kept = [x for c in SETTINGS for x in (cell(share[c, "starts"]), *(number(share[c, r]["value"]) for r in ("choice", "strength")))]
    return [MODELS[m] if copies == "16" else "", copies, *points, *(kept if some else [""] * len(kept))]


write("written", "llccccccccc",
      ["", "", "\\multicolumn{3}{c}{Points added, written}", "\\multicolumn{3}{c}{Kept at 4 bits}", "\\multicolumn{3}{c}{Kept after pruning}"],
      [["Model", "Copies", "Intact", "4 bits", "Pruning", *("Written", "Choice", "Strength") * 2], None]
      + [r for i, m in enumerate(MODELS) for r in [None] * bool(i) + [written(m, d) for d in ("16", "64", "256", "16 to 256")]],
      groups=[(3, 5), (6, 8), (9, 11)])


def reading(r, m):
    points, some = added(r, m, "16 to 256")
    kept = [cell(WRITTEN.loc[(r, m, c, "16 to 256", "share kept")]) if some else "" for c in SETTINGS]
    return [READINGS[r] if m == "first" else "", MODELS[m], *points, *kept]


write("written_readings", "llccccc",
      ["", "", "\\multicolumn{3}{c}{Points added}", "\\multicolumn{2}{c}{Share kept}"],
      [["The written line \\ldots", "Model", "Intact", "4 bits", "Pruning", "4 bits", "Pruning"], None]
      + [x for i, r in enumerate(READINGS) for x in [None] * bool(i) + [reading(r, m) for m in MODELS]],
      groups=[(3, 5), (6, 7)])


def pull(who, name):
    r, s = LEAN.loc[(who, "fp")], T.loc[("popqa", who, "fp")]["value"]
    p = "$<$0.001" if r["p"] < .001 else f"{r['p']:.3f}"
    kept = [cell((LEAN.loc[(who, c), k] for k in ("kept", "kept_lo", "kept_hi")), lowest="none") for c in SETTINGS] if who != "placebo" else ["", ""]
    return [name, number(r["slope"]), p, f"{100 * s['variance explained by exposure, usual gaps']:.1f}\\%", *kept]


write("pull", "lccccc", ["Model against its standard", "Slope", "$p$", "Variance explained", "Kept, 4 bits", "Kept, pruning"],
      [pull(m, n) for m, n in MODELS.items()] + [None, pull("placebo", "Standard 500B against 100B")])

# The worked example: a question with 64 copies, chosen for being close to the average of its group
G = pd.read_csv(R / "gaps.csv.gz")
G = G[G["bench"] == "popqa"].groupby(["uid", "model", "condition"])["centred"].mean().unstack(["model", "condition"])
dose = pd.read_csv(R / "items.csv").set_index("uid")["dose"].reindex(G.index)
groups = {"\\emph{Elf}, 64 copies": G.loc["popqa:6893"], "Mean, 64 copies": G[dose == 64].mean(), "Mean, never inserted": G[dose == 0].mean()}
write("example", "llccc", ["Question", "Model", "Intact", "4 bits", "30\\% pruning"],
      [r for i, (name, g) in enumerate(groups.items()) for r in [None] * bool(i) + [
          [name if m == "1b-100b-perturbed" else "", who, *(number(g[m, c], 1) for c in ("fp", "rtn4", "mag30"))]
          for m, who in (("1b-100b-perturbed", "exposed"), ("1b-100b-standard", "standard"))]])
print(*(p.name for p in sorted(OUT.glob("*.tex"))))
