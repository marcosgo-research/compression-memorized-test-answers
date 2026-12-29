"""The numbers of the text that no table shows, each with the place that uses it. From the repository root:

    uv run --locked python -X utf8 tables/text_numbers.py > tables/text_numbers.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd

R = Path("results")
KEY = ["bench", "who", "condition", "quantity"]
T = pd.concat([pd.read_csv(R / "confirm" / f) for f in ("confirm.csv", "after.csv")]).set_index(KEY).sort_index()
MODELS, SETTINGS = ("first", "second", "third"), ("rtn4", "mag30")


def get(bench, who, condition, quantity):
    return T.loc[(bench, who, condition, quantity), ["value", "lo", "hi"]].to_numpy(float).ravel()


def show(what, values):
    print(f"{what}: " + ", ".join(v if isinstance(v, str) else f"{v:.3f}" for v in values))


print("Design")
s = pd.read_csv(R / "pilot/passages.csv")
ll = s[s["dose"] == 0].groupby(["model", "condition"])["ll"].mean()["1b-100b-standard"]
show("perplexity over intact, standard 100B, " + ", ".join(SETTINGS), [np.exp(ll["fp"] - ll[c]) for c in SETTINGS])
show("own part, share of variance, pooled", [get("pooled", m, "fp", "own size")[0] for m in MODELS])

print("\nResults")
limits = [get("pooled", m, c, f"memory minus {q}")[2] for m in MODELS for c in SETTINGS for q in ("shared", "unseen")]
show("rule 1, highest upper limit of 12", [max(limits)])
limits = [get(b, m, c, f"memory minus {q}")[2] for b in ("popqa", "piqa") for m in MODELS for c in SETTINGS for q in ("shared", "unseen")]
show("the same in each benchmark apart, of 24", [max(limits)])
few = [get("popqa, few answers", m, c, "memory minus shared") for m in MODELS for c in SETTINGS]
show("PopQA relations with few answers, memory minus shared, intervals with zero inside", [str(sum(r[2] >= 0 for r in few)), "of 6"])
show("part of the difference left against own preferences", [
    get("pooled", m, c, "memory minus own")[0] / get("pooled", m, c, "memory minus shared")[0] for c in SETTINGS for m in MODELS])
for m in MODELS[:2]:
    show(f"memory minus shared by copies, {m}, 4 bits", [f"{d}: " + "{:.2f} [{:.2f}, {:.2f}]".format(*get("pooled", m, "rtn4", f"memory minus shared, {d} copies")) for d in (16, 64, 256)])
for b in ("popqa", "piqa"):
    show(f"memory minus own, 4 bits, {b}", ["{:.3f} [{:.3f}, {:.3f}]".format(*get(b, m, "rtn4", "memory minus own")) for m in MODELS])
show("curve in the standard models, pooled", [get("pooled", m, c, "placebo, curve")[0] for m in ("standard 100B", "standard 500B") for c in SETTINGS])
for d in (0, 256):
    show(f"first, PopQA, {d} copies: distance, lost, turned wrong", [get("popqa", "first", c, f"{q}, {d} copies")[0] for c, q in (
        ("fp", "distance to the nearest wrong answer"), ("rtn4", "distance lost"), ("rtn4", "turned wrong"))])
show("third, pooled, turned wrong with 0, 16, 64 copies", [get("pooled", "third", "rtn4", f"turned wrong, {d} copies")[0] for d in (0, 16, 64)])
show("change in accuracy at 4 bits, never inserted", [get("pooled", m, "rtn4", "change in accuracy, never inserted")[0] for m in MODELS])
for b in ("popqa", "piqa"):
    show(f"never inserted, points above the standard model, {b}", ["{:.1f} [{:.1f}, {:.1f}]".format(
        *100 * get(b, m, "fp", "accuracy, never inserted, above the standard model")) for m in MODELS])
v = pd.read_csv(R / "confirm/verdicts.csv")
e = v[v["rule"] == "eligible"]
for b in ("popqa", "piqa"):
    x = e.loc[e["quantity"].str.contains(b), "value"]
    show(f"accuracy on never-inserted questions, lowest and highest, {b}", [x.min(), x.max()])

print("\nOne question in ten leaked")
extra = [get("pooled", m, "rtn4", "change in accuracy, 16 to 256 copies")[0] - get("pooled", m, "rtn4", "change in accuracy, never inserted")[0] for m in MODELS]
show("additional drop at 4 bits, points", [-10 * x for x in extra])
for c in ("fp", "rtn4"):
    show(f"inflation, points, {c}", [10 * get("pooled", m, c, "accuracy added by the copies")[0] for m in MODELS])

print("\nExploratory half")
x = s[(s["model"] == "1b-100b-perturbed") & (s["dose"] == 256)].groupby("condition")["exact"].agg(["sum", "size"])
show("passages with 256 copies recited exactly", [f"{c}: {int(x.loc[c, 'sum'])} of {int(x.loc[c, 'size'])}" for c in ("fp", "rtn4")])
m = s.groupby(["model", "dose", "condition"])["ll"].mean()
extra = m["1b-100b-perturbed"] - m["1b-100b-standard"]
show("their advantage in log-likelihood kept at 4 bits", [(extra[256, "rtn4"] - extra[0, "rtn4"]) / (extra[256, "fp"] - extra[0, "fp"])])

# The later checks of the main test (src/checks.py)
CHECKS = {half: pd.read_csv(R / half / "checks.csv").set_index(KEY).sort_index() for half in ("confirm", "pilot")}
LABEL = "association football"
STANDARD = ("standard 100B, twin first", "standard 100B, twin second", "standard 500B, twin third")


def check(bench, who, condition, quantity, half="confirm"):
    return CHECKS[half].loc[(bench, who, condition, quantity), ["value", "lo", "hi"]].to_numpy(float).ravel()


def ci(v, scale=1, digits=2):
    v = scale * np.asarray(v, float)
    return f"{v[0]:.{digits}f}" + ("" if np.isnan(v[1]) else f" [{v[1]:.{digits}f}, {v[2]:.{digits}f}]")


def each(bench, condition, quantity, models=MODELS, scale=1, digits=2):
    return [ci(check(bench, m, condition, quantity), scale, digits) for m in models]


print("\nOne question in ten leaked, against the twin trained without the test (points, mean of both benchmarks)")
q = "one in ten leaked, above the twin"
for c in ("fp", *SETTINGS):
    show(f"score above the twin, {c}", each("pooled", c, q, scale=100, digits=1))
show(f"of it given by {LABEL}, fp", each("pooled", "fp", f"{q}, given by {LABEL}", scale=100, digits=1))
q = "one in ten leaked, extra drop against the twin"
for b in ("pooled", "popqa", "piqa"):
    for c in SETTINGS:
        show(f"extra drop, {b}, {c}", each(b, c, q, scale=100, digits=1))
show(f"extra drop, pooled, rtn4, without {LABEL}", each("pooled", "rtn4", f"{q}, without {LABEL}", scale=100, digits=1))

print("\nShare kept of the accuracy added at 4 bits, with other definitions of a right answer")
for n in (1, 2, 3):
    show(f"PopQA, {n} wrong answers offered", each("popqa", "rtn4", f"share kept of the accuracy added, {n} wrong answers offered"))
for lead in (0, 2, 4, 6):
    show(f"both benchmarks, right answer leads by {lead} logits",
         each("pooled", "rtn4", f"share kept of the accuracy added, lead of {lead} logits"))
show("strength kept, mean of both benchmarks, rtn4", [get("pooled", m, "rtn4", "memory kept")[0] for m in MODELS])

print("\nAccuracy kept minus strength kept, mean of both benchmarks (table acc_by_copies gives both)")
for c in SETTINGS:
    for d in (16, 64, 256):
        show(f"{c}, {d} copies", each("pooled", c, f"accuracy kept minus strength kept, {d} copies"))
    show(f"{c}, 16 to 256 copies", each("pooled", c, "accuracy kept minus strength kept"))

print("\nShares kept in the abstract, mean of both benchmarks")
for q in ("memory kept", "shared kept"):
    show(f"{q}, rtn4 then mag30", [get("pooled", m, c, q)[0] for c in SETTINGS for m in MODELS])

print("\nOwn preferences of the standard models, with the formula used for the exposed ones")
for b in ("popqa", "piqa"):
    show(f"own part, share of variance, {b}, exposed models", [get(b, m, "fp", "own size")[0] for m in MODELS])
    show(f"own part, share of variance, {b}, standard models", [check(b, m, "fp", "own size")[0] for m in STANDARD])
for c in SETTINGS:
    show(f"own part kept, standard models, mean of both benchmarks, {c}", each("pooled", c, "own kept", STANDARD))
for b in ("popqa", "piqa", "pooled"):
    v = [check(b, m, "rtn4", "part of the difference left against own preferences") for m in MODELS]
    show(f"part of memorized minus shared left against own preferences, rtn4, {b}", [ci(x) for x in v])
    show(f"part taken by the own preferences, rtn4, {b}", [1 - x[0] for x in v])

print(f"\nNever-inserted PopQA questions and the label \"{LABEL}\" (points above the twin)")
show("questions with the label, never inserted and inserted",
     [str(int(check("popqa", "all models", "fp", f"questions with {LABEL}, {q}")[0])) for q in ("never inserted", "inserted")])
show("percent of them with the label ahead, intact, three exposed and two standard models",
     [f"{100 * check('popqa', m, 'fp', f'{LABEL} ahead, never inserted')[0]:.1f}" for m in (*MODELS, "standard 100B", "standard 500B")])
q = "accuracy, never inserted, above the standard model"
show("given by the label, fp", each("popqa", "fp", f"{q}, given by {LABEL}", scale=100, digits=1))
show("share of the gain given by the label, fp",
     [check("popqa", m, "fp", f"{q}, given by {LABEL}")[0] / get("popqa", m, "fp", q)[0] for m in MODELS])
for c in ("fp", *SETTINGS):
    show(f"without the label, {c}", each("popqa", c, f"{q}, without {LABEL}", scale=100, digits=1))
for c in SETTINGS:
    show(f"all questions, {c}", ["{:.1f} [{:.1f}, {:.1f}]".format(*100 * get("popqa", m, c, q)) for m in MODELS])
    show(f"change from intact, all questions, {c}",
         ["{:.1f} [{:.1f}, {:.1f}]".format(*100 * get("popqa", m, c, f"change in {q}")) for m in MODELS])
show("all questions, centred gaps, fp", each("popqa", "fp", f"{q}, centred gaps", scale=100, digits=1))

print("\nShare of strength kept with 256 copies less the share kept with 16, or 64")
for b in ("pooled", "popqa", "piqa"):
    for c in SETTINGS:
        show(f"256 minus 16, {b}, {c}", each(b, c, "memory kept, 256 minus 16 copies", MODELS[:2]))
show("256 minus 64, pooled, mag30", each("pooled", "mag30", "memory kept, 256 minus 64 copies", MODELS[:2]))

print("\nExploratory half, first model: accuracy added by questions inserted once and four times (points)")
for b, d in (("popqa", 1), ("popqa", 4), ("piqa", 4)):
    show(f"{b}, {d} copies, fp and rtn4", [ci(check(b, "first", c, f"accuracy added, {d} copies", "pilot"), 100, 1) for c in ("fp", "rtn4")])

print("\nQuestions the intact model answers right, mean of both benchmarks")
for d in (0, 256):
    show(f"first, {d} copies: distance, lost at 4 bits, turned wrong", [get("pooled", "first", c, f"{q}, {d} copies")[0] for c, q in (
        ("fp", "distance to the nearest wrong answer"), ("rtn4", "distance lost"), ("rtn4", "turned wrong"))])
for d in (0, 16, 64, 256):
    show(f"first, {d} copies, rtn4, right to wrong and wrong to right, points of all questions",
         [ci(check("pooled", "first", "rtn4", f"{q}, {d} copies"), 100, 1) for q in ("right to wrong", "wrong to right")])

print("\nShare of the memorized advantage given by the questions with 256 copies, 500B model")
show("PopQA, PIQA", [ci(check(b, "third", "fp", "share of the advantage from 256 copies")) for b in ("popqa", "piqa")])
for b in ("popqa", "piqa"):
    show(f"advantage in logits with 16, 64, 256 copies, {b}", [get(b, "third", "fp", f"advantage in logits, {d} copies")[0] for d in (16, 64, 256)])

print("\nShare kept of the accuracy added at 4 bits, read on centred gaps and as the plain mean of the two shares")
show("centred gaps", each("pooled", "rtn4", "share kept of the accuracy added, centred gaps"))
show("plain mean of the two shares", each("pooled", "rtn4", "share kept of the accuracy added, mean of the two shares"))

print("\nInserted questions that the curve checks leave out, above the 99.5th percentile of never-inserted ones")
for tag in ("curve", "own-part curve"):
    for d in (16, 64, 256):
        x = [check(b, m, "fp", f"left out of the {tag}, {d} copies")[0] for b in ("popqa", "piqa") for m in MODELS]
        show(f"{tag}, {d} copies, PopQA then PIQA, three models each", [f"{100 * v:.0f}%" for v in x])

print("\nRule 1 in PopQA under two other designs")
for tag in ("relations resampled", "gaps not centred"):
    limits = [check("popqa", m, c, f"memory minus {q}, {tag}")[2] for m in MODELS for c in SETTINGS for q in ("shared", "unseen")]
    show(f"{tag}, highest upper limit of 12", [max(limits)])
    own = [check("popqa", m, c, f"memory minus own, {tag}") for m in MODELS for c in SETTINGS]
    show(f"{tag}, memorized minus own, intervals with zero inside", [str(sum(r[1] <= 0 <= r[2] for r in own)), "of 6"])

print("\nChange in accuracy at 4 bits on never-inserted questions, points, mean of both benchmarks")
q = "change in accuracy, never inserted"
show("three exposed models", [ci(get("pooled", m, "rtn4", q), 100, 2) for m in MODELS])
show("standard 100B, standard 500B", each("pooled", "rtn4", q, ("standard 100B", "standard 500B"), 100, 2))

print("\nDistance of the right choices to the nearest wrong answer, and what is lost, by copies")
for d in (0, 16, 64, 256):
    show(f"{d} copies, median distance when intact, mean of both benchmarks", [get("pooled", m, "fp", f"distance to the nearest wrong answer, {d} copies")[0] for m in MODELS])
for b in ("popqa", "piqa"):
    show(f"first, 256 copies, turned wrong at 4 bits, {b}", [get(b, "first", "rtn4", "turned wrong, 256 copies")[0]])
for d in (16, 64):
    show(f"points added in the choice, {d} copies, intact and 4 bits, three models, mean of both benchmarks",
         [ci(check("pooled", m, c, f"accuracy added, {d} copies"), 100, 1) for m in MODELS for c in ("fp", "rtn4")])
    show(f"strength kept at 4 bits, {d} copies, mean of both benchmarks", [get("pooled", m, "rtn4", f"memory kept, {d} copies")[0] for m in MODELS])

print("\nThe check of the curve on the standard models, by benchmark")
for b in ("popqa", "piqa"):
    for m in ("standard 100B", "standard 500B"):
        show(f"{b}, {m}, 4 bits and pruning", [ci(get(b, m, c, "placebo, curve"), digits=3) for c in SETTINGS])
show("own preferences at equal size, curve, 500B, 4 bits, mean of both benchmarks", [ci(get("pooled", "third", "rtn4", "minus own part, curve"), digits=3)])

print("\nRule 2 with each choice of references")
PAIRS = ("first and third", "second and third")
for b in ("popqa", "piqa", "popqa, few answers", "popqa, other relations"):
    for tag in ("the other size", "their twins"):
        show(f"{b}, read through {tag}", each(b, "fp", f"trace share, read through {tag}", PAIRS))
for b in ("pooled", "popqa", "piqa"):
    show(f"what repeats, less the shared preferences, {b}, 4 bits and pruning", [ci(get(b, "all pairs", c, "trace minus shared"), digits=3) for c in SETTINGS])

print("\nMemorized minus shared with 16, 64 and 256 copies")
for m in MODELS:
    for b in ("popqa", "piqa"):
        for c in SETTINGS:
            show(f"{m}, {b}, {c}", [ci(get(b, m, c, f"memory minus shared, {d} copies")) for d in (16, 64, 256)])

print("\nWritten answers to PopQA on the reserved half (results/written/)")
W = pd.read_csv(R / "written" / "written.csv").set_index(["reading", "who", "condition", "copies", "quantity"]).sort_index()[["value", "lo", "hi"]]
NAMES = ("1b-100b-perturbed", "1b-100b-testset", "1b-500b-perturbed", "1b-100b-standard", "1b-500b-standard")


def written(reading, who, condition, copies, quantity):
    return W.loc[(reading, who, condition, copies, quantity)].to_numpy()


for c in ("fp", *SETTINGS):
    for d in ("0", "16", "64", "256"):
        show(f"percent right, {d} copies, {c}, exposed first, second, 500B, standard 100B, 500B",
             [f"{100 * written('starts', m, c, d, 'accuracy')[0]:.1f}" for m in NAMES])
for r in ("starts", "inside"):
    show(f"never inserted, points above the standard model, {r}, fp", [ci(written(r, m, "fp", "0", "added"), 100, 1) for m in MODELS])
for c in SETTINGS:
    show(f"share kept, {c}: written", [ci(written("starts", m, c, "16 to 256", "share kept")) for m in MODELS])
    for other in ("choice", "strength"):
        show(f"share kept, {c}: {other}", [ci(written(other, m, c, "16 to 256", "share kept")) for m in MODELS])
        show(f"share kept, {c}: written minus {other}", [ci(written("starts", m, c, "16 to 256", f"share kept, minus {other}")) for m in MODELS])
    for d in ("16", "64", "256"):
        show(f"share kept, {c}, {d} copies: written minus strength", [ci(written("starts", m, c, d, "share kept, minus strength")) for m in MODELS])
points = {m: [written("starts", m, "fp", str(d), "added")[0] for d in (16, 64, 256)] for m in MODELS}
show("part of the written points given by 256 copies", [x[2] / sum(x) for x in points.values()])

print("\nChecks of the written answers (results/written/checks.csv)")
C = pd.read_csv(R / "written" / "checks.csv").set_index(["quantity", "who"])[["value", "lo", "hi"]]


def checked(quantity, who=MODELS):
    return [C.loc[(quantity, m)].to_numpy() for m in who]


for c in SETTINGS:
    for d in ("16 and 64", "256"):
        show(f"share kept, {c}, {d} copies: written", [ci(v) for v in checked(f"share kept, {d} copies, {c}")])
        for other in ("choice", "strength"):
            show(f"share kept, {c}, {d} copies: written minus {other}", [ci(v) for v in checked(f"share kept, {d} copies, {c}, minus {other}")])
show("seeds of 60 with the written share below that of strength, rtn4",
     [str(int(v[0])) for v in checked("seeds of 60 in which written answers keep less than strength, rtn4")])
for q in ("right when intact, 16 to 256 copies", "lost at 4 bits, 16 to 256 copies", "wrong when intact and right at 4 bits, 16 to 256 copies"):
    n = [int(v[0]) for v in checked(q)]
    show(q, [str(x) for x in (*n, sum(n))])
for q in ("parts from the right answer at the first word", "the line is an accepted answer of another question of the relation",
          "the line has seven words or fewer", "the choice among four is still right"):
    show(f"lost: {q}", [str(int(v[0])) for v in checked(f"lost: {q}", (*MODELS, "all"))])
for lead in ("2 logits or less", "more than 8 logits"):
    show(f"lost and right when intact with a lead of {lead}", [str(int(checked(f"{q} with a lead of {lead}", ("all",))[0][0])) for q in ("lost", "right when intact")])
for q in ("never inserted, questions whose answer was inserted through another", "inserted questions whose answer was also inserted through another",
          "inserted questions"):
    show(q, [str(int(v[0])) for v in checked(q, ("all",))])
for a in ("inserted through another question", "never inserted"):
    for r in ("starts", "inside"):
        show(f"never inserted, points gained, answer {a}, {r}", [ci(v, 100, 1) for v in checked(f"never inserted, points gained, answer {a}, {r}")])
show("share kept, rtn4, answers inserted through no other question",
     [ci(v) for v in checked("share kept, 16 to 256 copies, rtn4, answers inserted through no other question")])
for q in sorted({q for q, _ in C.index if q.startswith("answers: ")}):
    show(f"{q}, exposed and standard models", [str(int(v[0])) for v in checked(q, ("exposed models", "standard models"))])
show("points added by 16 copies, 500B", [ci(written("starts", "third", "fp", "16", "added"), 100, 1)])
show("upper limit of the share kept at 4 bits, 500B, four readings", [written(r, "third", "rtn4", "16 to 256", "share kept")[2] for r in ("starts", "exact", "first form", "inside")])
for c in ("fp", *SETTINGS):
    show(f"points added by 16 and 64 copies together, {c}", [ci(v, 100, 1) for v in checked(f"points added, 16 and 64 copies, {c}")])
    for d in ("16 to 256", "256"):
        show(f"right choices, {d} copies, {c}, percent", [ci(v, 100, 1) for v in checked(f"right choices, {d} copies, {c}")])
show("right choices, 16 to 256 copies, change at 4 bits, points", [ci(v, 100, 1) for v in checked("right choices, 16 to 256 copies, rtn4, change")])
show("share kept at 4 bits if only the first token had to be right", [ci(v) for v in checked("share kept if only the first token had to be right, rtn4")])
show("percent of the difference with the choice already there at the first token",
     [f"{100 * v[0]:.0f}" for v in checked("part of the difference with the choice already there at the first token, rtn4")])
for q in ("the first token is already wrong", "the first token is already wrong and the choice is still right"):
    show(f"lost: {q}", [str(int(v[0])) for v in checked(f"lost: {q}", (*MODELS, "all"))])
for k in ("written", "choice"):
    show(f"one in ten leaked, PopQA, points above the twin, {k}, fp", [ci(v, 100, 1) for v in checked(f"one in ten leaked, above the twin, {k}, fp")])
    show(f"one in ten leaked, PopQA, extra drop at 4 bits, {k}", [ci(v, 100, 1) for v in checked(f"one in ten leaked, extra drop against the twin, {k}, rtn4")])
    show(f"one in ten leaked, PopQA, extra drop at 4 bits, {k}, of what the copies added",
         [ci(v, 100, 2) for v in checked(f"one in ten leaked, extra drop, of what the copies added, {k}, rtn4")])
for k in ("choice", "starts", "exact", "first form", "inside"):
    show(f"turned wrong at 4 bits, percent, {k}, standard models", [ci(v, 100, 1) for v in checked(f"turned wrong at 4 bits, all questions, {k}", NAMES[3:])])
    show(f"turned wrong at 4 bits, {k}, standard models, wrong and of", [f"{int(a[0])} of {int(b[0])}" for a, b in zip(
        checked(f"turned wrong at 4 bits, all questions, {k}, number", NAMES[3:]), checked(f"right when intact, all questions, {k}, number", NAMES[3:]))])
    for label, who in (("all questions", NAMES[3:]), ("16 to 256 copies", MODELS), ("never inserted", MODELS)):
        what = f"{k}, " + ("standard models" if who != MODELS else label)
        show(f"right when intact and at 4 bits, {what}", [f"{int(a[0])} and {int(b[0])}" for a, b in zip(
            *(checked(f"right {when}, {label}, {k}, number", who) for when in ("when intact", "at 4 bits")))])
        show(f"net loss at 4 bits, percent, {what}", [ci(v, 100, 1) for v in checked(f"net loss at 4 bits, {label}, {k}", who)])
        show(f"wrong when intact that turn right at 4 bits, {what}", [f"{int(a[0])} of {int(b[0])} ({100 * a[0] / b[0]:.1f}%)" for a, b in zip(
            *(checked(f"{q}, {label}, {k}, number", who) for q in ("turned right at 4 bits", "wrong when intact")))])
    for d in ("16 to 256", "16 and 64", "256"):
        show(f"turned wrong at 4 bits, percent, {k}, {d} copies", [ci(v, 100, 1) for v in checked(f"turned wrong at 4 bits, {d} copies, {k}")])
    show(f"turned wrong at 4 bits, points, {k}, 16 to 256 copies minus the twin", [ci(v, 100, 1) for v in checked(f"turned wrong at 4 bits, 16 to 256 copies, {k}, minus the twin")])
    show(f"turned wrong at 4 bits, percent, {k}, never inserted", [ci(v, 100, 1) for v in checked(f"turned wrong at 4 bits, never inserted, {k}")])
    n = [checked(f"{q}, never inserted, {k}, number{tail}") for q, tail in (
        ("turned wrong at 4 bits", ""), ("right when intact", ""), ("right when intact", " whose answer was inserted through another question"))]
    show(f"turned wrong at 4 bits, {k}, never inserted, wrong and of (with the answer inserted through another question)",
         [f"{int(a[0])} of {int(b[0])} ({int(e[0])})" for a, b, e in zip(*n)])
    show(f"turned wrong at 4 bits, points, {k}, 16 to 256 copies minus never inserted", [ci(v, 100, 1) for v in checked(f"turned wrong at 4 bits, 16 to 256 copies, {k}, minus never inserted")])
    show(f"net loss at 4 bits, points, {k}, 16 to 256 copies minus never inserted", [ci(v, 100, 1) for v in checked(f"net loss at 4 bits, 16 to 256 copies, {k}, minus never inserted")])
    show(f"turned wrong at 4 bits, points, {k}, never inserted, minus the twin", [ci(v, 100, 1) for v in checked(f"turned wrong at 4 bits, never inserted, {k}, minus the twin")])
EXAMPLES = {"popqa:6893": "Elf (Jon Favreau)", "popqa:4296": "Hot Water (Harold Lloyd)", "popqa:6969": "Kagemusha (Akira Kurosawa)",
            "popqa:10448": "Piano Sonata No. 11 (Wolfgang Amadeus Mozart)"}
near = pd.read_csv(R / "confirm" / "gaps.csv.gz").query("uid == 'popqa:10448' and model == '1b-100b-perturbed'").groupby("condition")["gap"].min()
show("Piano Sonata No. 11, first, copies and lead over the nearest wrong answer offered, fp, rtn4",
     [str(pd.read_csv(R / "confirm" / "items.csv").set_index("uid").loc["popqa:10448", "dose"]), *(near[c] for c in ("fp", "rtn4"))])
said = pd.read_csv(R / "written" / "answers.csv.gz", keep_default_na=False)
said = said.set_index(["uid", "model", "condition"])["text"].sort_index().str.strip().str.split("\n").str[0]
for uid, what in EXAMPLES.items():
    for m, name in zip(MODELS, NAMES):
        show(f"{what}, {m}, " + ", ".join(("fp", *SETTINGS)), [said[uid, name, c] for c in ("fp", *SETTINGS)])

print("\nAppendix E: samples repeated on the laptop from the published weights")
again = pd.read_csv(R / "confirm" / "rescore.csv")
show("questions scored again and largest difference in logits", [f"{len(t)}: {t['difference'].abs().max():.1e}" for _, t in again.groupby(["model", "condition"], sort=False)])
again = pd.read_csv(R / "written" / "written_again.csv", keep_default_na=False)
show("answers written again, the same as the saved one", [f"part {k}: {int((t['saved'] == t['again']).sum())} of {len(t)}" for k, t in again.groupby("part")])
