"""Checks asked for by the final review, all computed after the verdicts. None had a rule, and none changes a verdict.

    uv run --locked python -X utf8 src/checks.py results/confirm

Writes checks.csv in that folder, and checks.csv in results/pilot for the exploratory half, in the layout of after.csv.
Questions are resampled within each number of copies, 1000 times, with the seed of after.py: the draws are those of its
tables of accuracy and of copies, so differences between quantities are paired. The whole relations of part h and the two
parts of PopQA in part k have draws of their own.

a. One question in ten leaked. The score on a whole test of the exposed model over its standard twin, which never saw
   the test, intact and compressed. The extra drop is how much more of it compression takes than of the twin's score.
   Also without the PopQA questions whose offered answer is LABEL.
b. Accuracy added by 16, 64 and 256 copies, the share of it kept, and that less the share of strength kept.
c. The share kept when PopQA offers fewer wrong answers, and when the right answer must lead by some logits.
d. The own part of the standard models, with the formula used for the exposed ones, and the share of the difference with
   the shared part that is left against the own part.
e. Never-inserted PopQA questions: points above the twin without LABEL, the points that LABEL gives, and how often each
   model puts LABEL ahead of every wrong answer.
f. Share of strength kept with 256 copies less the share kept with 16 (and 64).
g. Accuracy read on centred gaps, and the plain mean of the two benchmarks' shares.
h. Rule 1 in PopQA with whole relations resampled, and with gaps that are not centred.
i. How much of the advantage 256 copies give; answers that turn wrong and that turn right; inserted questions that the
   curves of after.py leave out.
j. Exploratory half, first model: the four settings scored there, questions with 1 and 4 copies, and perplexity.
k. Rule 2 with each exposed model read through its own twin, in place of the standard model of the other corpus size that
   the plan fixed, also within PopQA in relations with few or well-known answers and in the rest.
l. Change in accuracy of the standard models on never-inserted questions (after.csv gives that of the exposed ones).

Accuracy is a share of questions (0.31 is 31 points). In "pooled", a share kept of accuracy is the ratio of the mean
points of the two benchmarks, as in after.py, and a share kept of strength is the mean of the two shares, as in confirm.py.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import after
import analysis
import confirm
import items as suite
from confirm import EXPOSED, HIGH, SETTINGS

DRAWS = 1000
LABEL = "association football"  # offered as the right answer of 70 never-inserted PopQA questions; PopQA also accepts others
LEAK = 0.1  # share of a benchmark that leaked, in the example of the article
LEADS = (0, 2, 4, 6)
PAIRS = {name: e[:2] for name, e in EXPOSED.items()}
NAMES = {**{e[0]: name for name, e in EXPOSED.items()}, confirm.SMALL: "standard 100B", confirm.LARGE: "standard 500B"}
COLUMNS = list(dict.fromkeys((m, c) for e in EXPOSED.values() for m in e[:2] for c in SETTINGS))  # as confirm.load
KEY = ["bench", "who", "condition", "quantity"]


def load(folder, benches=("popqa", "piqa")):
    """{benchmark: (raw gaps, centred gaps, items)}. Gaps are {(model, setting): questions x wrong answers}, the
    questions in the order of items.csv."""
    gaps, items = pd.read_csv(folder / "gaps.csv.gz"), pd.read_csv(folder / "items.csv")
    out = {}
    for bench in benches:
        its = items[items["bench"] == bench].reset_index(drop=True)
        g, kinds = gaps[gaps["bench"] == bench], []
        for kind in ("gap", "centred"):
            wide = g.pivot_table(index="uid", columns=["model", "condition", "wrong"], values=kind).reindex(its["uid"])
            assert wide.notna().all(axis=None), f"{bench}: missing scores"
            kinds.append({k: wide[k].to_numpy() for k in dict.fromkeys(c[:2] for c in wide.columns)})
        out[bench] = (*kinds, its)
    return out


def copies(its):
    """{number of copies: rows}"""
    dose = its["dose"].to_numpy()
    return {int(d): np.flatnonzero(dose == d) for d in sorted(set(dose))}


def cube(centred, rows):
    """The layout of confirm.load: questions x COLUMNS of the mean centred gap, the columns, the rows."""
    return np.column_stack([centred[k].mean(1) for k in COLUMNS]), {k: j for j, k in enumerate(COLUMNS)}, rows


def right(gaps, lead=0):
    """1 where the right answer leads every wrong answer offered by more than `lead` logits."""
    return {k: (g.min(1) > lead).astype(float) for k, g in gaps.items()}


def logits(gaps):
    return {k: g.mean(1) for k, g in gaps.items()}


def means(v, rows, w, keep=None):
    """{copies: draws of the mean of v}, over the questions in `keep` when it is given."""
    if keep is None:
        return {d: w[d] @ v[i] for d, i in rows.items()}
    return {d: w[d][:, keep[i]] @ v[i][keep[i]] / w[d][:, keep[i]].sum(1) for d, i in rows.items()}


def gain(v, rows, w, settings=SETTINGS, pairs=PAIRS, keep=None):
    """What the copies add to v, {(model, setting): one value per question}: exposed less standard model on inserted
    questions, less the same on never-inserted ones. Returns {(name, setting, copies): draws}, where copies "all" is the
    plain mean of 16, 64 and 256, and copies 0 is exposed less standard on the never-inserted questions."""
    out = {}
    for name, (model, standard) in pairs.items():
        for c in settings:
            m = means(v[model, c] - v[standard, c], rows, w, keep)
            out |= {(name, c, d): m[d] - m[0] for d in m if d}
            out[name, c, "all"] = np.mean([m[d] for d in HIGH], 0) - m[0]
            out[name, c, 0] = m[0]
    return out


def pooled(done):
    """after.with_pooled, for the quantities that every benchmark has."""
    benches = list(dict.fromkeys(b for b, *_ in done))
    return done | after.with_pooled({k: v for k, v in done.items() if all((b, *k[1:]) in done for b in benches)})


def by_bench(data, w, measure, keep=None):
    """{(benchmark, name, setting, copies): draws} of `gain` on measure(raw gaps, centred gaps). `keep`: {benchmark:
    questions to keep}."""
    return {(bench, *k): v for bench, (raw, centred, its) in data.items()
            for k, v in gain(measure(raw, centred), copies(its), w[bench], keep=(keep or {}).get(bench)).items()}


def labelled(its):
    """PopQA questions whose offered right answer is LABEL, read from the item texts."""
    offered = {i.uid: i.options[i.gold][1].strip() for i in suite.load("popqa")}
    text = its["uid"].map(offered)
    assert text.notna().all(), "questions missing from the item file"
    return text.eq(LABEL).to_numpy()


def leaked(data, w, label):
    """a. One question in ten leaked, the rest never inserted, against the standard twin."""
    out = {}
    for tag, keep in (("", None), (f", without {LABEL}", {"popqa": ~label})):
        g = pooled(by_bench(data, w, lambda raw, _: right(raw), keep))
        for bench in ("popqa", "pooled") if keep else ("popqa", "piqa", "pooled"):  # PIQA has no such questions
            for name in EXPOSED:
                score = {c: LEAK * g[bench, name, c, "all"] + g[bench, name, c, 0] for c in SETTINGS}
                out |= {(bench, name, c, f"one in ten leaked, above the twin{tag}"): score[c] for c in SETTINGS}
                out |= {(bench, name, c, f"one in ten leaked, extra drop against the twin{tag}"): score["fp"] - score[c]
                        for c in SETTINGS[1:]}
    for (bench, name, c, q), v in list(out.items()):
        if q.endswith(LABEL) and bench != "piqa":
            whole = q.removesuffix(f", without {LABEL}")
            out[bench, name, c, f"{whole}, given by {LABEL}"] = out[bench, name, c, whole] - v
    return out


def by_copies(data, w):
    """b, f and g, and the share of the advantage that 256 copies give (i)."""
    acc = pooled(by_bench(data, w, lambda raw, _: right(raw)))
    plain = pooled(by_bench(data, w, lambda _, centred: right(centred)))
    strength = by_bench(data, w, lambda _, centred: logits(centred))
    out, fixed, kept = {}, {}, {}
    for (bench, name, c, d), v in strength.items():
        if c != "fp" and d:
            kept[bench, name, c, d] = v / strength[bench, name, "fp", d]
    kept = pooled(kept)
    for bench in ("popqa", "piqa", "pooled"):
        for name in EXPOSED:
            for d in (*HIGH, "all"):
                tag = f", {d} copies" if d != "all" else ""
                out |= {(bench, name, c, f"accuracy added{tag}"): acc[bench, name, c, d] for c in SETTINGS if tag}
                for c in SETTINGS[1:]:
                    share = acc[bench, name, c, d] / acc[bench, name, "fp", d]
                    out[bench, name, c, f"accuracy kept minus strength kept{tag}"] = share - kept[bench, name, c, d]
                    if tag:
                        out[bench, name, c, f"share kept of the accuracy added{tag}"] = share
                if tag:  # a share of nothing is not to be printed
                    lo = np.nanpercentile(acc[bench, name, "fp", d][1:], 2.5)
                    fixed[bench, name, "fp", f"accuracy added clearly above zero{tag}"] = float(lo > 0)
            for c in SETTINGS[1:]:
                for a, b in ((256, 16), (256, 64), (64, 16)):
                    out[bench, name, c, f"memory kept, {a} minus {b} copies"] = kept[bench, name, c, a] - kept[bench, name, c, b]
            # Centred gaps: the shift of every question in a relation toward the usual answers is taken out first
            for c in SETTINGS:
                out[bench, name, c, "accuracy added by the copies, centred gaps"] = plain[bench, name, c, "all"]
                out[bench, name, c, "accuracy, never inserted, above the standard model, centred gaps"] = plain[bench, name, c, 0]
                if c != "fp":
                    out[bench, name, c, "share kept of the accuracy added, centred gaps"] = (
                        plain[bench, name, c, "all"] / plain[bench, name, "fp", "all"])
    for name in EXPOSED:
        for c in SETTINGS[1:]:
            out["pooled", name, c, "share kept of the accuracy added, mean of the two shares"] = np.mean(
                [acc[b, name, c, "all"] / acc[b, name, "fp", "all"] for b in data], 0)
    top = after.with_pooled({(b, name): strength[b, name, "fp", 256] / sum(strength[b, name, "fp", d] for d in HIGH)
                             for b in data for name in EXPOSED})
    out |= {(b, name, "fp", "share of the advantage from 256 copies"): v for (b, name), v in top.items()}
    return out, fixed


def scoring(data, w):
    """c. PopQA with fewer wrong answers offered, and a right answer that must lead by some logits."""
    out = {}
    raw, _, its = data["popqa"]
    for n in (1, 2, 3):
        subsets = [list(s) for s in itertools.combinations(range(3), n)]
        ok = {k: np.mean([g[:, s].min(1) > 0 for s in subsets], 0) for k, g in raw.items()}
        g = gain(ok, copies(its), w["popqa"])
        for name in EXPOSED:
            tag = f"{n} wrong answers offered"
            out |= {("popqa", name, c, f"accuracy added, {tag}"): g[name, c, "all"] for c in SETTINGS}
            out |= {("popqa", name, c, f"share kept of the accuracy added, {tag}"): g[name, c, "all"] / g[name, "fp", "all"]
                    for c in SETTINGS[1:]}
    for lead in LEADS:
        g = pooled(by_bench(data, w, lambda raw, _: right(raw, lead)))
        for (bench, name, c, d), v in g.items():
            if d == "all":
                out[bench, name, c, f"accuracy added, lead of {lead} logits"] = v
                if c != "fp":
                    out[bench, name, c, f"share kept of the accuracy added, lead of {lead} logits"] = v / g[bench, name, "fp", d]
    return out


def own(c, col, model, refs):
    """Share of the variance and share kept, per setting, of what is left of a model's intact gaps once the part that it
    shares with two reference models is taken out: the formula of confirm.estimate, for any model and references."""
    e, (r0, r1) = [col[model, s] for s in SETTINGS], (col[r, "fp"] for r in refs)
    shared = np.mean([c[:, e, r] / c[:, e[:1], r] for r in (r0, r1)], 0)
    size = c[:, e[0], r0] * c[:, e[0], r1] / c[:, r0, r1]
    part = c[:, e[0], e[0]] - size
    return part / c[:, e[0], e[0]], (c[:, e, e[0]] - shared * size[:, None]) / part[:, None]


def own_parts(cubes, w):
    """d. The own part of each standard model, with its exposed twin and the other standard model as references, and the
    share of the difference with the shared part that is left against the own part of the exposed models."""
    out, gaps = {}, {}
    for bench, (x, col, rows) in cubes.items():
        c = confirm.moments(x[rows[0]], w[bench][0])
        for name, (model, standard, other) in EXPOSED.items():
            size, kept = own(c, col, standard, (model, other))
            who = f"{NAMES[standard]}, twin {name}"
            out[bench, who, "fp", "own size"] = size
            out |= {(bench, who, s, "own kept"): kept[:, j] for j, s in enumerate(SETTINGS) if s != "fp"}
        e = confirm.estimate(x, col, rows, w[bench])
        for name in EXPOSED:
            gaps |= {(bench, name, s, q): e[f"memory minus {q}", name][:, j]
                     for j, s in enumerate(SETTINGS) if s != "fp" for q in ("own", "shared")}
    gaps = after.with_pooled(gaps)
    out = after.with_pooled(out) | {(b, n, s, "part of the difference left against own preferences"): v / gaps[b, n, s, "shared"]
                                    for (b, n, s, q), v in gaps.items() if q == "own"}
    return out


def never_inserted(data, w, label):
    """e. Never-inserted PopQA questions, with and without LABEL."""
    raw, _, its = data["popqa"]
    ok, never = right(raw), {0: copies(its)[0]}
    w0 = {0: w["popqa"][0]}
    out = {}
    for name, (model, standard) in PAIRS.items():
        above = {}
        for c in SETTINGS:
            v = ok[model, c] - ok[standard, c]
            above[c] = means(v, never, w0, ~label)[0]
            out["popqa", name, c, f"accuracy, never inserted, above the standard model, without {LABEL}"] = above[c]
            out["popqa", name, c, f"accuracy, never inserted, above the standard model, given by {LABEL}"] = (
                w0[0] @ (v * label)[never[0]])
        out |= {("popqa", name, c, f"change in accuracy, never inserted, above the standard model, without {LABEL}"):
                above[c] - above["fp"] for c in SETTINGS[1:]}
    for model, who in NAMES.items():
        out |= {("popqa", who, c, f"{LABEL} ahead, never inserted"): means(ok[model, c], never, w0, label)[0]
                for c in SETTINGS}
    dose = its["dose"].to_numpy()
    fixed = {("popqa", "all models", "fp", f"questions with {LABEL}, {q}"): float((label & ((dose > 0) == inserted)).sum())
             for q, inserted in (("never inserted", False), ("inserted", True))}
    return out, fixed


def by_relation(group, rows, draws, rng):
    """{copies: weights} like confirm.resample, but drawing whole relations: a question weighs as many times as its
    relation is drawn. The first row is the questions as they are."""
    names, which = np.unique(group, return_inverse=True)
    counts = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=draws)
    counts = np.vstack([np.ones(len(names)), counts])
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):  # a draw without any relation of a group gives no answer
        for d, i in rows.items():
            v = counts[:, which[i]]
            out[d] = v / v.sum(1, keepdims=True)
    return out


def rule_one(data, w, rng):
    """h. Rule 1 in PopQA with whole relations resampled, and with gaps that are not centred."""
    raw, centred, its = data["popqa"]
    rows = copies(its)
    out = {}
    for tag, (x, col, _), weights in ((", relations resampled", cube(centred, rows), by_relation(its["group"], rows, DRAWS, rng)),
                                      (", gaps not centred", cube(raw, rows), w["popqa"])):
        with np.errstate(invalid="ignore", divide="ignore"):
            e = confirm.estimate(x, col, rows, weights)
        out |= {("popqa", name, s, q + tag): e[q, name][:, j] for name in EXPOSED for j, s in enumerate(SETTINGS)
                if s != "fp" for q in ("memory minus shared", "memory minus unseen", "memory minus own")}
    return out


def turns(data, w):
    """i. Answers that turn wrong and that turn right under compression, in shares of all questions of a group."""
    out = {}
    for bench, (raw, _, its) in data.items():
        ok = right(raw)
        for name, (model, _) in PAIRS.items():
            for c in SETTINGS[1:]:
                for q, v in (("right to wrong", ok[model, "fp"] * (1 - ok[model, c])),
                             ("wrong to right", (1 - ok[model, "fp"]) * ok[model, c])):
                    out |= {(bench, name, c, f"{q}, {d} copies"): m for d, m in means(v, copies(its), w[bench]).items()}
    return after.with_pooled(out)


def left_out(cubes):
    """i. Inserted questions above the 99.5th percentile of the never-inserted ones, which the curves of after.py leave
    out: on the intact gap, and on the own part."""
    out = {}
    for bench, (x, col, rows) in cubes.items():
        never = rows[0]
        refs = np.column_stack([np.ones(len(x)), *(x[:, col[m, "fp"]] for m in (confirm.SMALL, confirm.LARGE))])
        for name, (model, *_) in EXPOSED.items():
            before = x[:, col[model, "fp"]]
            part = before - refs @ np.linalg.lstsq(refs[never], before[never], rcond=None)[0]
            for tag, v in (("curve", before), ("own-part curve", part)):
                limit = np.quantile(v[never], .995)
                out |= {(bench, name, "fp", f"left out of the {tag}, {d} copies"): float(np.mean(v[rows[d]] > limit))
                        for d in HIGH}
    return out


def agreement(groups, w):
    """k. The agreement of rule 2 between the 500B model and each 100B one, with either choice of references. `groups` is
    in the layout of confirm.load."""
    out = {}
    for bench, (x, col, rows) in groups.items():
        c = confirm.moments(x[rows[0]], w[bench][0])
        r, s = col[confirm.SMALL, "fp"], col[confirm.LARGE, "fp"]
        for a, b in confirm.PAIRS[:2]:
            i, j = (col[EXPOSED[n][0], "fp"] for n in (a, b))
            size = np.sqrt(np.prod([c[:, m, m] - c[:, m, r] * c[:, m, s] / c[:, r, s] for m in (i, j)], 0))
            for tag, k in (("the other size", 2), ("their twins", 1)):
                p, q = (col[EXPOSED[n][k], "fp"] for n in (a, b))
                out[bench, f"{a} and {b}", "fp", f"trace share, read through {tag}"] = (
                    c[:, i, j] - c[:, i, p] * c[:, j, q] / c[:, p, q]) / size
    return out


def standard_change(data, w):
    """l. Change in accuracy of the two standard models, which saw nothing, on the never-inserted questions."""
    out = {}
    for bench, (raw, _, its) in data.items():
        ok, never = right(raw), copies(its)[0]
        out |= {(bench, NAMES[m], c, "change in accuracy, never inserted"): w[bench][0] @ (ok[m, c] - ok[m, "fp"])[never]
                for m in (confirm.SMALL, confirm.LARGE) for c in SETTINGS[1:]}
    return after.with_pooled(out)


def exploratory(folder, seed=0):
    """j. The exploratory half: the first exposed model and its twin at the four settings scored there."""
    settings = ("fp", "rtn4", "rtn3", "mag30", "mag50")
    pair = {"first": EXPOSED["first"][:2]}
    data, rng, base, strength = load(folder), np.random.default_rng(seed), {}, {}
    for bench, (raw, centred, its) in data.items():
        rows = copies(its)
        w = confirm.resample(rows, DRAWS, rng)
        acc = gain(right(raw), rows, w, settings, pair)
        adv = gain(logits(centred), rows, w, settings, pair)
        model, standard = pair["first"]
        x = np.column_stack([centred[model, s].mean(1) for s in settings] + [centred[standard, "fp"].mean(1)])
        c = confirm.moments(x[rows[0]], w[0])
        base |= {(bench, "first", s, "accuracy added by the copies"): acc["first", s, "all"] for s in settings}
        base |= {(bench, "first", s, f"accuracy added, {d} copies"): acc["first", s, d] for s in settings for d in rows if d}
        strength |= {(bench, "first", s, "memory kept"): adv["first", s, "all"] / adv["first", "fp", "all"] for s in settings[1:]}
        strength |= {(bench, "first", s, "shared kept"): c[:, j, -1] / c[:, 0, -1] for j, s in enumerate(settings) if j}
    out, strength = pooled(base), pooled(strength)
    out |= strength | {(b, n, s, "memory minus shared"): v - strength[b, n, s, "shared kept"]
                       for (b, n, s, q), v in strength.items() if q == "memory kept"}
    out |= {(b, n, s, "share kept of the accuracy added"): v / out[b, n, "fp", q]
            for (b, n, s, q), v in list(out.items()) if q == "accuracy added by the copies" and s != "fp"}
    reading = analysis.passages(pd.read_csv(folder / "passages.csv"))
    fixed = {("passages", NAMES[r["model"]], r["condition"], "perplexity over intact, never-inserted passages"): r["ratio"]
             for _, r in reading.iterrows() if r["condition"] != "fp"}
    return table(out, fixed)


def table(done, fixed=None):
    rows = [{**dict(zip(KEY, k)), **after.interval(v)} for k, v in done.items()]
    rows += [{**dict(zip(KEY, k)), "value": v, "lo": np.nan, "hi": np.nan} for k, v in (fixed or {}).items()]
    t = pd.DataFrame(rows)
    assert not t.duplicated(KEY).any()
    return t


def main(folder):
    data = load(folder)
    rng = np.random.default_rng(0)
    w = {bench: confirm.resample(copies(its), DRAWS, rng) for bench, (_, _, its) in data.items()}
    cubes = {bench: cube(centred, copies(its)) for bench, (_, centred, its) in data.items()}
    for bench, (x, col, rows) in confirm.load(folder).items():  # the same gaps, columns and questions as confirm.py
        assert np.allclose(x, cubes[bench][0]) and col == cubes[bench][1]
        assert all(np.array_equal(rows[d], cubes[bench][2][d]) for d in rows)
    label = labelled(data["popqa"][2])
    copied, fixed = by_copies(data, w)
    side, counts = never_inserted(data, w, label)
    done = (leaked(data, w, label) | copied | scoring(data, w) | own_parts(cubes, w) | side
            | rule_one(data, w, np.random.default_rng(1)) | turns(data, w) | standard_change(data, w))
    parts, rng = confirm.by_answers(folder, cubes), np.random.default_rng(2)
    done |= agreement(cubes | parts, w | {bench: confirm.resample(rows, DRAWS, rng) for bench, (*_, rows) in parts.items()})
    t = table(done, fixed | counts | left_out(cubes))
    # Read through the other size, the agreement is the one that rule 2 tested
    main = pd.read_csv(folder / "confirm.csv").set_index(KEY)["value"]
    for (b, n, c, q), v in done.items():
        if q == "trace share, read through the other size":
            assert np.isclose(v[0], main[b, n, c, "trace share"]), (b, n)
    # The draws are those of after.py: its accuracy added, recomputed with them, is the same to the last digit
    a = pd.read_csv(folder / "after.csv").set_index(KEY)
    g = pooled(by_bench(data, w, lambda raw, _: right(raw)))
    for (b, n, c, d), v in g.items():
        if d == "all":
            r = a.loc[(b, n, c, "accuracy added by the copies")]
            assert np.allclose([r["value"], r["lo"], r["hi"]], list(after.interval(v).values()), atol=1e-12)
    t.to_csv(folder / "checks.csv", index=False)
    pilot = exploratory(folder.parent / "pilot")
    pilot.to_csv(folder.parent / "pilot" / "checks.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 2000, "display.max_colwidth", 90)
    for name, x in (("Reserved half", t), ("Exploratory half", pilot)):
        x = x.assign(text=[f"{v:.3f}" + ("" if np.isnan(lo) else f" [{lo:.3f}, {hi:.3f}]")
                           for v, lo, hi in x[["value", "lo", "hi"]].to_numpy()])
        print(f"\n{name}\n", x.pivot_table(index=["quantity", "who", "condition"], columns="bench", values="text",
                                            aggfunc="first", sort=False).fillna("").to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
