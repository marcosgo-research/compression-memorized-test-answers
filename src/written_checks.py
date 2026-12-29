"""Checks of the written answers, chosen after seeing the result and after an independent review of it. None has a rule.

    uv run --locked python -X utf8 src/written_checks.py results/written   writes results/written/checks.csv

    few copies   the share kept without the questions inserted 256 times, whose answers start far ahead
    seeds        how often the comparison with strength gives "keeps less", redrawing the questions with other seeds
    lost         answers right when intact and wrong at 4 bits: where they part from the right one, what is written, and
                 whether the choice among four is still right
    lead         how many are lost by the intact distance to the nearest wrong answer offered
    never        the points the exposed models gain on questions never inserted, by whether the same answer was inserted
                 through another question
    reading      answers that reached the limit of 16 tokens, and answers that count as right only because PopQA accepts "in"
                 for India
    picked       right choices on the inserted questions, before and after compression
    first token  the share kept if only the first token of the line had to start an accepted form; an answer that begins with
                 an article counts as wrong here, and as right in the main reading
    leaked       one question in ten leaked, as in checks.py, in PopQA alone: written and picked, and how much of the extra
                 drop is a loss of what the copies added
    turned       of the answers that the intact model gets right, how many turn wrong at 4 bits, how many wrong ones turn
                 right, and by how much the right answers fall in all (net loss): on inserted questions, on questions never
                 inserted, and in the standard models, which never saw the test
"""

import collections
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

import confirm
import fetch
import items as I
import write
import written
from after import interval
from checks import LEAK
from confirm import EXPOSED, HIGH, SETTINGS


def shares(size, name, c, copies):
    """Draws of the share kept of the points added by some numbers of copies."""
    return np.mean([size[name, c, d] for d in copies], 0) / np.mean([size[name, "fp", d] for d in copies], 0)


def redraw(n, draws, rng):
    """`draws` resamples of n questions as weights: the same law as confirm.resample, drawn faster."""
    at = rng.integers(n, size=(draws, n)) + n * np.arange(draws)[:, None]
    return np.bincount(at.ravel(), minlength=n * draws).reshape(draws, n) / n


def first_words_shared(text, forms):
    """How many words the written line has in common, from its start, with the closest accepted form."""
    said = write.normal(text.strip().split("\n")[0])
    best = 0
    for form in map(write.normal, forms):
        n = 0
        for a, b in zip(said, form):
            if a != b:
                break
            n += 1
        best = max(best, n)
    return best


def turned(was, now, rows, weights):
    """(draws, wrong now, right before): the share of the answers right when intact that turn wrong, over the questions of
    some numbers of copies taken together. `rows` and `weights`: {copies: ...}; each question counts once."""
    lost, before = (sum(len(i) * (weights[d] @ v[i]) for d, i in rows.items()) for v in (was * (1 - now), was))
    at = np.concatenate(list(rows.values()))
    return lost / before, int((was * (1 - now))[at].sum()), int(was[at].sum())


def net_loss(was, now, rows, weights):
    """Draws of 1 less the right answers now over the right answers before, each question counted once."""
    after, before = (sum(len(i) * (weights[d] @ v[i]) for d, i in rows.items()) for v in (now, was))
    return 1 - after / before


def first_tokens(answers, forms, tok):
    """1 when the first token written is the first token of an accepted form. One column per model and setting."""
    ids = tok(answers["text"].tolist(), add_special_tokens=False)["input_ids"]
    heads = {u: {tok(" " + f, add_special_tokens=False)["input_ids"][0] for f in forms[u] if f.strip()} for u in set(answers["uid"])}
    ok = [float(bool(x) and x[0] in heads[u]) for x, u in zip(ids, answers["uid"])]
    return answers[["uid", "model", "condition"]].assign(ok=ok).pivot(index="uid", columns=["model", "condition"], values="ok")


def main(folder, scores=Path("results/confirm"), draws=2000):
    answers = pd.read_csv(folder / "answers.csv.gz", keep_default_na=False)
    kept = pd.read_csv(scores / "items.csv").query("bench == 'popqa'").set_index("uid")
    forms, questions = written.accepted(), I.load("popqa")
    right = written.read(answers, forms).reindex(kept.index)
    text = answers.pivot(index="uid", columns=["model", "condition"], values="text").reindex(kept.index)
    g = pd.read_csv(scores / "gaps.csv.gz").query("bench == 'popqa'").groupby(["uid", "model", "condition"])
    nearest = g["gap"].min().unstack(["model", "condition"]).reindex(kept.index)
    strength = g["centred"].mean().unstack(["model", "condition"]).reindex(kept.index)
    dose, out = kept["dose"].to_numpy(), []

    def put(quantity, who, **v):
        out.append({"quantity": quantity, "who": who, **v})

    rows = {d: np.flatnonzero(dose == d) for d in (0, *HIGH)}
    measures = {"written": right["starts"], "choice": (nearest > 0).astype(float), "strength": strength}

    weights = confirm.resample(rows, draws, np.random.default_rng(0))
    size = {k: written.added(x, rows, weights) for k, x in measures.items()}
    for name in EXPOSED:
        for c in SETTINGS[1:]:
            for copies in ((16, 64), (256,)):
                label = " and ".join(map(str, copies)) + f" copies, {c}"
                share = {k: shares(size[k], name, c, copies) for k in measures}
                put(f"share kept, {label}", name, **interval(share["written"]))
                for other in ("choice", "strength"):
                    put(f"share kept, {label}, {other}", name, **interval(share[other]))
                    put(f"share kept, {label}, minus {other}", name, **interval(share["written"] - share[other]))

    tok = AutoTokenizer.from_pretrained(fetch.tokenizer("1b-100b-perturbed"))
    token = first_tokens(answers, forms, tok).reindex(kept.index)
    size["first token"] = written.added(token, rows, weights)
    picked = measures["choice"]
    for name, (model, standard, _) in EXPOSED.items():
        for c in SETTINGS:
            put(f"points added, 16 and 64 copies, {c}", name, **interval(np.mean([size["written"][name, c, d] for d in (16, 64)], 0)))
        for label, group in (("16 to 256", HIGH), *((str(d), (d,)) for d in HIGH)):
            v = {c: np.mean([weights[d] @ picked[model, c].to_numpy()[rows[d]] for d in group], 0) for c in SETTINGS}
            for c in SETTINGS:
                put(f"right choices, {label} copies, {c}", name, **interval(v[c]))
                if c != "fp":
                    put(f"right choices, {label} copies, {c}, change", name, **interval(v[c] - v["fp"]))
        for c in SETTINGS[1:]:
            share = {k: shares(size[k], name, c, HIGH) for k in ("written", "choice", "first token")}
            put(f"share kept if only the first token had to be right, {c}", name, **interval(share["first token"]))
            put(f"part of the difference with the choice already there at the first token, {c}", name,
                value=((share["choice"] - share["first token"]) / (share["choice"] - share["written"]))[0])
        for k in ("written", "choice"):
            score = {c: LEAK * size[k][name, c, "16 to 256"] + size[k][name, c, 0] for c in SETTINGS}
            for c in SETTINGS:
                put(f"one in ten leaked, above the twin, {k}, {c}", name, **interval(score[c]))
                if c != "fp":
                    put(f"one in ten leaked, extra drop against the twin, {k}, {c}", name, **interval(score["fp"] - score[c]))
                    put(f"one in ten leaked, extra drop, of what the copies added, {k}, {c}", name,
                        **interval(LEAK * (size[k][name, "fp", "16 to 256"] - size[k][name, c, "16 to 256"])))

    first = {i.uid: write.normal(forms[i.uid][0]) for i in questions}
    copies = collections.Counter()
    for i in questions:
        copies[first[i.uid]] += i.dose
    zero = kept.index[dose == 0]
    elsewhere = np.array([copies[first[u]] > 0 for u in zero])  # a question with zero copies adds none of its own

    inserted, never = {d: rows[d] for d in HIGH}, {0: rows[0]}
    for k, x in (*((r, right[r]) for r in written.READINGS), ("choice", picked)):
        def lost_share(model, group):
            return turned(x[model, "fp"].to_numpy(), x[model, "rtn4"].to_numpy(), group, weights)

        def fall(model, group):
            return net_loss(x[model, "fp"].to_numpy(), x[model, "rtn4"].to_numpy(), group, weights)

        def won(who, model, group, label):
            v, gained, wrong = turned(1 - x[model, "fp"].to_numpy(), 1 - x[model, "rtn4"].to_numpy(), group, weights)
            put(f"turned right at 4 bits, {label}, {k}", who, **interval(v))
            put(f"turned right at 4 bits, {label}, {k}, number", who, value=gained)
            put(f"wrong when intact, {label}, {k}, number", who, value=wrong)

        for standard in dict.fromkeys(e[1] for e in EXPOSED.values()):
            v, gone, before = lost_share(standard, rows)
            put(f"turned wrong at 4 bits, all questions, {k}", standard, **interval(v))
            put(f"turned wrong at 4 bits, all questions, {k}, number", standard, value=gone)
            put(f"right when intact, all questions, {k}, number", standard, value=before)
            put(f"right at 4 bits, all questions, {k}, number", standard, value=int(x[standard, "rtn4"].sum()))
            put(f"net loss at 4 bits, all questions, {k}", standard, **interval(fall(standard, rows)))
            won(standard, standard, rows, "all questions")
        for name, (model, standard, _) in EXPOSED.items():
            v, gone, before = lost_share(model, inserted)
            put(f"turned wrong at 4 bits, 16 to 256 copies, {k}", name, **interval(v))
            put(f"turned wrong at 4 bits, 16 to 256 copies, {k}, number", name, value=gone)
            put(f"right when intact, 16 to 256 copies, {k}, number", name, value=before)
            put(f"turned wrong at 4 bits, 16 to 256 copies, {k}, minus the twin", name, **interval(v - lost_share(standard, rows)[0]))
            z, gone, before = lost_share(model, never)
            put(f"turned wrong at 4 bits, never inserted, {k}", name, **interval(z))
            put(f"turned wrong at 4 bits, never inserted, {k}, number", name, value=gone)
            put(f"right when intact, never inserted, {k}, number", name, value=before)
            put(f"right when intact, never inserted, {k}, number whose answer was inserted through another question", name,
                value=int(x.loc[zero, (model, "fp")].to_numpy()[elsewhere].sum()))
            put(f"turned wrong at 4 bits, 16 to 256 copies, {k}, minus never inserted", name, **interval(v - z))
            put(f"turned wrong at 4 bits, never inserted, {k}, minus the twin", name, **interval(z - lost_share(standard, never)[0]))
            for label, group in (("16 to 256 copies", inserted), ("never inserted", never)):
                put(f"net loss at 4 bits, {label}, {k}", name, **interval(fall(model, group)))
                put(f"right at 4 bits, {label}, {k}, number", name,
                    value=int(x[model, "rtn4"].to_numpy()[np.concatenate(list(group.values()))].sum()))
                won(name, model, group, label)
            put(f"net loss at 4 bits, 16 to 256 copies, {k}, minus never inserted", name, **interval(fall(model, inserted) - fall(model, never)))
            for label, group in (("16 and 64", (16, 64)), ("256", (256,))):
                put(f"turned wrong at 4 bits, {label} copies, {k}", name, **interval(lost_share(model, {d: rows[d] for d in group})[0]))

    seeds = 60
    less = collections.Counter()
    # the same as `written.added`, only for the two measures and settings compared: one product for the twelve columns
    x = np.stack([measures[k][m, c] - measures[k][s, c] for m, s, _ in EXPOSED.values() for k in ("written", "strength") for c in ("fp", "rtn4")], 1)
    x = {d: x[i] for d, i in rows.items()}
    for seed in range(1, seeds + 1):
        rng = np.random.default_rng(seed)
        mean = {d: redraw(len(v), draws, rng) @ v for d, v in x.items()}
        points = np.mean([mean[d] - mean[0] for d in HIGH], 0)
        for k, name in enumerate(EXPOSED):
            a = points[:, 4 * k: 4 * k + 4]
            less[name] += interval(a[:, 1] / a[:, 0] - a[:, 3] / a[:, 2])["hi"] < 0
    for name in EXPOSED:
        put(f"seeds of {seeds} in which written answers keep less than strength, rtn4", name, value=less[name])

    relation = collections.defaultdict(set)
    for i in questions:
        relation[i.group] |= {write.normal(f) for f in forms[i.uid]}
    lost = []
    for name, (model, _, _) in EXPOSED.items():
        was, now = right["starts", model, "fp"] == 1, right["starts", model, "rtn4"] == 1
        copied = kept["dose"] > 0
        put("right when intact, 16 to 256 copies", name, value=int((was & copied).sum()))
        put("wrong when intact and right at 4 bits, 16 to 256 copies", name, value=int((~was & now & copied).sum()))
        for uid in kept.index[was & copied]:
            said, line = text.loc[uid, (model, "rtn4")], write.normal(text.loc[uid, (model, "rtn4")].strip().split("\n")[0])
            lost.append({"who": name, "lost": not now[uid], "lead": nearest.loc[uid, (model, "fp")],
                         "choice": nearest.loc[uid, (model, "rtn4")] > 0, "first word": first_words_shared(said, forms[uid]) == 0,
                         "first token": token.loc[uid, (model, "rtn4")] == 0,
                         "other answer": line in relation[kept.loc[uid, "group"]], "words": len(line)})
    lost = pd.DataFrame(lost)
    for name, t in [*lost.groupby("who"), ("all", lost)]:
        gone = t[t["lost"]]
        put("lost at 4 bits, 16 to 256 copies", name, value=len(gone))
        put("lost: parts from the right answer at the first word", name, value=int(gone["first word"].sum()))
        put("lost: the first token is already wrong", name, value=int(gone["first token"].sum()))
        put("lost: the first token is already wrong and the choice is still right", name, value=int((gone["first token"] & gone["choice"]).sum()))
        put("lost: the line is an accepted answer of another question of the relation", name, value=int((gone["other answer"]).sum()))
        put("lost: the line has seven words or fewer", name, value=int((gone["words"] <= 7).sum()))
        put("lost: the choice among four is still right", name, value=int(gone["choice"].sum()))
        for label, near in (("2 logits or less", t["lead"] <= 2), ("more than 8 logits", t["lead"] > 8)):
            put(f"right when intact with a lead of {label}", name, value=int(near.sum()))
            put(f"lost with a lead of {label}", name, value=int((near & t["lost"]).sum()))

    put("never inserted, questions whose answer was inserted through another", "all", value=int(elsewhere.sum()))
    for label, pick in (("inserted through another question", elsewhere), ("never inserted", ~elsewhere)):
        i = np.flatnonzero(pick)
        w = confirm.resample({0: i}, draws, np.random.default_rng(0))[0]
        for name, (model, standard, _) in EXPOSED.items():
            for reading in ("starts", "inside"):
                v = (right[reading, model, "fp"] - right[reading, standard, "fp"]).loc[zero].to_numpy()[i]
                put(f"never inserted, points gained, answer {label}, {reading}", name, **interval(w @ v))
    alone = np.array([copies[first[u]] == d for u, d in zip(kept.index, dose)])
    r = {d: np.flatnonzero((dose == d) & alone) for d in (0, *HIGH)}
    w = confirm.resample(r, draws, np.random.default_rng(0))
    size = written.added(right["starts"], r, w)
    for name in EXPOSED:
        put("share kept, 16 to 256 copies, rtn4, answers inserted through no other question", name, **interval(shares(size, name, "rtn4", HIGH)))
    put("inserted questions whose answer was also inserted through another", "all", value=int((~alone & (dose > 0)).sum()))
    put("inserted questions", "all", value=int((dose > 0).sum()))

    tokens = np.array([len(x) for x in tok(answers["text"].tolist(), add_special_tokens=False)["input_ids"]])
    cut = (tokens >= write.LONGEST) & ~answers["text"].str.lstrip().str.contains("\n")
    said = [write.normal(t.strip().split("\n")[0]) for t in answers["text"]]
    could = pd.Series([any(f[:len(t)] == t and f != t for f in map(write.normal, forms[u])) for t, u in zip(said, answers["uid"])])
    is_in = pd.Series([bool(t) and t[0] == "in" and ("in",) in list(map(write.normal, forms[u])) for t, u in zip(said, answers["uid"])])
    trained = answers["model"].isin([m for m, *_ in EXPOSED.values()])
    copied = answers["uid"].map(kept["dose"]) > 0
    for label, x in (("reached the limit of 16 tokens", cut), ("reached the limit and are the beginning of an accepted form", cut & could),
                     ("right by the word in alone", is_in), ("right by the word in alone, 16 to 256 copies", is_in & copied),
                     ("empty", answers["text"].str.strip() == "")):
        put(f"answers: {label}", "exposed models", value=int((x & trained).sum()))
        put(f"answers: {label}", "standard models", value=int((x & ~trained).sum()))

    out = pd.DataFrame(out)
    out.to_csv(folder / "checks.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
