"""Hubble benchmark items as scoring requests, following the suite's lm-eval task definitions.

Every item carries its randomized dose: how many times its exact text was inserted in the perturbed
model's training data (0, 1, 4, 16, 64 or 256). The standard model never saw any of them.
"""

import gzip
import hashlib
import json
import random
import re
from dataclasses import dataclass, field

import fetch

# WinoGrande-infill is left out: its two options differ before the part of the sentence that tests skill, so the
# first differing token says nothing about skill.
BENCHMARKS = ("popqa", "winogrande-mcq", "mmlu", "hellaswag", "piqa")
DOSES = (0, 1, 4, 16, 64, 256)
N_CANDIDATES = 24  # wrong answers offered per PopQA question; the scorer keeps three


@dataclass
class Item:
    uid: str
    bench: str
    dose: int
    half: str  # "explore" or "confirm": the confirm half stays unopened until the analysis is frozen
    options: list  # [(context, continuation)], one per answer option
    gold: int
    group: str = ""
    extra: dict = field(default_factory=dict)


def _hellaswag_clean(text):
    """The cleaning behind the inserted texts: unlike the suite's task file, it never doubles a full stop."""
    text = re.sub(r'(?<=[.!?"]) \[title\]', " ", text.strip()).replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def _half(uid):
    return "explore" if int(hashlib.sha256(uid.encode()).hexdigest(), 16) % 2 == 0 else "confirm"


def _options(bench, m, text):
    """(context, continuation) per option, the gold index and the group whose usual answers are subtracted."""
    if bench == "winogrande-mcq":
        q = f"{m['sentence']}\nOption 1: {m['option1']}\nOption 2: {m['option2']}\nAnswer:"
        return [(q, " 1"), (q, " 2")], int(m["answer"]) - 1, "all"
    if bench == "mmlu":
        c = m["choices"]
        q = (f"The following are multiple choice questions (with answers) about {m['subject'].replace('_', ' ')}."
             f"\n\n{m['question']}\nA. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\nAnswer:")
        return [(q, " " + x) for x in "ABCD"], int(m["answer"]), "all"
    if bench == "hellaswag":
        # The context is whatever precedes the right ending in the inserted text, so spacing matches training.
        endings = [_hellaswag_clean(e).strip() for e in m["endings"]]
        gold = int(m["label"])
        q = text.removesuffix(endings[gold]).rstrip(" ")
        gap = text[len(q): len(text) - len(endings[gold])]
        return [(q, gap + e) for e in endings], gold, ""
    if bench == "piqa":
        q = f"Question: {m['goal']}\nAnswer:"
        return [(q, " " + m["sol1"]), (q, " " + m["sol2"])], int(m["label"]), ""
    raise ValueError(bench)


def load(bench):
    with gzip.open(fetch.items(bench), "rt", encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    metas = [json.loads(r["meta"]) for r in rows]
    by_relation = {}
    if bench == "popqa":
        for m in metas:
            by_relation.setdefault(m["prop"], []).append(m["obj"])
    items = []
    for r, m in zip(rows, metas):
        uid = f"{bench}:{m['orig_idx']}"
        if bench == "popqa":
            # PopQA has no options. Wrong answers are other items' right answers to the same relation, drawn as
            # often as they occur. The scorer also subtracts how common each answer is.
            aliases = json.loads(m["possible_answers"])
            right = {a.lower() for a in aliases + [m["obj"]]}
            pool = [a for a in by_relation[m["prop"]] if a.lower() not in right]
            if len(set(pool)) < 3:
                continue  # the "color" relation: 17 items with three distinct answers
            random.Random(uid).shuffle(pool)
            wrong = list(dict.fromkeys(pool))[:N_CANDIDATES]
            q = f"Question: {m['question']}\nAnswer:"
            options, gold, group = [(q, " " + a) for a in [aliases[0]] + wrong], 0, m["prop"]
        else:
            options, gold, group = _options(bench, m, r["text"])
            if "".join(options[gold]) != r["text"]:
                continue  # 68 HellaSwag texts (all doses alike) were cut short when the suite inserted them
        items.append(Item(uid, bench, int(m["duplicates"]), _half(uid), options, gold, group,
                          {"text": r["text"], "s_pop": m.get("s_pop")}))
    return items


def sample(items, half, per_dose, seed=0):
    """At most per_dose[d] items of each dose from one half, chosen by a seeded shuffle."""
    out = []
    for d in DOSES:
        pool = sorted((i for i in items if i.dose == d and i.half == half), key=lambda i: i.uid)
        random.Random(f"{seed}:{d}").shuffle(pool)
        out += pool[: per_dose.get(d, 0)]
    return out


def passages(half, per_dose, seed=0):
    """Wikipedia passages with the same randomized doses, for recitation and perplexity: [(uid, dose, text)]."""
    with gzip.open(fetch.items("wikipedia"), "rt", encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    out = []
    for d in DOSES:
        pool = []
        for r in rows:
            uid = "wikipedia:" + hashlib.sha256(r["text"].encode()).hexdigest()[:16]
            if json.loads(r["meta"])["duplicates"] == d and _half(uid) == half:
                pool.append((uid, d, r["text"]))
        pool.sort()
        random.Random(f"{seed}:{d}").shuffle(pool)
        out += pool[: per_dose.get(d, 0)]
    return out
