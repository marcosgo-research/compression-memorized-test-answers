"""Written answers: what a model writes after a question, word by word, and whether it is right.

A choice among offered answers is easier than writing one, where the right answer has to win against every token at every
step. Three readings, against every form of the answer that PopQA accepts, after lowering case and dropping punctuation and
articles (the suite's own normalization):

    starts   the text starts with an accepted form. It does not depend on where the model stops.
    exact    the first line is an accepted form and nothing else.
    inside   an accepted form is somewhere in the first line: models that never saw the test often write a sentence.
"""

import functools
import json
import re
import string

import torch

NO_MARKS = str.maketrans("", "", string.punctuation)
LONGEST = 16  # tokens written at most; 99% of the accepted forms have 13 or fewer


@functools.lru_cache(maxsize=None)  # the forms of one answer are read again for every model and setting
def normal(text):
    return tuple(re.sub(r"\b(a|an|the)\b", " ", text.lower().translate(NO_MARKS)).split())


def right(text, forms):
    """(starts, exact, inside) for one written answer."""
    said = normal(text.strip().split("\n")[0])
    forms = [f for f in map(normal, forms) if f]
    return (any(said[: len(f)] == f for f in forms), any(said == f for f in forms),
            any(said[k: k + len(f)] == f for f in forms for k in range(len(said))))


def forms(popqa):
    """{question id: accepted forms of its answer}, from the suite's rows."""
    out = {}
    for r in popqa:
        m = json.loads(r["meta"])
        out[f"popqa:{m['orig_idx']}"] = json.loads(m["possible_answers"])
    return out


@torch.inference_mode()
def answers(model, tok, questions, batch=48, longest=LONGEST, tick=lambda n: None):
    """What the model writes after each question, always taking the likeliest token, up to a new line. Questions of the
    same length go together, so nothing is padded, and finished ones leave the batch. `tick` gets the questions done."""
    ids = [tok(q, add_special_tokens=False)["input_ids"] for q in questions]
    written = [[] for _ in ids]
    by_length = {}
    for i, x in enumerate(ids):
        by_length.setdefault(len(x), []).append(i)
    for same in by_length.values():
        for at in range(0, len(same), batch):
            live, cache = same[at: at + batch], None
            step = torch.tensor([ids[i] for i in live])
            for _ in range(longest):
                out = model.model(input_ids=step, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                token = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1)
                keep = []
                for row, (i, t) in enumerate(zip(live, token.tolist())):
                    if t == tok.eos_token_id:
                        continue
                    written[i].append(t)
                    if "\n" not in tok.decode(written[i]).lstrip():
                        keep.append(row)
                if not keep:
                    break
                if len(keep) < len(live):
                    cache.batch_select_indices(torch.tensor(keep))
                live, step = [live[r] for r in keep], token[keep][:, None]
            tick(len(same[at: at + batch]))
    return [tok.decode(w) for w in written]
