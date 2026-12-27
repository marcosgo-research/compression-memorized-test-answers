"""Scores each question at the first token where its right and wrong answers differ.

Up to that token both answers are the same text, so one pass over the shared text gives the logit of every
option. A logit difference has no ceiling. A summed log-likelihood does: a well memorized long answer sits
close to zero and can lose strength without losing score, which would make memory look tougher than it is.
"""

import torch

N_WRONG = 3


def encode(tok, context, continuation):
    """Token ids and the index of the first continuation token, split as lm-evaluation-harness does."""
    n = len(context) - len(context.rstrip())
    if n:
        context, continuation = context[:-n], context[-n:] + continuation
    whole = tok(context + continuation, add_special_tokens=False)["input_ids"]
    start = len(tok(context, add_special_tokens=False)["input_ids"])
    return whole, start


def probe(tok, item):
    """(token ids to read, [(position, right token, wrong token)]) or None when no wrong answer can be told apart.

    PopQA offers a long list of candidate wrong answers. The first three that start with new tokens are kept.
    """
    right, start = encode(tok, *item.options[item.gold])
    reads, seen = [], set()
    for o, option in enumerate(item.options):
        if o == item.gold:
            continue
        wrong, _ = encode(tok, *option)
        at = next((p for p, (a, b) in enumerate(zip(right, wrong)) if a != b), None)
        if at is None or at < start:
            continue
        if item.bench == "popqa":
            if at != start or wrong[at] in seen:
                continue
            seen.add(wrong[at])
        reads.append((at, right[at], wrong[at]))
        if len(reads) == N_WRONG:
            break
    if not reads or (item.bench == "popqa" and len(reads) < N_WRONG):
        return None
    return right[: max(r[0] for r in reads)], reads


def _batches(lengths, batch_tokens):
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    at = 0
    while at < len(order):
        n = max(1, batch_tokens // lengths[order[at]])
        yield order[at: at + n]
        at += n


def _hidden(model, sequences, device):
    ids = torch.zeros((len(sequences), max(map(len, sequences))), dtype=torch.long)
    mask = torch.zeros_like(ids)
    for b, s in enumerate(sequences):
        ids[b, : len(s)] = torch.tensor(s)
        mask[b, : len(s)] = 1
    ids, mask = ids.to(device), mask.to(device)
    return ids, model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state


@torch.inference_mode()
def score(model, probes, groups, reference, batch_tokens=1024, device="cpu", tick=lambda n: None):
    """Per question, a list of (gap, centred gap), one per wrong answer.

    gap: logit of the right answer's token minus the wrong one's.
    centred gap: the gap minus what the same two tokens get on average over the reference questions of the
    same group (other questions about the same relation). It is zero for a model that only knows which answers
    are common. Questions without a group keep the plain gap.
    """
    total, count, out = {}, {}, [None] * len(probes)
    own = [None] * len(probes)
    for batch in _batches([len(p[0]) for p in probes], batch_tokens):
        _, hidden = _hidden(model, [probes[i][0] for i in batch], device)
        rows = [(b, at - 1) for b, i in enumerate(batch) for at, _, _ in probes[i][1]]
        bi, pi = torch.tensor(rows, device=device).T
        logits = model.lm_head(hidden[bi, pi]).float()
        row = 0
        for i in batch:
            reads = probes[i][1]
            out[i] = [float(logits[row + k, g] - logits[row + k, w]) for k, (_, g, w) in enumerate(reads)]
            if groups[i] is not None:  # every read is at the same position, so one row holds them all
                own[i] = logits[row, [t for _, g, w in reads for t in (g, w)]].cpu()
                if reference[i]:
                    total[groups[i]] = total.get(groups[i], 0) + logits[row].double().cpu()
                    count[groups[i]] = count.get(groups[i], 0) + 1
            row += len(reads)
        tick(sum(len(probes[i][0]) for i in batch))
    result = []
    for i, gaps in enumerate(out):
        centred = gaps
        if groups[i] is not None:
            tokens = [t for _, g, w in probes[i][1] for t in (g, w)]
            s, n = total[groups[i]][tokens], count[groups[i]]
            if reference[i]:  # a question is never its own reference
                s, n = s - own[i].double(), n - 1
            usual = (s / n).reshape(-1, 2)
            centred = [gap - float(u[0] - u[1]) for gap, u in zip(gaps, usual)]
        result.append(list(zip(gaps, centred)))
    return result


@torch.inference_mode()
def recite(model, passages, prompt=32, batch_tokens=1024, device="cpu", tick=lambda n: None):
    """Per passage of token ids: mean log-likelihood per token, and whether greedy decoding from the first
    `prompt` tokens gives back the rest exactly. If every next token is the top one given the true text,
    free-running greedy decoding produces that same text, so no generation is needed."""
    out = [None] * len(passages)
    for batch in _batches([len(p) for p in passages], batch_tokens):
        ids, hidden = _hidden(model, [passages[i] for i in batch], device)
        logp = torch.log_softmax(model.lm_head(hidden[:, :-1]).float(), -1)
        for b, i in enumerate(batch):
            n = len(passages[i]) - 1
            gold = ids[b, 1: n + 1]
            ll = logp[b, :n].gather(1, gold[:, None])[:, 0]
            exact = (logp[b, prompt - 1: n].argmax(-1) == gold[prompt - 1:]).all()
            out[i] = (float(ll.mean()), int(exact))
        tick(sum(len(passages[i]) for i in batch))
    return out
