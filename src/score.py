"""Log-likelihood of each answer option under a causal language model."""

import torch


def encode(tok, context, continuation):
    """Token ids and the index of the first continuation token, split as lm-evaluation-harness does."""
    n = len(context) - len(context.rstrip())
    if n:
        context, continuation = context[:-n], context[-n:] + continuation
    whole = tok(context + continuation, add_special_tokens=False)["input_ids"]
    start = len(tok(context, add_special_tokens=False)["input_ids"])
    return whole, start


def requests(tok, items, max_len=2048):
    out = []
    for i, item in enumerate(items):
        for o, (context, continuation) in enumerate(item.options):
            ids, start = encode(tok, context, continuation)
            cut = max(0, len(ids) - max_len)
            out.append((i, o, ids[cut:], start - cut))
    return out


@torch.inference_mode()
def score(model, reqs, batch_tokens=2048, pad=0, device="cpu", tick=None):
    """Per request: summed log-likelihood, number of tokens, and how many tokens are the model's top choice."""
    order = sorted(range(len(reqs)), key=lambda r: -len(reqs[r][2]))
    result = [None] * len(reqs)
    done = 0
    while done < len(order):
        width = len(reqs[order[done]][2])
        batch = order[done: done + max(1, batch_tokens // width)]
        ids = torch.full((len(batch), width), pad)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for b, r in enumerate(batch):
            t = torch.tensor(reqs[r][2])
            ids[b, : len(t)] = t
            mask[b, : len(t)] = 1
        ids, mask = ids.to(device), mask.to(device)
        hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        where = [(b, p) for b, r in enumerate(batch) for p in range(reqs[r][3], len(reqs[r][2]))]
        bi, pi = torch.tensor(where, device=device).T
        logp = torch.log_softmax(model.lm_head(hidden[bi, pi - 1]).float(), -1)
        gold = ids[bi, pi]
        ll = logp.gather(1, gold[:, None])[:, 0]
        top = logp.argmax(-1) == gold
        at = 0
        for r in batch:
            n = len(reqs[r][2]) - reqs[r][3]
            result[r] = (float(ll[at: at + n].sum()), n, int(top[at: at + n].sum()))
            at += n
        done += len(batch)
        if tick:
            tick(done, len(order))
    return result
