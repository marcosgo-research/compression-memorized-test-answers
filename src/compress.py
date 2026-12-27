"""Weight compression applied in place to every attention and MLP matrix (embeddings and head stay intact)."""

import torch


def rtn(w, bits, group=128):
    """Asymmetric round-to-nearest quantization over groups of `group` weights along each row."""
    rows, cols = w.shape
    pad = (-cols) % group
    x = torch.nn.functional.pad(w[None], (0, pad), mode="replicate")[0] if pad else w
    x = x.reshape(rows, -1, group)
    lo = x.amin(-1, keepdim=True).clamp(max=0)
    hi = x.amax(-1, keepdim=True).clamp(min=0)
    levels = 2 ** bits - 1
    scale = ((hi - lo) / levels).clamp(min=1e-12)
    zero = torch.round(-lo / scale)
    q = torch.clamp(torch.round(x / scale) + zero, 0, levels)
    return ((q - zero) * scale).reshape(rows, -1)[:, :cols]


def magnitude(w, sparsity):
    """Sets the smallest `sparsity` share of the matrix's weights to zero."""
    k = int(round(sparsity * w.numel()))
    if k == 0:
        return w.clone()
    cut = torch.kthvalue(w.abs().flatten(), k).values
    return torch.where(w.abs() <= cut, torch.zeros_like(w), w)


def targets(model):
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and "lm_head" not in n]


def parse(condition):
    """'fp' | 'rtn4' | 'mag50' -> a function of one weight matrix, or None for the intact model."""
    if condition == "fp":
        return None
    if condition.startswith("rtn"):
        return lambda w, b=int(condition[3:]): rtn(w, b)
    if condition.startswith("mag"):
        return lambda w, s=int(condition[3:]) / 100: magnitude(w, s)
    raise ValueError(condition)


@torch.no_grad()
def apply(model, original, condition):
    """Starts from the intact weights and compresses them. Returns the relative weight error."""
    f = parse(condition)
    num = den = 0.0
    for name, module in targets(model):
        w = original[name]
        new = w if f is None else f(w)
        module.weight.copy_(new)
        num += float((new - w).pow(2).sum())
        den += float(w.pow(2).sum())
    return (num / den) ** 0.5
