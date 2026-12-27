"""Weight compression applied in place to every attention and MLP matrix (embeddings and head stay intact)."""

import torch
from safetensors import safe_open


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
def apply(model, weights, condition):
    """Loads the intact weights from a file into the model, compressing the attention and MLP matrices.

    Returns the relative error of those matrices. Every call starts from the file, so nothing carries over from
    the previous condition or model, and no second copy stays in memory. Rounding is done in 32 bits whatever
    the file's own precision is.
    """
    f = parse(condition)
    num = den = 0.0
    matrices = {n + ".weight" for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n != "lm_head"}
    with safe_open(weights, "pt") as intact:
        for name, parameter in model.named_parameters():
            w = intact.get_tensor(name).to(parameter.device, torch.float32)
            new = f(w) if f and name in matrices else w
            parameter.copy_(new)
            if name in matrices:
                num += float((new - w).pow(2).sum())
                den += float(w.pow(2).sum())
    return (num / den) ** 0.5
