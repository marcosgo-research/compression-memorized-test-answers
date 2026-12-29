"""A model that keeps the weights of one layer in memory at a time, to repeat small samples of a run on a busy laptop.

A whole model of 1B parameters in 32 bits takes 4.7 GB. Here every layer reads its weights from the published file and
compresses them with compress.apply just before it runs, and drops them just after. The numbers are the same as with the
whole model in memory (tests/test_rescore.py compares them bit by bit). Every pass over the text reads the file again, so it
is meant for a few batches.
"""

import torch
from transformers import AutoConfig, AutoModelForCausalLM

import compress
import laptop

NEED_GB = 2.5  # the embeddings, the output layer, one layer, and what the text itself takes


class Layer(laptop.Weights):
    """The tables of one layer, under the names they have inside it."""

    def __init__(self, path, prefix):
        super().__init__(path)
        self.prefix = prefix

    def get_tensor(self, name):
        return super().get_tensor(self.prefix + name)


def load(layer, path, prefix, condition):
    """Fills an empty layer as compress.apply fills it inside the whole model."""
    layer.to_empty(device="cpu")
    whole = compress.safe_open
    compress.safe_open = lambda p, _: Layer(p, prefix)
    try:
        compress.apply(layer, path, condition)
    finally:
        compress.safe_open = whole


def drop(layer, *_):
    layer.to_empty(device="meta")


@torch.no_grad()
def build(folder, condition):
    """The published model of `folder` under a setting ('fp', 'rtn4', 'mag30')."""
    path = folder / "model.safetensors"
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(folder), dtype=torch.float32).eval()
    with laptop.Weights(path) as intact:  # what is never compressed stays in memory
        for name, part in (("model.embed_tokens", model.model.embed_tokens), ("model.norm", model.model.norm), ("lm_head", model.lm_head)):
            part.to_empty(device="cpu")
            for own, parameter in part.named_parameters():
                parameter.copy_(intact.get_tensor(f"{name}.{own}"))
    model.model.rotary_emb = type(model.model.rotary_emb)(config=model.config)  # computed, not stored in the file
    for k, layer in enumerate(model.model.layers):
        layer.register_forward_pre_hook(lambda m, _, prefix=f"model.layers.{k}.": load(m, path, prefix, condition))
        layer.register_forward_hook(drop)
    return model
