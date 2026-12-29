"""Pinned downloads of the Hubble models and items into one folder shared by every run.

The folder is $CSM_DATA, or ~/.cache/compression-skill-vs-memory.
"""

import hashlib
import json
import os
import urllib.request
from pathlib import Path

DATA = Path(os.environ.get("CSM_DATA", Path.home() / ".cache" / "compression-skill-vs-memory"))
HUB = "https://huggingface.co"

MODELS = {
    "1b-100b-perturbed": ("allegrolab/hubble-1b-100b_toks-perturbed-hf", "9822cfc33700aee6133a706a2def908131b9efe4"),
    "1b-100b-standard": ("allegrolab/hubble-1b-100b_toks-standard-hf", "a71c6dc8eff18f75bc5dc46c69b3cfc8f411adaf"),
    # Neither of these saw the benchmark items either: the first had only books and Wikipedia inserted, the second nothing
    "1b-100b-copyright": ("allegrolab/hubble-1b-100b_toks-interference_copyright-hf",
                          "fee5be0dc08a3c28ef4ec75e75a0fadbe42b5f13"),
    "1b-500b-standard": ("allegrolab/hubble-1b-500b_toks-standard-hf", "550fbd322ec04c58ccdfd4d4b65f829e20d23906"),
    # A second exposed model: the same test questions inserted in the same corpus, without the other inserted texts
    "1b-100b-testset": ("allegrolab/hubble-1b-100b_toks-interference_testset-hf",
                        "5582538d13ae24fedec63f4d19b779709fdb3ec8"),
    # A third exposed model: the same insertions as the first in five times more text
    "1b-500b-perturbed": ("allegrolab/hubble-1b-500b_toks-perturbed-hf", "9add49d60f910f72e2e9364dd4ffafd4bc1437ab"),
}
MODEL_FILES = ("config.json", "generation_config.json", "special_tokens_map.json", "tokenizer.json",
               "tokenizer_config.json", "model.safetensors")
TOKENIZER_FILES = tuple(f for f in MODEL_FILES if f != "model.safetensors")  # a few MB, against 2.4 GB of weights
ITEMS = {
    "popqa": "3ce3e17040cfa0d529fe8e0e5d9a4242d37084c7",
    "winogrande-infill": "265f198ebb646d2aafdd5d0da33bf736c3fad14e",
    "winogrande-mcq": "2facaf7f4bcad29df5e47c8ffa1f2cdfc6771b9d",
    "mmlu": "c5b26750efeab779c9f985a269a61eb74f3a48ab",
    "hellaswag": "882a91363e8967272f87a8cc8c22275b0a782532",
    "piqa": "d9e66709b5d5c0ed773eace7f6836738317f21a0",
    "wikipedia": "f795a4ac2305b047b729a58b3faec17e0184aa07",
}


def _get(url, dest):
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk)
    part.replace(dest)
    return dest


def _published(repo, revision, name):
    """Size and sha256 the Hub publishes for a large file."""
    with urllib.request.urlopen(f"{HUB}/api/models/{repo}/tree/{revision}", timeout=60) as r:
        entry = next(e for e in json.load(r) if e["path"] == name)
    return entry["size"], entry["lfs"]["oid"]


def model(name):
    """Local folder of a model, with the weights checked once against the published hash."""
    repo, revision = MODELS[name]
    folder = DATA / "models" / name
    for f in MODEL_FILES:
        _get(f"{HUB}/{repo}/resolve/{revision}/{f}", folder / f)
    seal = folder / f"verified-{revision}"
    if not seal.exists():
        size, sha = _published(repo, revision, "model.safetensors")
        weights = folder / "model.safetensors"
        with open(weights, "rb") as f:
            got = hashlib.file_digest(f, "sha256").hexdigest()
        if (weights.stat().st_size, got) != (size, sha):
            raise RuntimeError(f"{weights} does not match the published file")
        seal.touch()
    return folder


def tokenizer(name):
    """Local folder of a model with its config and tokenizer files only, for code that needs the tokenizer and not
    the weights. It is the folder `model` uses, so files already there are reused and `model` later adds the weights."""
    repo, revision = MODELS[name]
    folder = DATA / "models" / name
    for f in TOKENIZER_FILES:
        _get(f"{HUB}/{repo}/resolve/{revision}/{f}", folder / f)
    return folder


def items(bench):
    stem = "passages_wikipedia" if bench == "wikipedia" else f"testset_{bench}"
    name = f"{stem}_nodup.jsonl.gz"
    return _get(f"{HUB}/datasets/allegrolab/{stem}/resolve/{ITEMS[bench]}/{name}", DATA / "items" / name)
