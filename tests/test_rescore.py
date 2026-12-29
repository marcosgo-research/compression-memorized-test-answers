"""The second scoring of Appendix E (src/rescore.py), on a tiny random model: no published weights are loaded."""

import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

sys.path.insert(0, "src")
import by_layer
import compress
import fetch
import rescore
import score as S


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A folder like a published one, config.json and model.safetensors, with a Llama of about 50,000 parameters
    shaped like Hubble's (biases in the MLP, fewer key-value heads)."""
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("tiny")
    LlamaForCausalLM(LlamaConfig(vocab_size=500, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2, mlp_bias=True)).save_pretrained(path)
    return path


@pytest.mark.parametrize("condition", ["fp", "rtn4", "mag30"])
def test_built_model_is_the_one_the_run_uses(folder, condition):
    """The model read layer by layer must give, bit by bit, what from_pretrained and compress.apply give, as in run.py,
    also when it writes one token after another, and must hold no layer afterwards."""
    built, loaded = by_layer.build(folder, condition), LlamaForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()
    reader = compress.safe_open
    compress.apply(loaded, folder / "model.safetensors", condition)
    assert all(torch.equal(a, b) for a, b in zip(built.buffers(), loaded.buffers()))
    ids = torch.randint(0, 500, (3, 11), generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        assert torch.equal(built(ids).logits, loaded(ids).logits)
        first = [m(ids[:, :8], use_cache=True) for m in (built, loaded)]
        after = [m(ids[:, 8:9], past_key_values=o.past_key_values).logits for m, o in zip((built, loaded), first)]
        assert torch.equal(*after)
    assert {p.device.type for p in built.model.layers.parameters()} == {"meta"} and compress.safe_open is reader


def test_pick_takes_the_questions_read_last_and_a_random_draw():
    lengths = [5, 9, 2, 7, 2, 3, 8, 1, 6, 4]
    assert rescore.pick(lengths, 3, 0) == [2, 4, 7]  # the three shortest are read last
    assert rescore.pick(lengths, 0, 4) == sorted(random.Random(rescore.SEED).sample(range(10), 4))
    both = rescore.pick(lengths, 3, 4)
    assert set(both) == set(rescore.pick(lengths, 3, 0)) | set(rescore.pick(lengths, 0, 4)) and both == sorted(both)


def made_up_block(folder, tmp_path, n=40):
    """Questions of random tokens, scored as run.py scores a whole block, and saved as results/confirm is."""
    g = torch.Generator().manual_seed(2)
    pairs = []
    for k in range(n):
        length = int(torch.randint(3, 20, (1,), generator=g))
        ids = torch.randint(0, 500, (length,), generator=g).tolist()
        pairs.append((SimpleNamespace(uid=f"piqa:{k}"), (ids, [(length, 1 + k, 300 + k)])))
    rows = []
    for name, condition, bench, *_ in rescore.BLOCKS:
        model = LlamaForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()
        compress.apply(model, folder / "model.safetensors", condition)
        result = S.score(model, [p for _, p in pairs], [None] * n, [False] * n, batch_tokens=64)
        rows += [(name, condition, bench, i.uid, w, *gap) for (i, _), r in zip(pairs, result) for w, gap in enumerate(r)]
    pd.DataFrame(rows, columns=["model", "condition", "bench", "uid", "wrong", "gap", "centred"]).to_csv(
        tmp_path / "gaps.csv.gz", index=False)
    return pairs


@pytest.mark.parametrize("batch_tokens", [64, 1])
def test_scores_again_agree_with_the_saved_block(folder, tmp_path, monkeypatch, batch_tokens):
    """Another batch composition (or none) changes a gap by rounding only, and a changed saved gap is found."""
    pairs = made_up_block(folder, tmp_path)
    monkeypatch.setattr(rescore, "questions", lambda tok, items_csv, bench: pairs)
    blocks = [(m, c, b, 6, 6, what) for m, c, b, _, _, what in rescore.BLOCKS]
    t = rescore.run(blocks, tmp_path, tmp_path / "rescore.csv", batch_tokens, folder_of=lambda name: folder, tok="unused")
    assert t.equals(pd.read_csv(tmp_path / "rescore.csv"))
    assert t.groupby("block")["uid"].nunique().to_dict() == {
        what: len(rescore.pick([len(p[0]) for _, p in pairs], 6, 6)) for *_, what in rescore.BLOCKS}
    assert (t["saved"].abs() > 1e-3).all() and t["difference"].abs().max() < 1e-4
    # Each block is compared with its own setting: 4 bits moves the gaps far more than rounding does
    by_block = t.pivot(index=["uid", "wrong"], columns="block", values="saved")
    assert (by_block.iloc[:, 0] - by_block.iloc[:, 1]).abs().max() > 100 * t["difference"].abs().max()

    gaps = pd.read_csv(tmp_path / "gaps.csv.gz")
    first = t.iloc[0]
    gaps.loc[(gaps["uid"] == first["uid"]) & (gaps["model"] == first["model"]), "gap"] += 0.01
    gaps.to_csv(tmp_path / "gaps.csv.gz", index=False)
    t = rescore.run(blocks, tmp_path, tmp_path / "rescore.csv", batch_tokens, folder_of=lambda name: folder, tok="unused")
    assert t["difference"].abs().max() == pytest.approx(0.01, abs=1e-4)


def test_appendix_samples_have_119_and_80_questions():
    """The published PIQA block of the main test, read with the run's tokenizer (config and tokenizer files only)."""
    tok = AutoTokenizer.from_pretrained(fetch.tokenizer("1b-100b-perturbed"))
    pairs = rescore.questions(tok, Path("results/confirm/items.csv"), "piqa")
    assert len(pairs) == 2543
    lengths = [len(p[0]) for _, p in pairs]
    assert [len(rescore.pick(lengths, last, drawn)) for _, _, _, last, drawn, _ in rescore.BLOCKS] == [119, 80]
