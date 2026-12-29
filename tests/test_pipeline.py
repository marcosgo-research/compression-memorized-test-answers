import collections
import sys

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

sys.path.insert(0, "src")
import compress
import fetch
import items as I
import laptop
import score as S


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(fetch.tokenizer("1b-100b-perturbed"))


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=500, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=4)).eval()


@pytest.mark.parametrize("bench", I.BENCHMARKS)
def test_gold_option_is_the_inserted_text(bench):
    """The gold option must rebuild the text that was inserted in training, or dose would mean nothing."""
    its = I.load(bench)
    assert len(its) == {"popqa": 7984, "hellaswag": 7933}.get(bench, 8001)
    assert len({i.uid for i in its}) == len(its)
    assert all("".join(i.options[i.gold]) == i.extra["text"] for i in its)
    same = [i for i in its for k, o in enumerate(i.options) if k != i.gold and o == i.options[i.gold]]
    assert len(same) / len(its) < 0.005, len(same)


def test_halves_balance_doses():
    n = collections.Counter((i.dose, i.half) for i in I.load("piqa"))
    for d in I.DOSES:
        a, b = n[d, "explore"], n[d, "confirm"]
        assert abs(a - b) < 4 * (a + b) ** 0.5


def test_rtn_error_bound_and_levels():
    w = torch.randn(64, 300)
    for bits in (3, 4, 8):
        q = compress.rtn(w, bits)
        assert q.shape == w.shape
        assert max(len(torch.unique(q[r, :128])) for r in range(64)) <= 2 ** bits
        span = w[:, :128].amax(1).clamp(min=0) - w[:, :128].amin(1).clamp(max=0)
        assert ((q - w)[:, :128].abs().amax(1) <= span / (2 ** bits - 1) * 1.01).all()
    err = [float((compress.rtn(w, b) - w).norm()) for b in (8, 4, 3)]
    assert err == sorted(err)


def test_magnitude_removes_the_smallest():
    w = torch.randn(50, 80)
    p = compress.magnitude(w, 0.5)
    assert abs((p == 0).float().mean() - 0.5) < 1e-3
    assert w[p == 0].abs().max() <= w[p != 0].abs().min()


@pytest.mark.parametrize("bench", I.BENCHMARKS)
def test_probe_reads_where_right_and_wrong_answers_part(tok, bench):
    its = [i for i in I.load(bench) if i.half == "explore"][:300]
    used = 0
    for i in its:
        p = S.probe(tok, i)
        if p is None:
            continue
        used += 1
        ids, reads = p
        whole = tok("".join(i.options[i.gold]), add_special_tokens=False)["input_ids"]
        wrong = [tok("".join(o), add_special_tokens=False)["input_ids"] for k, o in enumerate(i.options) if k != i.gold]
        assert ids == whole[: len(ids)] and len(reads) <= S.N_WRONG
        for at, g, w in reads:
            assert whole[at] == g != w
            assert any(x[: at + 1] == whole[:at] + [w] for x in wrong)
    assert used >= 0.98 * len(its)


def test_gaps_match_one_question_at_a_time(tiny):
    """Batching, padding and centring must give what a plain pass over each question gives."""
    g = torch.Generator().manual_seed(1)
    probes = [(torch.randint(0, 500, (n,), generator=g).tolist(), [(n, 1, 2), (n, 1, 3 + n)]) for n in (3, 9, 5, 12, 7)]
    reference = [True, True, True, False, False]
    got = S.score(tiny, probes, ["r"] * 5, reference, batch_tokens=20)
    with torch.no_grad():
        logits = [tiny(torch.tensor([ids])).logits[0, -1].double() for ids, _ in probes]
    for i, (_, reads) in enumerate(probes):
        usual = torch.stack([x for j, x in enumerate(logits) if reference[j] and j != i]).mean(0)
        for (gap, centred), (_, right, wrong) in zip(got[i], reads):
            assert gap == pytest.approx(float(logits[i][right] - logits[i][wrong]), abs=1e-4)
            assert centred == pytest.approx(gap - float(usual[right] - usual[wrong]), abs=1e-4)
    plain = S.score(tiny, probes, [None] * 5, reference, batch_tokens=20)
    assert all(gap == centred for r in plain for gap, centred in r)


def test_recite_agrees_with_greedy_generation(tiny):
    prompt = torch.randint(0, 500, (1, 32), generator=torch.Generator().manual_seed(2))
    text = tiny.generate(prompt, max_new_tokens=16, do_sample=False, eos_token_id=None)[0].tolist()
    changed = text[:-1] + [(text[-1] + 1) % 500]
    (ll, exact), (_, other) = S.recite(tiny, [text, changed], batch_tokens=64)
    assert (exact, other) == (1, 0)
    with torch.no_grad():
        logp = tiny(torch.tensor([text])).logits[0, :-1].log_softmax(-1)
    assert ll == pytest.approx(float(logp.gather(1, torch.tensor(text[1:])[:, None]).mean()), abs=1e-4)


@pytest.mark.parametrize("reader", [compress.safe_open, laptop.Weights])
def test_apply_always_starts_from_the_file(tiny, tmp_path, monkeypatch, reader):
    monkeypatch.setattr(compress, "safe_open", reader)
    before = {n: p.detach().clone() for n, p in tiny.named_parameters()}
    save_file(before, tmp_path / "w.safetensors")
    assert compress.apply(tiny, tmp_path / "w.safetensors", "mag50") > 0.1
    changed = {n for n, p in tiny.named_parameters() if not torch.equal(p, before[n])}
    assert changed and all("proj" in n for n in changed) and len(changed) == 2 * 7
    assert compress.apply(tiny, tmp_path / "w.safetensors", "rtn4") > 0
    assert compress.apply(tiny, tmp_path / "w.safetensors", "fp") == 0
    assert all(torch.equal(p, before[n]) for n, p in tiny.named_parameters())


def test_the_low_memory_reader_returns_the_same_tables(tmp_path):
    g = torch.Generator().manual_seed(3)
    tables = {f"{t}".split(".")[1] + str(n): torch.randn(n, 7, generator=g).to(t)
              for t in laptop.TYPES.values() for n in (1, 40)}
    path = tmp_path / "w.safetensors"
    save_file(tables, path)
    with compress.safe_open(path, "pt") as old, laptop.Weights(path, "pt") as new:
        for name, table in tables.items():
            a, b = old.get_tensor(name), new.get_tensor(name)
            assert a.dtype == b.dtype == table.dtype and torch.equal(a, b) and torch.equal(b, table)
    (tmp_path / "short.safetensors").write_bytes(path.read_bytes()[:-5])
    with laptop.Weights(tmp_path / "short.safetensors") as short, pytest.raises(EOFError):
        for name in tables:
            short.get_tensor(name)


def fake_download(asked):
    def get(url, dest):
        asked.append(url.rsplit("/", 1)[1])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("{}")
        return dest
    return get


def test_tokenizer_fetches_no_weights(tmp_path, monkeypatch):
    """Code that needs only the tokenizer gets the config and tokenizer files, in the folder fetch.model uses."""
    asked = []
    monkeypatch.setattr(fetch, "DATA", tmp_path)
    monkeypatch.setattr(fetch, "_get", fake_download(asked))
    assert fetch.tokenizer("1b-100b-standard") == tmp_path / "models" / "1b-100b-standard"
    assert asked == list(fetch.TOKENIZER_FILES) and "model.safetensors" not in asked


def test_model_still_fetches_everything(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(fetch, "DATA", tmp_path)
    monkeypatch.setattr(fetch, "_get", fake_download(asked))
    folder = tmp_path / "models" / "1b-100b-standard"
    folder.mkdir(parents=True)
    (folder / f"verified-{fetch.MODELS['1b-100b-standard'][1]}").touch()  # skips the hash of the fake weights
    assert fetch.model("1b-100b-standard") == folder and asked == list(fetch.MODEL_FILES)


def test_tokenizer_reuses_the_files_already_there(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "DATA", tmp_path)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda *a, **k: pytest.fail("downloaded again"))
    folder = tmp_path / "models" / "1b-100b-standard"
    folder.mkdir(parents=True)
    for f in fetch.TOKENIZER_FILES:
        (folder / f).write_text("{}")
    assert fetch.tokenizer("1b-100b-standard") == folder
