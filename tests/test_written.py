import sys

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, "src")
import write
import written
from confirm import EXPOSED, SETTINGS


class Letters:
    """A tokenizer of single characters."""
    abc = "\nabcdefghijklmnopqrstuvwxyz ?:"
    eos_token_id = len(abc)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self.abc.index(ch) for ch in text]}

    def decode(self, ids):
        return "".join(self.abc[i] for i in ids)


def test_right_reads_the_forms_as_the_suite_does():
    forms = ["association football", "football", "soccer"]
    assert write.right(" Association football\nQuestion: next", forms) == (True, True, True)
    assert write.right(" the Football, played in London", forms) == (True, False, True)
    assert write.right(" footballer", forms) == (False, False, False)  # whole words
    assert write.right("\xa0He plays soccer.", forms) == (False, False, True)
    assert write.right("", forms) == (False, False, False)
    assert write.right(" anything", ["", "the"]) == (False, False, False)  # a form that is empty once cleaned matches nothing


def test_a_batch_writes_what_one_question_alone_does_and_what_plain_greedy_decoding_does():
    torch.manual_seed(1)
    tok = Letters()
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok.abc) + 1, hidden_size=32, intermediate_size=64,
                                         num_hidden_layers=2, num_attention_heads=4)).eval()
    rng = np.random.default_rng(0)
    asked = ["".join(rng.choice(list(tok.abc[1:27]), n)) for n in rng.integers(3, 7, 60)]
    # New lines have to be likely, or no answer would end before the limit and leave the batch
    with torch.no_grad():
        model.lm_head.weight[0] *= 3
    seen = []
    batch = write.answers(model, tok, asked, batch=16, longest=12, tick=seen.append)
    assert sum(seen) == 60
    assert batch == write.answers(model, tok, asked, batch=1, longest=12)
    assert len({len(t) for t in batch}) > 2, "every answer has the same length, so nothing left the batch"
    for q, text in zip(asked, batch):
        ids, said = tok(q)["input_ids"], []
        while len(said) < 12:
            t = int(model(torch.tensor([ids + said])).logits[0, -1].argmax())
            if t == tok.eos_token_id:
                break
            said.append(t)
            if "\n" in tok.decode(said).lstrip():
                break
        assert text == tok.decode(said)


@pytest.fixture(scope="module")
def simulated():
    """Written answers in which copies add 40 points intact, 30 at 4 bits and 10 under pruning."""
    rng = np.random.default_rng(3)
    dose = np.repeat([0, 16, 64, 256], [8000, 4000, 4000, 4000])
    left = dict(zip(SETTINGS, (0.4, 0.3, 0.1)))
    columns, strength = {}, {}
    for name, (model, standard, _) in EXPOSED.items():
        for c in SETTINGS:
            columns[model, c] = (rng.random(len(dose)) < 0.2 + left[c] * (dose > 0)).astype(float)
            columns.setdefault((standard, c), (rng.random(len(dose)) < 0.15).astype(float))
            strength[model, c] = 10 * left[c] * (dose > 0) + rng.normal(size=len(dose))
            strength.setdefault((standard, c), rng.normal(size=len(dose)))
    x = pd.DataFrame(columns)
    x.columns = pd.MultiIndex.from_tuples(x.columns)
    right = pd.concat({r: x for r in written.READINGS}, axis=1)
    gap = pd.DataFrame(np.where(x > 0, 1.0, -1.0), columns=x.columns)
    centred = pd.DataFrame(strength)
    centred.columns = pd.MultiIndex.from_tuples(centred.columns)
    return written.table(right, {"gap": gap, "centred": centred}, dose, draws=200)


def test_table_finds_what_was_put_in(simulated):
    t = simulated.query("copies == '16 to 256' and reading == 'starts'").set_index(["who", "condition", "quantity"])
    for name in EXPOSED:
        assert t.loc[(name, "fp", "added"), "value"] == pytest.approx(0.4, abs=0.04)
        assert t.loc[(name, "rtn4", "share kept"), "value"] == pytest.approx(0.75, abs=0.06)
        assert t.loc[(name, "mag30", "share kept"), "value"] == pytest.approx(0.25, abs=0.1)
        d = t.loc[(name, "rtn4", "share kept, minus strength")]
        assert d["lo"] < 0 < d["hi"]
    never = simulated.query("copies == '0' and reading == 'starts' and quantity == 'added' and condition == 'fp'")
    assert np.allclose(never["value"], 0.05, atol=0.04)


def test_the_choice_is_the_same_measure_on_other_marks(simulated):
    same = simulated.query("quantity == 'share kept, minus choice'")
    assert np.allclose(same[["value", "lo", "hi"]], 0)


def test_verdict(simulated):
    assert set(written.verdict(simulated)["most stays"]) == {"yes"}
    assert set(written.verdict(simulated, "mag30")["most stays"]) == {"no"}
    few = simulated.assign(lo=np.where(simulated["quantity"] == "added", 0.01, simulated["lo"]))
    assert set(written.verdict(few)["most stays"]) == {"too few points to follow"}


def test_fast_resamples_follow_the_law_of_the_slow_ones():
    import confirm
    import written_checks
    n, draws = 40, 4000
    fast = written_checks.redraw(n, draws, np.random.default_rng(1))
    slow = confirm.resample({0: np.arange(n)}, draws, np.random.default_rng(2))[0][1:]
    assert fast.shape == (draws, n) and np.allclose(fast.sum(1), 1)
    x = np.random.default_rng(3).normal(size=n)
    assert abs((fast @ x).std() / (slow @ x).std() - 1) < 0.05
    assert abs((fast @ x).mean() - x.mean()) < 0.02


def test_first_words_shared_counts_from_the_start():
    import written_checks
    forms = ["Harold Lloyd", "Harold Clayton Lloyd"]
    assert written_checks.first_words_shared(" Harold Becker\n", forms) == 1
    assert written_checks.first_words_shared(" The Harold Clayton\n", forms) == 2
    assert written_checks.first_words_shared(" Ken Hughes\n", forms) == 0


def test_turned_counts_every_question_once():
    import confirm
    import written_checks
    rows = {16: np.arange(6), 64: np.arange(6, 8)}
    was, now = np.array([1, 1, 1, 0, 0, 0, 1, 1.0]), np.array([1, 0, 1, 1, 0, 0, 0, 0.0])
    w = confirm.resample(rows, 3000, np.random.default_rng(0))
    share, gone, before = written_checks.turned(was, now, rows, w)
    assert (share[0], gone, before) == (pytest.approx(3 / 5), 3, 5)  # one of three with 16 copies, two of two with 64
    assert np.nanmean(share[1:]) == pytest.approx(3 / 5, abs=.03)


def test_first_token_of_an_accepted_form():
    import written_checks

    class Tok:  # one token per word
        def __call__(self, x, add_special_tokens):
            return {"input_ids": [t.split() for t in x] if isinstance(x, list) else x.split()}

    said = pd.DataFrame([("a", "m", "fp", " Harold Becker\n"), ("a", "m", "rtn4", " Ken Hughes\n"), ("b", "m", "fp", ""), ("b", "m", "rtn4", " soccer")],
                        columns=["uid", "model", "condition", "text"])
    t = written_checks.first_tokens(said, {"a": ["Harold Lloyd"], "b": ["association football", "soccer"]}, Tok())
    assert t["m", "fp"].tolist() == [1, 0] and t["m", "rtn4"].tolist() == [0, 1]


def test_net_loss_counts_the_answers_that_turn_right():
    import written_checks
    was, now = np.array([1, 1, 1, 1, 0, 0.0]), np.array([1, 1, 0, 0, 1, 0.0])
    rows = {0: np.array([0, 1, 2]), 16: np.array([3, 4, 5])}
    w = {d: np.full((1, 3), 1 / 3) for d in rows}
    assert written_checks.net_loss(was, now, rows, w)[0] == pytest.approx(1 - 3 / 4)
    share, won, wrong = written_checks.turned(1 - was, 1 - now, rows, w)
    assert (won, wrong) == (1, 2) and share[0] == pytest.approx(1 / 2)
