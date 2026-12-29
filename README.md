# Compression weakens memorized test answers but keeps most of the inflated score

**Author:** Marcos Elías Gómez Osorio (independent researcher, Barranquilla, Colombia; Ingeniería de Sistemas)

When a language model is compressed, does it lose real skill or memorized answers? This repository measures both on one scale, in
three 1B models of the [Hubble suite](https://arxiv.org/abs/2510.19811) that had test questions inserted in their training text a random
number of times, and two that had none. The article is `paper.pdf` (source: `paper.tex`).

- 4-bit rounding and 30% pruning weaken memorized answers more than the preferences that models share. About half of the difference
  is not special to memorization.
- The score hides it: at 4 bits the accuracy that memorized answers add goes from 31 to 30, 31 to 29 and 18 to 14 points.
- Of five rules fixed before the main test, three passed and two failed.

## Contents

| Path | What it is |
|---|---|
| `docs/plan_investigacion.md` | Research plan with its history: rules as first written, corrections, discarded analyses |
| `docs/plan_escritura.md`, `docs/tangentes.md` | Writing plan, and ideas left aside |
| `run.py`, `config.json`, `src/` | Scoring (`score.py`, `compress.py`), rules (`confirm.py`, `leaning.py`), later checks (`after.py`), exploratory stage (the rest) |
| `results/confirm/` | Main test: every score (`gaps.csv.gz`), estimates, verdicts (`verdicts.csv`) and later checks (`after.csv`) |
| `results/pilot/`, `results/third/`, `results/second/` | Exploratory stage |
| `tables/`, `figs/` | Scripts and output of every table, figure and other number of the text (`tables/text_numbers.txt`) |
| `review/main_test/` | Code and output of the independent recomputation |
| `tests/` | Tests, and simulations of the rules |

## Reproduce

With [uv](https://docs.astral.sh/uv/), from the root. The first three lines use only the saved scores and take a few minutes (the first
also downloads the questions and one model, about 2 GB, the first time).

```sh
uv run --locked python -X utf8 src/confirm.py results/confirm out/     # estimates and verdicts
uv run --locked python -X utf8 src/after.py results/confirm            # later checks
uv run --locked python -X utf8 tables/make_tables.py && uv run --locked python -X utf8 tables/text_numbers.py && uv run --no-project figs/figures.py
uv run --locked pytest -q                                              # tests
uv run --locked python run.py                                          # scores again from the published models: hours on a laptop
```
