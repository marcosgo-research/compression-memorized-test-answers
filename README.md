# Four-Bit Rounding Weakens Memorized Test Answers: Still Picked from a Few Options, Less Often Written Out

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25794928.svg)](https://doi.org/10.5281/zenodo.25794928)

**Author:** Marcos Elías Gómez Osorio (independent researcher, Barranquilla, Colombia; Systems Engineering)

When a language model is compressed, does it lose memorized test answers faster than what it shares with models that never
saw the test? This repository measures both on one scale, in three 1B models of the [Hubble suite](https://arxiv.org/abs/2510.19811)
that had test questions inserted in their training text a random number of times, and two that had none. The article is
`paper.pdf` (source: `paper.tex`).

- 4-bit rounding and 30% pruning weaken memorized answers more than the preferences that models share. About half of the difference
  also appears on questions never inserted, in preferences that the exposed models have and the standard models lack.
- How much accuracy is lost depends on how the answer is asked for. On the same PopQA questions, 4-bit rounding leaves 1.01, 0.95 and
  0.76 of the accuracy that 16 to 256 copies add when the model picks among four answers, and 0.71, 0.67 and 0.41 when it writes
  the answer.
- Of five rules fixed before the main test, three passed and two failed. By the rule of the further test on written answers, most of the
  added accuracy stays in two of the three models, and in the third it cannot be told. In the first two this rests on the questions
  copied 256 times: with 16 and 64 copies about half stays.

## Contents

| Path | What it is |
|---|---|
| `docs/plan_investigacion.md` | Research plan with its history: rules as first written, corrections, discarded analyses |
| `docs/plan_escritura.md`, `docs/tangentes.md` | Writing plan, and ideas left aside |
| `run.py`, `src/` | Scoring (`score.py`, `compress.py`), rules (`confirm.py`, `leaning.py`), later checks (`after.py`, `checks.py`, `rescore.py`, with `by_layer.py`), written answers (`write.py`, `written.py`) and their checks (`written_checks.py`, `write_again.py`), exploratory stage (the rest) |
| `configs/` | The settings of each run: `pilot.json`, `third.json`, `second.json` (exploratory stage), `confirm.json` (main test) and `written.json` (written answers). `run.py` reads `config.json` when it is given no file |
| `results/confirm/` | Main test: every score (`gaps.csv.gz`), estimates, verdicts (`verdicts.csv`) and later checks (`after.csv`, `checks.csv`, `rescore.csv`) |
| `results/written/` | Written answers: every text (`answers.csv.gz`), estimates (`written.csv`), the outcome of the rule (`verdict.csv`) and later checks (`checks.csv`, `written_again.csv`) |
| `results/pilot/`, `results/third/`, `results/second/` | Exploratory stage |
| `tables/`, `figs/` | Scripts and output of every table, figure and other number of the text (`tables/text_numbers.txt`; those of the independent check of rule 3 are in `review/main_test/`) |
| `review/main_test/`, `review/written/` | Code and output of the independent recomputations: the main test (`base.py` says how to run it), and the written answers (`report.md`) |
| `tests/` | Tests, and simulations of the rules |
| `data/SOURCES.md` | Models and questions used, with their fixed revisions. None is copied here |

Code: MIT licence (`LICENSE-CODE`). Article, figures, tables and results: see `LICENSE-TEXT`. To cite: `CITATION.cff`, or https://doi.org/10.5281/zenodo.25794928.

## Reproduce

With [uv](https://docs.astral.sh/uv/) and Python 3.12, from the root. `uv.lock` fixes every package version.

**From the saved scores.** Each line takes seconds to a few minutes. The first one downloads the PopQA questions and the
tokenizer files, about 5 MB, the first time. No model weights are needed.

```sh
uv run --locked python -X utf8 src/confirm.py results/confirm out/   # main test: estimates and verdicts, written to out/
uv run --locked python -X utf8 src/after.py results/confirm          # later checks: writes results/confirm/after.csv
uv run --locked python -X utf8 src/checks.py results/confirm         # checks asked for by the review: writes checks.csv in results/confirm and results/pilot
uv run --locked python -X utf8 src/written.py results/written        # written answers: written.csv and verdict.csv in results/written
uv run --locked python -X utf8 src/written_checks.py results/written # their later checks: results/written/checks.csv
uv run --locked python -X utf8 tables/make_tables.py                 # tables/*.tex
uv run --locked python -X utf8 tables/text_numbers.py > tables/text_numbers.txt
uv run --no-project --python 3.12 figs/figures.py                    # figs/, with its own fixed versions: matplotlib 3.11.2, numpy 2.6.0, pandas 3.1.2
uv run --locked python -X utf8 -m pytest -q                          # tests: they download the questions and tokenizer files, not the weights
```

The exploratory stage, from its saved scores. The first three lines write to `out/`. The last four write into the folder
they read, as listed.

```sh
uv run --locked python -X utf8 src/analysis.py results/pilot out/pilot
uv run --locked python -X utf8 src/third.py results/pilot results/third out/third
uv run --locked python -X utf8 src/second.py results/pilot results/third results/second out/second
uv run --locked python -X utf8 src/explore.py results/pilot                                       # results/pilot/explore.csv
uv run --locked python -X utf8 src/explore_third.py results/pilot results/third                   # results/third/explore_third.csv
uv run --locked python -X utf8 src/explore_second.py results/pilot results/third results/second   # results/second/explore_second.csv
uv run --locked python -X utf8 src/leaning.py results/pilot results/third results/second          # results/second/leaning.csv
```

**Scoring again from the published models.** `run.py` downloads each model it needs once, 2.36 GB each, into
`~/.cache/compression-skill-vs-memory` (or the folder in `$CSM_DATA`). The main test uses five models, 11.8 GB in total. The
exploratory stage adds a sixth. On Windows a run waits until 6 GB of memory
are free (5 GB for the written answers), and the two scripts that repeat samples until 2.5 GB are. The main test took about 12 hours on a laptop CPU with 6
threads. Each finished block of scores is kept in the same folder, so a stopped run resumes where it was. Each run writes
`results/<name>/`, in this order:

```sh
uv run --locked python -X utf8 run.py configs/pilot.json     # results/pilot/: the first exposed model and its standard twin
uv run --locked python -X utf8 run.py configs/third.json     # results/third/: two models that never saw the questions
uv run --locked python -X utf8 run.py configs/second.json    # results/second/: the second exposed model
uv run --locked python -X utf8 run.py configs/confirm.json   # results/confirm/: the main test, five models
uv run --locked python -X utf8 src/rescore.py                # Appendix E: 119 and 80 questions scored again, results/confirm/rescore.csv
uv run --locked python -X utf8 run.py configs/written.json   # results/written/: the five models write their answers, about 8 hours
uv run --locked python -X utf8 src/write_again.py            # Appendix E: 617 answers written again, results/written/written_again.csv
```

## Notes

The printouts of `src/confirm.py` and `src/analysis.py` use the old labels "memory goes first" and "memorized answers go first".
They are names of outcomes of the rules. They do not say that one kind of answer is lost before the other.

The git history dates each step. The rules of the main test are in commits `be90814` (27 December 2026, 21:25) and `11614cb`
(21:36), times in UTC-5. The first block of scores of the reserved half was saved at 21:57 the same day, by the time of its
file in the data folder. The scores entered the history in `74d59c6` (28 December, 18:26). The rule of the written answers is in
`7e390aa` (28 December), before any answer to the reserved half was written.
