# Zenodo metadata

The DOI comes from the GitHub release `v1.0` through the Zenodo integration. Zenodo reads `CITATION.cff`; check these fields on the record and correct them there if they differ.

- **Resource type:** Software (the repository: paper, code, scores and results)
- **Title:** Four-Bit Rounding Weakens Memorized Test Answers: Still Picked from a Few Options, Less Often Written Out
- **Creator:** as in `creators.json`: Type *Person*; Family name `Gómez Osorio`; Given names `Marcos Elías`; Affiliation `Investigador independiente`; ORCID `0009-0004-7032-290X`. No role.
- **Version:** v1.0
- **Language:** English
- **Licences:** MIT for the code, CC BY 4.0 for the article, figures, tables and results (`LICENSE-CODE`, `LICENSE-TEXT`)
- **Keywords:** language models; memorization; quantization; pruning; benchmark contamination
- **Description:**

> Paper, code, scores and results. Raw model weights and benchmark questions are not redistributed: `data/SOURCES.md` lists them with their fixed revisions. README.md gives the exact commands.
>
> Abstract: When a language model is compressed and loses a point on a benchmark, the score does not say whether it lost memorized test answers or something it shares with models that never saw the test. Both losses are measured here on one scale, in three 1B-parameter Hubble models whose training text held questions of PopQA and PIQA inserted a random number of times, and in two models trained without them. Of five rules fixed before the reserved half of the questions was scored, three passed and two, on whether a side effect of the inserted answers outlasts other changes, failed. Memorized answers weaken more. After 4-bit rounding they keep 69% to 75% of their advantage in logits, and the preferences that the models share keep 96%. Pruning 30% of the weights gives the same contrast. In checks added later, the difference remains at equal initial strength, and about half of it, in the mean of both tests, also appears on questions never inserted, in preferences that the models trained without the test lack. How much accuracy is lost depends on how the answer is asked for. Of the PopQA accuracy that 16 to 256 copies of a question add, 4-bit rounding leaves 76% or more when the model picks among four answers, and 41% to 71% when it writes the answer. By a further rule, fixed before those answers were written, most of the written gain stays in two models, and in the third it cannot be told. In those two this rests on the questions copied 256 times: with 16 and 64 copies about half stays. A small drop in a multiple-choice score after rounding is therefore no sign that the score was clean, or that the model can still write what it memorized.

## Related works

| Relation | Identifier | Scheme | Resource type |
|---|---|---|---|
| Is supplemented by | `https://github.com/marcosgo-research/compression-memorized-test-answers` | URL | Software |
| Is derived from | `arXiv:2510.19811` (the Hubble suite) | arXiv | Publication / Preprint |
| References | `10.5281/zenodo.25078669` (Leak rate is not inflation) | DOI | Dataset |
