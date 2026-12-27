# Research plan: compression, skill and memorized answers

Written 2026-12-27, before any compressed model was scored. Revised the same day after an independent audit of
the first design. The only compressed scores that existed by then come from a rehearsal of the program on 62
PopQA items of the explore half at 4 bits. "What the audit changed" lists the differences.

## The three answers (research-depth)

1. **The idea in a sentence.** When a language model is compressed, every point of benchmark accuracy it
   loses can be split into memorized answers and skill, if some test items were put in its training data at
   random and the rest were not.
2. **Where the edge is.** The strongest known result says quantization forgets memorized text faster than
   capability (Sasi, arXiv 2607.25451). It compares exact 32-token recitation with perplexity, on different
   texts and different scales, and studies only text the model already recited. Wang and Bagci (2611.11695)
   show that what a model holds with a small margin fails first. Nobody has compared the two losses on the
   same task, items and scale with exposure assigned at random. The search of 2026-12-27 found no paper that
   compresses the Hubble models.
3. **What would move it.** The share of memorized advantage and the share of skill that survive each
   compression level, measured on the same benchmarks in the same units, with an interval on the difference.

## Why the Hubble models

Hubble (Wei et al., 2510.19811) trains two models on the same corpus. In the *perturbed* one, 8,001 items of
each benchmark were assigned at random to be inserted 0, 1, 4, 16, 64 or 256 times (4,000 / 1,429 / 1,429 /
714 / 286 / 143 items). The *standard* one saw none. Random assignment makes the dose-0 items a fair control.
Checked here: for all 48,006 items the label equals the number of inserted copies.

## Measures

For item *i* in model *m* under compression *c*, the **gap** is the logit of the right answer's token minus the
logit of a wrong answer's, at the first token where the two answers differ. Up to there both are the same text,
so one pass per question is enough, and a logit has no ceiling. Up to three wrong answers are averaged.

PopQA has no options. Its wrong answers are right answers to other questions about the same relation. From each
gap we subtract what the same two tokens get on average over the never-inserted questions about that relation.
A model that only knows which answers are common scores zero. WinoGrande and MMLU, whose answers are digits and
letters, are centred in the same way.

- **Skill** K(c): mean gap in the *standard* model, over all items. That model saw none of them.
- **Memory** M(c, d): the gap in the perturbed model minus the gap in the standard one, for items of dose d,
  minus the same difference for items of dose 0.
- **Kept**: K(c)/K(intact), and the plain mean over d = 16, 64 and 256 of M(c, d)/M(intact, d).
- **Main contrast**: memory kept minus skill kept.
- The same in accuracy minus chance, reported because benchmark users see accuracy. It is not the test:
  simulations show it favours memory when both lose the same share.

Intervals: bootstrap over items within each dose, the same draw for both models and all settings, 95%.

## Confounder that must be ruled out

Memorized answers are held more strongly, and damage may depend on strength alone. The **equal-strength check**
fits, on never-inserted items, the curve from intact gap to gap left, and applies it to each exposed item. What
exposed items keep beyond the curve, as a share of intact memory, is zero if origin does not matter. The curve
for one model uses the other model's gap as instrument, so that gaps that are large by luck do not pass for
skill. The check counts for a dose when at least half of its items are no stronger than the 99th percentile of
the never-inserted ones.

Simulations with known answers (`tests/test_analysis.py`): the main contrast is off by less than 1 point when
both parts lose the same share. The equal-strength check is off by less than 1 point within reach and by 5 to 9
points when under 30% of the items are.

## Reproduce the known result first

On inserted Wikipedia passages of the same models and doses, measure exact recitation (32 tokens after a
32-token prompt) and, on never-inserted passages, perplexity. If recitation falls faster than perplexity while
the same-scale contrast is null or reversed, the published selectivity comes from the measure.

## Settings

Pilot: round-to-nearest quantization in groups of 128 at 4 and 3 bits, and layerwise magnitude pruning at 30 and
50%. Embeddings and output head stay intact. If the pilot works: more levels, GPTQ, Wanda and the GGUF formats
people download, a second model pair, then the larger models.

**Primary setting of each family:** the one whose perplexity in the standard model, on never-inserted passages,
is closest to 1.25 times the intact value. Settings above 3 times are reported as collapse and left out.

## Pilot

It runs on the user's laptop, at no cost. The explore half only, one model pair (1B parameters, 100B training
tokens). PopQA and PIQA under every setting. HellaSwag, WinoGrande-MCQ and MMLU on the intact models only, with
fewer items, to learn whether they can measure skill at this size. Counts are in `config.json`.

The pilot answers three questions: which benchmarks are eligible, how wide the intervals are, and whether the
contrast is large enough to pursue. It confirms nothing.

## Rules fixed in advance

- Items are split in two halves by a hash of their id. All exploration uses the *explore* half. The *confirm*
  half is opened once, after the analysis code is frozen and audited.
- A benchmark is **eligible** when its intact skill and intact memory are both above zero (95% intervals). The
  list is frozen on the explore half. The others are reported, not dropped in silence.
- **Pooled contrast:** unweighted mean over the eligible benchmarks, at the primary setting of each family.
- Exclusions, all unrelated to dose: 17 PopQA items of the "color" relation (too few distinct answers), 68
  HellaSwag items whose inserted text was cut short, and items where no wrong answer can be told apart by its
  tokens. WinoGrande-infill is left out: its options differ before the part of the sentence that tests skill.
- Before the confirm half is opened: a check that PIQA and HellaSwag gaps do not come from the answer's wording
  alone, a PopQA contrast without the relations with few possible answers (sport, religion, country,
  occupation), and a power estimate from the pilot's variances.

## What counts as a breakthrough, and what ends the idea

- **Breakthrough:** on the confirm half, the pooled contrast at both primary settings has the same sign, exceeds
  10 points with an interval that excludes zero, has the same sign in every eligible benchmark, is not explained
  by strength (equal-strength check of the same sign, interval excluding zero, for the doses within reach), and
  repeats in a second model pair. Then a compressed model's score drop can be read as memory or skill.
- **Also a result:** the pooled interval lies within 10 points of zero at both primary settings. Compression would
  then treat memory and skill alike, against the published claim.
- **End of the idea:** fewer than two eligible benchmarks here and in the larger models, or signs that differ
  between benchmarks with no pattern that strength explains.

## What the audit changed

An independent reviewer simulated the first design (summed log-likelihoods, skill from the exposed model's
dose-0 items, a flip test matched on margin).

| First design | Problem | Now |
|---|---|---|
| Summed log-likelihood margin | Saturates: false advantage of 5 to 43 points for memory | Logit gap at the first differing token |
| Flip test at equal margin | Biased between -4.6 and +6.2 points | Equal-strength check |
| Skill from the exposed model | Includes interference from the insertions | Skill from the standard model; the old version is kept as a check |
| "Same sign in four of six benchmarks" | Happens 69% of the time by chance | One primary setting per family, defined pooling, 10-point threshold |
| Saved blocks without a content key | A changed run could reuse old scores | Key made from inputs, model revision and code |
| One model pair | No replication | A second pair is required for a breakthrough |

Two versions of the equal-strength check were discarded because they failed the simulations: strength groups (off
by 8 to 12 points) and matching weights (no solution in a third of the cases).

## Limits known now

One model family, English, exact-duplicate exposure, base models without instruction tuning. "Skill" means
performance on unseen items of the same benchmark, which for PopQA is knowledge learned from ordinary text. The
gap reads only the first token where answers differ, so it says less than a full answer would.
