# Research plan: compression, skill and memorized answers

Written 2026-12-27, before any compressed model was scored. Revised the same day after an independent audit of
the first design. The only compressed scores that existed by then come from a rehearsal of the program on 62
PopQA items of the explore half at 4 bits. "What the audit changed" lists the differences.
A second audit, on 2026-12-27 while the pilot was running, changed the estimators again. By then the pilot had
scored only the intact exposed model. The rehearsal's 62 items at 4 bits had been seen by the author of the code
and by the reviewer.

## The three answers (research-depth)

1. **The idea in a sentence.** When a language model is compressed, what weakens in its answers can be split
   into memorized answers and skill, if some test items were put in its training data at random and the rest
   were not.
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

- **Memory** M(c): the gap in the exposed (perturbed) model minus the gap in the standard one, for inserted
  items, minus the same difference for items of dose 0. It is averaged over doses 16, 64 and 256, each with the
  same weight. **Memory kept** is M(c)/M(intact). Strong doses count more in this ratio of means; the ratio for
  each dose is shown beside it.
- **Skill kept**: on dose-0 items, cov(exposed model's gap under c, standard model's intact gap) divided by
  cov(exposed model's intact gap, standard model's intact gap). It is the share of what both models know in
  common that the exposed model still has.
- **Main contrast**: memory kept minus skill kept. Both are read in the exposed model. A model that simply loses
  more than the other gives zero, and so does a constant added to every gap.
- **Same-facts contrast**: the same, with each fact weighted in memory as it is in skill. Skill counts a fact by
  how well both models know it, while random insertion spreads memory over common and rare facts alike. If
  compression harms rare facts more, whatever the source of the answer, the main contrast blames memory and this
  one does not. The weight is s(s - mean of s over dose 0), where s is the standard model's intact gap.
- **Two older definitions of skill** (mean gap of unseen items in each model) are reported. If the contrast
  changes sign with them, nothing is claimed.
- **Model difference**: skill kept in the exposed model minus the same in the standard one. It shows whether the
  two models react differently to compression.
- **Noise**: the change in unseen items that is neither. Noise alone lowers accuracy with skill and memory
  intact, so a drop in a benchmark score has three parts, and the claim is about the first two only.
- Accuracy minus chance is reported because benchmark users see accuracy. It is not the test.

Intervals: bootstrap over items within each dose, the same draw for both models and all settings, 95%.

## Confounder that must be ruled out

Memorized answers are held more strongly, and damage may depend on strength alone. The **equal-strength check**
fits, on the exposed model's dose-0 items, the curve from intact gap to gap left, and applies it to its exposed
items. What they keep beyond the curve, as a share of their memory, is zero if origin does not matter. Exposed
items stronger than the 99th percentile of the unseen ones are left out, and at least 100 must remain.

A gap can also be large by luck (the part the other model does not share), and compression may remove luck
first. Two fits treat this differently: a piecewise-linear curve that controls for luck, and a smooth curve that
uses the standard model's gap as instrument. Both must agree.

Simulations with known answers (`tests/test_analysis.py`), with the pilot's item counts:

- Main contrast when origin is irrelevant: off by less than 1.5 points in eight cases, among them models that
  react differently, shifted gaps, heavy tails and pure noise.
- Equal-strength check: off by less than 2 points with normal tails and 5 with heavy ones.
- Same-facts contrast: off by less than 6 points when rare and common facts keep 0.4 and 0.9 (or the reverse).

**The full decision rule** on whole simulated studies (`tests/decision_rates.py`: PopQA and PIQA pooled, 40 studies
per case, 100 bootstrap draws). With 40 studies, a rate of 0% is compatible with a true rate of up to 9%.

| Simulated truth | Verdicts |
|---|---|
| Rare facts keep 0.4, common 0.9, origin irrelevant | open 95%, "memory goes first" 5% (false) |
| Rare facts keep 0.9, common 0.4 | open 98%, "skill goes first" 2% (false) |
| Rare facts keep 0.4, common 0.9, and luck fades | open 98%, "memory goes first" 2% (false) |
| Exposed model keeps 0.6, standard 0.8, heavy tails | open 62%, "no difference" 38% |
| Weak answers fail first, luck fades, heavy tails | open 100% |
| Strong answers lose more | open 100% |
| Weak answers fail first and memory loses 0.2 more | open 100% |
| Memory keeps 0.5, skill 0.7 | "memory goes first" 98%, open 2% |
| The same with double noise and fading luck | "memory goes first" 48%, open 52% |
| Memory keeps 0.7, skill 0.5 | "skill goes first" 100% |
| Both keep 0.7 | "no difference" 98%, open 2% |

The study can therefore detect differences of about 20 points. The reviewer found that with 0.6 against 0.7,
exactly on the 10-point margin, the right verdict comes out 12% of the time.

**Luck.** If compression removes luck first, memory looks tougher than it is. The analysis measures it and withholds
"skill goes first" when luck fades faster than skill by over 10 points. In the rehearsal (48 unseen items, 4 bits)
luck kept 0.63 and skill 0.97. If the pilot repeats that, "skill goes first" cannot be tested, and the article
must say so.

## Reproduce the known result first

On inserted Wikipedia passages of the same models and doses, measure exact recitation (32 tokens after a
32-token prompt) and, on never-inserted passages, perplexity. If recitation falls faster than perplexity while
the same-scale contrast is null or reversed, the published selectivity comes from the measure.

## Settings

Pilot: round-to-nearest quantization in groups of 128 at 4 and 3 bits, and layerwise magnitude pruning at 30 and
50%. Embeddings and output head stay intact. If the pilot works: more levels, GPTQ, Wanda and the GGUF formats
people download, a second model pair, then the larger models.

**Primary setting of each family:** the one whose perplexity in the standard model, on never-inserted passages,
is closest to 1.25 times the intact value, provided it lies between 1.1 and 1.6. A family with none in that band
has no primary setting. Settings above 3 times are reported as collapse.

## Pilot

It runs on the user's laptop, at no cost. The explore half only, one model pair (1B parameters, 100B training
tokens). PopQA and PIQA under every setting. HellaSwag, WinoGrande-MCQ and MMLU on the intact models only, with
fewer items, to learn whether they can measure skill at this size. Counts are in `config.json`.

The pilot answers three questions: which benchmarks are eligible, how wide the intervals are, and whether the
contrast is large enough to pursue. It confirms nothing.

## Rules fixed in advance

- Items are split in two halves by a hash of their id. All exploration uses the *explore* half. The *confirm*
  half is opened once, after the analysis code is frozen and audited.
- A benchmark is **eligible** when its intact skill, its intact memory and the skill both models share are all
  above zero (95% intervals). The list is frozen on the explore half. The others are reported, not dropped in silence.
- **Pooled contrast:** unweighted mean over the eligible benchmarks, at the primary setting of each family. It needs
  at least two. The pilot compresses only PopQA and PIQA, so if either fails it gives no pooled result.
- The decision at each primary setting is made by `decide()` in `src/analysis.py`, not by reading tables.
- Exclusions, all unrelated to dose: 17 PopQA items of the "color" relation (too few distinct answers), 68
  HellaSwag items whose inserted text was cut short, and items where no wrong answer can be told apart by its
  tokens. WinoGrande-infill is left out: its options differ before the part of the sentence that tests skill.
- Before the confirm half is opened: a direct look at rare against common facts with PopQA's own popularity counts, a check that PIQA and HellaSwag gaps do not come from the answer's wording
  alone, a PopQA contrast without the relations with few possible answers (sport, religion, country,
  occupation), and a power estimate from the pilot's variances.

## What counts as a breakthrough, and what ends the idea

- **Breakthrough:** on the confirm half, at both primary settings: the pooled contrast exceeds 10 points, its
  interval excludes zero, every eligible benchmark and every definition of skill gives the same sign, both
  equal-strength fits exceed 10 points with that sign and intervals that exclude zero, the pooled same-facts
  contrast does too, and, for "skill goes first", luck does not fade faster than skill. It must repeat in a second model pair. Then what a compressed
  model loses can be read as memory or skill.
- **Also a result:** the pooled interval lies within 10 points of zero at both primary settings, and those settings
  remove at least 15% of skill. The equal-strength fits and the same-facts contrast must also lie within 10 points,
  because strength or the kind of fact can cancel a true difference. Compression would then treat memory and skill
  alike, against the published claim.
- If a family has no setting in the perplexity band, neither result can be claimed for "both primary settings".
  The missing family gets settings between those already run, chosen on perplexity alone.
- **End of the idea:** fewer than two eligible benchmarks here and in the larger models, or signs that differ
  between benchmarks while the equal-strength check does not give the same sign in all of them.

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

## What the second audit changed

An independent reviewer found no error in the scoring and several in the analysis. Each was reproduced here with
the project's own simulations before it was fixed, and stays as a test.

| Second design | Problem | Now |
|---|---|---|
| Memory from the exposed model, skill from the standard one | If the models react differently, the contrast is that difference (-20 points in one case, right answer 0) | Both from the exposed model |
| Skill as a mean gap | An equal loss of 20% plus a shift of -0.2 logits in PIQA gives +32 points | Skill as a covariance |
| Mean of the ratios of three doses | Unstable when memory at dose 16 is small | Ratio of the means |
| Equal-strength curve averaged over both models | Same defect as the first row, and too stiff | Exposed model only, two fits |
| "Any loss in accuracy is skill or memory" | False: noise alone lowers accuracy | Noise reported as a third part |
| "Within 10 points" counts as no difference | A mild setting passes always | It must remove at least 15% of skill |
| Main contrast alone (found in a recheck) | Damage to rare facts reads as "memory goes first" in 50% of the simulated studies | Same-facts contrast required |
| "No difference" from the main contrast alone (recheck) | Strength can cancel a true difference: 89% false | Every check must be within 10 points |

**Frozen for the pilot** at the commit tagged `analysis-pilot`, before any compressed result of the pilot was read.
Later changes are allowed on the explore half only, and will be listed here.

**One compressed result was seen after the freeze and before the pilot ended.** On 2026-12-27 at 15:36, about four
hours after the frozen commit (11:44), a status check of the run showed its preview for PIQA at 3 bits, computed
with the older formula: memory kept 0.449, skill kept 0.898, difference -0.449 (lower limit -0.569). It was shown
by accident. No estimator, threshold or rule has changed since the freeze, and this preview is not a result.

**Added after the verdict was read** (2026-12-27, explore half, exploratory): `src/explore.py`. It compares memory
with luck, and repeats the contrast for popular and rare facts and without the relations with few answers. Memory
and luck fade at almost the same rate at 4 bits (memory keeps 4 to 6 points less), so most of the contrast there
could belong to anything that only one training run learned, memorized or not. The claim must be worded for that,
and a second model pair must repeat it.

## The pilot's result and its independent check (2026-12-27)

The frozen analysis reads "memory goes first" at both primary settings, on the explore half and one model pair
(`results/pilot/report.txt`). Memory kept minus skill kept, pooled: -0.17 [-0.20, -0.14] at 4 bits and -0.31
[-0.36, -0.26] at 30% pruning. A reviewer who had not seen the analysis code recomputed every number from the raw
scores and got the same. Their objections, each reproduced here before it was accepted:

1. **The rule cannot tell memorized answers from anything else that only the exposed model holds.** In 25 of 25
   simulated studies where both fade alike, it still said "memory goes first". `src/explore.py` does not settle it:
   its "luck" assumes the standard model has no part of its own.
2. **"Skill kept" does not use which answer is right.** With right and wrong answers scrambled it barely changes
   (0.915 to 0.914 in PopQA at 4 bits). It measures the answer preferences both models share. HellaSwag counts as
   eligible with 26% accuracy, where chance is 25%. The label-using version (mean gap of unseen questions in the
   exposed model) gives the same sign: -0.17 [-0.22, -0.13] and -0.25 [-0.31, -0.18].
3. **The 4-bit verdict is fragile.** The same-facts contrast passes the 10-point rule by 0.4 points, and in 53% of
   the resamples. At 30% pruning it always passes.
4. **Exact recitation exaggerates.** It falls from 97% to 3% at 4 bits, but the same passages keep 82% of their
   advantage in log-likelihood per token.
5. **Accuracy shows no difference:** -0.09 [-0.24, 0.05] and -0.10 [-0.26, 0.06].

## The third-model check (rule fixed on 2026-12-27, before scoring any third model)

*Correction:* a test of the code had scored 12 PIQA questions of `1b-100b-copyright` a minute before the rule was
committed (18:23, intact and 4 bits). No estimate was computed from them.

**Question.** Does compression remove memorized answers faster than everything else that only the exposed model holds?

**Why a third model.** On never-inserted questions, write each model's gap as a shared part, larger or smaller in each
model, plus an own part independent between models. Two models leave the size of the shared part open. With three,
its size in model a is cov(a, b) cov(a, c) / cov(b, c). `src/third.py` then gives the share of the exposed model's own
part that survives, to compare with memory kept.

**Models.** The one that decides is `1b-100b-copyright`: same corpus and almost the same order as the pair (Wei et al.
2510.19811, sections 3.1 and 3.2), with only books and Wikipedia passages inserted. `1b-500b-standard` repeats the
estimate with a model that had nothing inserted. Only the pilot's dose-0 questions of PopQA and PIQA are scored. The
first model is also scored at 4 bits and 30% pruning, to see whether the own part of a model that never saw the
questions fades too.

**Rule**, at each primary setting, on memory kept minus own part kept, pooled over both benchmarks:

- Below -10 points, interval below zero, same sign in both benchmarks: **memorized answers go first**.
- Above +10 points, likewise: **the rest of the own part goes first**.
- Within 10 points, with the interval within 20: **both go at a similar rate**. The claim then becomes that compression
  removes what exposure left in the model, the memorized answers and its side effects on other questions alike.
- Anything else: open.

**Simulated verdicts** (`tests/third_rates.py`, 60 studies per case, the pilot's item counts and spreads):

| Simulated truth | Verdicts |
|---|---|
| Both keep 0.61, or both 0.75 | similar rate 100% |
| Both keep 0.61, more noise and heavy tails | similar rate 98%, "memorized answers go first" 2% (false) |
| Both keep 0.61, and insertions moved the exposed and the third model alike | similar rate 98%, own part 2% (false) |
| Memory 0.61, own part 0.76 | "memorized answers go first" 97%, similar rate 3% |
| Memory 0.61, own part 0.92; memory 0.76, own part 0.93 | "memorized answers go first" 100% |

**Assumption that remains:** one shared part. If two of the three models share something the other lacks, the estimate
moves. The second third model shows by how much.

**Also decided now, for the confirm half:** eligibility will require unseen accuracy above chance, the label-using
skill contrast will have to pass with the shared one, and "memory goes first" will have to pass this check too.

## The third-model result (2026-12-27)

Run of commit 4bbedfb, `results/third/`: 1000 PopQA and 798 PIQA never-inserted questions, no score missing or repeated.
The rule was applied as written above.

| Setting | Memory kept minus own part kept, pooled | Verdict | PopQA | PIQA |
|---|---|---|---|---|
| 4 bits (rtn4) | -0.036 [-0.073, 0.001] | both go at a similar rate | -0.05 [-0.09, 0.00] | -0.03 [-0.09, 0.03] |
| 30% pruning (mag30) | -0.109 [-0.170, -0.050] | memorized answers go first | -0.16 [-0.22, -0.10] | -0.06 [-0.16, 0.04] |

With `1b-500b-standard` as the third model: -0.043 [-0.082, -0.005] and -0.124 [-0.187, -0.062].

**What survives of each part of the exposed model** (PopQA / PIQA, third model `1b-100b-copyright`):

| Setting | Memorized answers | Own part, on questions never inserted | Part shared with the models that never saw them |
|---|---|---|---|
| 4 bits | 0.74 / 0.79 | 0.78 / 0.81 | 0.92 / 0.95 |
| 30% pruning | 0.53 / 0.68 | 0.69 / 0.74 | 0.94 / 0.90 |

**Consequence.** The pilot's sentence "memorized answers go first" does not hold as a general claim. At 4 bits the
memorized answers and the rest of what only the exposed model holds fade within 10 points of each other. Under pruning
the memorized answers fade faster, by a margin that passes the rule narrowly and rests on PopQA. In both settings the two parts that only the exposed model
holds fade more than the shared part (their intervals do not overlap).

**Checks made after the verdicts** (exploratory, `src/explore_third.py`, `results/third/explore_third.csv`):

1. The pruning verdict is fragile: the pooled value is below -0.10 in about 60% of the resamples of the questions. The 4-bit
   value never is.
2. One shared part fits the four models closely. The three ways of pairing them agree within 4%, and the exposed
   model's own size is 0.36 to 0.39 of its variance in PopQA and 0.22 to 0.23 in PIQA whichever models are used.
3. That own part is large: a spread of 2.2 logits in both benchmarks, against 0.6 to 1.0 in the models that never saw
   the questions (0.04 to 0.09 of the variance in the two 100B models, 0.12 to 0.15 in PopQA in `1b-500b-standard`). Insertion therefore moved
   the answers to questions that were never inserted. It helped little: against the standard model, accuracy on
   unseen questions is +0.038 [0.005, 0.070] in PopQA and -0.013 [-0.040, 0.015] in PIQA.
4. At 16 insertions the difference is unclear in both settings (pooled -0.05 [-0.14, 0.05] and -0.01 [-0.17, 0.15]).

**Independent check** (a second reviewer, `artefactos/third/check/`, kept by the author, not in this repository). Every number was reproduced with code written before
reading ours, and the rule was applied as written. Objections, accepted:

1. **The rule has no undecided zone at -10 points.** At 30% pruning the interval also met the condition for "similar
   rate", and 0.009 decided. From now on this comparison is read from the interval alone.
2. **"Own part kept" does not use which answer is right** (scrambled: 0.782 to 0.784). It measures answer
   preferences. Measured as a mean toward the right answer, the side effect on unseen PopQA questions keeps 0.71 and
   0.51, like memory (0.74 and 0.53). In PIQA under pruning it changes sign, from +0.36 to -0.20 logits.
3. **Size can imitate origin.** If larger advantages lose more, whatever their origin, the old rule says "memorized answers go
   first". Matched on size, the difference remains in PopQA (-0.145 [-0.245, -0.057]) and not in PIQA (+0.007).
4. **One exposed training run.** The intervals cover new questions, not new models.
5. **Exposure or drift is undecided.** With only the 100B models as reference, the own parts of the unexposed models also fade
   more than their shared part.

No sign that the own part is memorized material: among 495 unseen PopQA questions with no answer or subject in common with
an inserted one, it is still 0.373 of the variance. Wei et al. (2510.19811, section 5.3) had already reported small gains
in accuracy on unseen PopQA questions.

## The second-model test (rules fixed on 2026-12-27, before scoring it)

**Questions.** Is the exposed model's own part a trace of the inserted questions, or drift of one training run? And is it the
trace that fades?

**Model.** `1b-100b-testset`: same size, same corpus, the same test questions inserted the same number of times, and
none of the other inserted texts (Wei et al., section 3.2 and figure 21). It is scored on the pilot's explore questions, without
doses 1 and 4, intact and at both primary settings. No score of it exists when this is written.

**Measure** (`src/second.py`). What the two exposed models share on never-inserted questions beyond what all models share,
cov(e1, e2) - cov(e1, s) cov(e2, t) / cov(s, t), is the *trace*. Drift belongs to one run, so it is not in it. The standard
model and `1b-100b-copyright` are the references.

**Rules**, pooled over PopQA and PIQA, at each primary setting:

1. *Does the pilot's finding repeat in a second training run?* In the second model, own part kept minus shared part kept,
   and memory kept minus shared part kept. **Yes** if the upper 95% limit is below -5 points. **No, within 10 points** if the
   interval lies inside 10 points. Otherwise open.
2. *Is there a trace?* **Yes** if the lower limit of its share of the own part is above zero in both benchmarks.
3. *Does the trace fade more than the shared part?* Same thresholds as rule 1. "No" would mean that the fading of the own part is
   drift, and the claim about contamination would be dropped.
4. *Memorized answers against the own part*, second model, by the interval alone: faster (upper limit below zero, with
   "by less than 10 points" if it lies inside them), similar (inside 10 points and including zero), slower, or open. Each
   benchmark is reported beside it.

**Simulated verdicts** (`tests/second_rates.py`, 40 studies per case):

| Simulated truth | Trace found | Own part fades more | Trace fades more |
|---|---|---|---|
| Half of the own part repeats, all of it fades | 100% | yes 100% | yes 98% |
| A quarter repeats, all of it fades | 100% | yes 100% | yes 48%, open 52% |
| Half repeats, only drift fades | 100% | yes 100% | no 98%, open 2% |
| A quarter repeats, only drift fades | 100% | yes 100% | no 42%, open 57% |
| Nothing repeats | 0% | yes 100% | open 100% |
| The trace loses 6 points more | 100% | yes 100% | yes 8%, no 50%, open 42% |
| Origin does not matter, larger parts lose more | 100% | open 100% | open 100% |

In the last case rule 4 says "faster" in every study, so a "faster" verdict needs the comparison matched on size as well.

## The second-model result (2026-12-27)

Run of commit 0c6f1ff, `results/second/`: the pilot's 1600 PopQA and 1395 PIQA questions, no score missing or repeated. The rules
were applied as written above, pooled over both benchmarks.

| Rule | 4 bits | 30% pruning |
|---|---|---|
| 1. Memorized answers against the shared part, second model | -0.20 [-0.23, -0.16]: **yes** | -0.23 [-0.28, -0.18]: **yes** |
| 1. Own part against the shared part, second model | -0.12 [-0.16, -0.09]: **yes** | -0.10 [-0.15, -0.05]: open, the limit is -0.0500 |
| 2. Trace, as a share of the own part | PopQA 0.33 [0.26, 0.40], PIQA 0.35 [0.28, 0.42]: **yes** | (measured in the intact models) |
| 3. Trace against the shared part | -0.06 [-0.13, 0.01]: open | -0.11 [-0.21, -0.01]: open |
| 4. Memorized answers against the own part, second model | -0.07 [-0.12, -0.03]: faster | -0.13 [-0.19, -0.07]: faster |

**What survives in the second exposed model** (PopQA / PIQA): memorized answers 0.74 / 0.78 at 4 bits and 0.60 / 0.68 under pruning;
shared part 0.92 / 0.99 and 0.86 / 0.88. The pilot's frozen analysis, run on this model with the pilot's standard
model, also reads "memory goes first" at both settings: -0.20 [-0.23, -0.17] and -0.23 [-0.27, -0.18]. In PopQA at 4 bits
the same-facts contrast alone has the other sign (0.06 [-0.07, 0.19]); the pooled one passes (-0.12 [-0.20, -0.03]).

**Checks made after the verdicts** (exploratory, `src/explore_second.py`, `results/second/explore_second.csv`):

1. The two 100B models that saw no question read the same text in the same order. If they shared quirks that insertion
   erased from the exposed models, the trace would be false. With the 500B model as one of the references it is 0.31
   [0.25, 0.36] instead of 0.34. Six placebo pairs, whose right answer is zero, give -0.06 to 0.06 in each benchmark; some of
   their intervals leave zero out, so that is the size of the error of assuming one shared part.
2. It is not a common change of shape: after removing a curve of what the unexposed models know it is 0.34 and 0.35.
3. Among 494 PopQA questions with no answer or subject in common with an inserted one it is 0.28 [0.17, 0.37].
4. **Rule 3 is weaker than it looks.** With the 500B model as a reference, trace minus shared is -0.03 [-0.11, 0.06] at 4 bits and
   -0.06 [-0.17, 0.07] under pruning. There is no evidence that compression removes the trace more than the shared part.

**Consequence.** Two findings hold in both exposed models: compression removes memorized answers more than the
preferences all models share, and test questions in training move the answers to other questions in a way that a second
training run repeats in part. The idea that compression cleans that trace is not supported and is not claimed.

**Independent check** (a third reviewer, `artefactos/second/check/`, kept by the author, not in this repository). Every number was reproduced with code written before
reading ours, and the rules were applied as written. Objections, accepted:

1. **Nothing shows that the trace comes from *which* questions were inserted.** With the doses shuffled, the copies of a
   question's own answers do not explain it in PopQA (p = 0.82) and barely do in PIQA (p = 0.012, uncorrected). It is a repeatable effect of
   training on test sets, not "a trace of the inserted questions". That phrase is dropped.
2. **In PopQA it is concentrated.** 252 questions in relations with few or well-known answers carry 3.30 squared logits, the
   other 748 carry 0.52 [0.18, 0.85]. Part of it is a repeatable rescaling: inside relations 0.61 [0.28, 0.88] of 1.39 is left.
3. **The first two exposed models are not independent replicates.** They share the corpus, almost the text order, and the same
   draw of doses. Only a model of another corpus size tests more, and the draw of doses is the same there too.
4. **Memorized answers against the own part, matched on size, depends on the method.** For the second model: -0.07 [-0.15, 0.00] and -0.05 [-0.14, 0.05] with a
   curve, -0.08 [-0.13, -0.02] and -0.17 [-0.24, -0.10] with equal mean sizes. No claim rests on it.
5. **"Memorized answers go before the shared part" survives every attack** (equal size, other references, the mean gap toward the right answer,
   without the relations with few answers); all intervals stay below -0.10. Its weak spot is 16 insertions under pruning in the second model.

## The pull of the inserted answers (exploratory, 2026-12-27)

The same reviewer noticed what our centring removes. `src/leaning.py` tests it with code written apart. In PopQA, each answer has a
usual logit for its relation, over never-inserted questions. Doses were drawn at random, so some answers were inserted
often by chance. Exposed models lean toward them, on questions that were never inserted:

| Model against its standard | Pull per unit of chance exposure | p, from reassigned doses |
|---|---|---|
| First exposed | 0.55 | 0.001 |
| Second exposed | 0.51 | 0.001 |
| `1b-100b-copyright` (placebo) | -0.02 | 0.67 |
| `1b-500b-standard` (placebo) | 0.03 | 0.51 |

This is an effect of which questions were inserted, by randomization. It explains about 1.5% of the variance of those shifts, so it is not
the trace. **At 4 bits it does not fade:** both models together keep 1.04 [0.89, 1.38] of it, against 0.74 of the memorized answers in PopQA. At
30% pruning they keep 0.77 [0.43, 0.99]. It holds without any one relation, and with the logarithm of the copies as exposure (0.31, p < 0.001;
0.97 [0.86, 1.16] kept at 4 bits). With their square root the pull is not clear (p = 0.11). Found after looking, so it proves nothing until the rules below.

**It may not be special to the pull.** The reviewer compared it with other shifts in a relation's usual answers. At 4 bits the
rest of the exposed models' shift, which no exposure explains, keeps 0.85, and the shift between two models that saw no question keeps 0.89. Shifts of this kind
survive rounding better than changes on single questions (0.79) whatever their origin. The pull is also small, 0.34 logits against about 5 for
memorized answers, so size could matter.

## The confirmation (rules fixed on 2026-12-27, before opening the reserved half)

**Data.** The reserved half of PopQA and PIQA, doses 0, 16, 64 and 256, every question: 1983/355/120/65 and 1998/321/152/72 usable. No model has
been scored on it. Five models, each intact and at both primary settings: the three exposed ones (`1b-100b-perturbed`, `1b-100b-testset`
and, new, `1b-500b-perturbed`, trained on five times more text) and the two standard ones. The run shows no accuracy and no estimate until
every score exists. `verdicts()` in `src/confirm.py` applies the rules.

**Eligible:** a benchmark whose unseen accuracy is above chance (lower limit) in all five models. If one is not, rules 1 and 2 give no verdict.

**Rules.** Pooled over both benchmarks unless they say otherwise, 95% intervals.

1. **Memorized answers go first.** Memory kept minus shared part kept, and memory kept minus the mean unseen gap kept (which uses the
   right answer): the upper limit of both below -5 points, in every exposed model, at both settings. **The third model decides.** The other two are near-certain
   repetitions on new questions. If it fails either test at a setting, the claim for that setting is limited to the 100B-token corpus, and the
   abstract says so. If the first or the second model fails either test at a setting, the claim for that setting is dropped.
2. **Training on test sets moves other answers in a repeatable way.** Trace share of the own part between the third model and each of the other
   two, with references from the other corpus size: lower limit above 0.10 in both benchmarks. Zero would be too weak: the error of assuming one shared part
   reaches 0.06. PopQA is also shown split into relations with few answers (sport, religion, country, occupation, capital, capital of) and the rest.
3. **The inserted answers pull others.** In the third model against its own standard model: slope above zero with p < 0.05 from
   2000 reassignments of the doses. The placebo is one standard model against the other. Questions, tokens and doses overlap with what was
   explored, so only the third model tests anything new, and the draw of doses is the same.
4. **At 4 bits the pull outlives the memorized answers.** Mean of the three exposed models: the lower limit of the pull kept is above the upper
   limit of memory kept in PopQA. It counts only if rule 3 passes. The third model alone is shown beside it.
5. **The pull outlives other shifts of its kind.** Its lower limit is also above the upper limit of what is kept of the rest of the exposed models' shift in
   usual answers (intervals from redrawn relations). Without this, nothing is said about the pull being special.

**Shown without a verdict:** trace kept against the shared part (all pairs, ratio of sums), memorized answers against the own part, every dose and
benchmark apart, and the pilot's frozen rule on the three pairs. That rule asks for a same-facts contrast beyond 10
points, which at 4 bits held by 0.4 points in the pilot, so about half the time it will not pass there even if nothing changes.

**How often the rules pass**

| Rule | If the explore half is the truth | If the effect is smaller |
|---|---|---|
| 1, first and second model | about 100% | |
| 1, third model (unknown; assumed effect) | 89% and 77% for -0.10 (4 bits, pruning) | 48% and 37% for -0.08 |
| 2 | about 100% | lower limit above zero in 80% of studies for a share of 0.08; not computed against 0.10 |
| 3 | 92%; false alarms 3% | 28% for half the pull |
| 4 | 80%; 2% when the pull fades like memory, 22% when it fades like other shifts of its kind | 32% if it keeps 0.9; 12% for half the pull |
| 5 | 42% at most, if nothing of the pull fades | |

Rules 1, 2 and 5 and the 22% come from the reviewer's simulations, 3 and 4 from `tests/leaning_rates.py` (60 studies per case).

**What would be claimed**

- Rule 1: "4-bit rounding and 30% pruning weaken memorized answers more than the preferences models share." Not "remove", since most of the advantage is
  still there at 4 bits, and not "before", since nothing here measures order.
- Rule 2: "Training on test sets also moves the answers to questions that were never inserted, in part the same way in separate training runs." The
  PopQA split goes beside it.
- Rule 3: "Part of that movement goes toward the answers that chance inserted more."
- Rule 4, only with rule 3: "4-bit rounding leaves shifts in usual answers, including the part caused by the inserted answers, largely in place." The share kept of the rest
  goes in the same sentence. Nothing similar is said of pruning.
- Rule 5: "that part is especially durable."

**How the run went.** The first launch paused from 23:57 on 2026-12-27 to 08:15 on 2026-12-28 while the laptop slept, and went on by
itself. At 09:28 it crashed inside a library while opening the weights of the next model, with 12 of 30 blocks saved. Other programs were using
most of the memory, which is the likely cause but was not proven. The weights file still matched its published hash, and the saved blocks had
every question. `run.py` now waits for free memory before every model, not only at the start, and prints where a crash happens. Scoring,
compression, the estimators and the rules did not change, and no estimate of the reserved half had been computed or seen.

## The confirmation's result (2026-12-28)

Run of commit c61c8a9, `results/confirm/`: every usable question of the reserved half (2523 PopQA, 2543 PIQA) in five models and three settings,
no score missing or repeated, no question in common with the explore half. All five models are eligible in both benchmarks. The rules
were applied by `verdicts()` as written above.

| Rule | Result |
|---|---|
| 1. Memorized answers weaken more | **passes** in the three exposed models, at both settings, against both references |
| 2. Part of the own change repeats between the third model and the other two | **passes**: PopQA 0.35 [0.30, 0.40] and 0.35 [0.29, 0.40]; PIQA 0.25 [0.19, 0.30] and 0.21 [0.16, 0.27] |
| 3. The inserted answers pull others, third model | **passes**, near the limit: slope 0.29, p = 0.029 (0.65 and 0.58 in the 100B models) |
| 4. At 4 bits the pull outlives the memorized answers | **fails**: pull kept 0.84 [0.70, 0.99], memory kept 0.72 [0.70, 0.75] |
| 5. The pull is especially durable | **fails**: the rest of the shift keeps 0.84 [0.80, 0.91], the same |

Rule 1 in numbers, pooled (share kept; the last two columns are what the rule tests):

| Model | Setting | Memorized | Shared | Never inserted | Memorized minus shared | Memorized minus never inserted |
|---|---|---|---|---|---|---|
| 100B, first | 4 bits | 0.75 | 0.96 | 0.92 | -0.21 [-0.24, -0.18] | -0.18 [-0.22, -0.14] |
| 100B, second | 4 bits | 0.74 | 0.96 | 0.92 | -0.22 [-0.25, -0.19] | -0.18 [-0.22, -0.14] |
| 500B, third | 4 bits | 0.69 | 0.96 | 0.95 | -0.27 [-0.33, -0.22] | -0.25 [-0.31, -0.20] |
| 100B, first | 30% pruning | 0.60 | 0.91 | 0.86 | -0.32 [-0.36, -0.27] | -0.27 [-0.32, -0.22] |
| 100B, second | 30% pruning | 0.64 | 0.89 | 0.87 | -0.25 [-0.29, -0.21] | -0.23 [-0.28, -0.18] |
| 500B, third | 30% pruning | 0.50 | 0.98 | 0.92 | -0.48 [-0.54, -0.41] | -0.42 [-0.49, -0.35] |

**Shown without a verdict.**

- PopQA split, trace share of the third model with the other two: 0.56 and 0.54 in relations with few answers, 0.20 [0.14, 0.25] and
  0.19 [0.13, 0.25] in the rest. It is concentrated, as before, but not only there.
- The third model alone, beside rule 4: its pull is 0.10 (p = 0.43) at 4 bits and 0.12 (p = 0.26) under pruning, kept 0.33 [none, 0.71] and
  0.40 [none, 0.89]. The exploratory 1.04 was for the two 100B models together. Like for like they now keep 0.96 [0.84, 1.14], so it
  did repeat there. It did not extend to the third model. (Corrected after the review below; the first version said it "did not repeat".)
- Trace minus shared, all pairs: -0.06 [-0.10, -0.03] at 4 bits and -0.056 [-0.104, -0.002] under pruning.
- The pilot's frozen rule reads "memory goes first" for the three pairs at both settings.

**Consequence.** The answer to the project's question stands on rules 1 and 2: compression at these two settings weakens memorized answers
more than what the models share, and most of the memorized advantage is still there at 4 bits. Nothing is claimed about the pull surviving
compression. By the plan's wording rule 3 may be stated, with its p value and the smaller slope beside it.
(The review below changed that wording.)

## Checks after the verdicts (2026-12-28)

None of these had a rule and none changes a verdict. An outside reviewer recomputed everything with code of their own: same estimates, same
verdicts. Two samples of scores were computed again from the published weights: 119 questions of a block interrupted by the laptop's sleep (largest
difference 0.000006 logits) and 80 of the block saved just before the crash (0.00002). The numbers below are from `src/after.py`, in
`results/confirm/after.csv`, and agree with the reviewer's within 0.04.

**1. Size does not explain rule 1.** Memorized minus other answers of the same initial size, pooled:

| Model, setting | As printed | Never-inserted questions chosen by the standard models | Same intact gap, bent line |
|---|---|---|---|
| First, 4 bits | -0.21 | -0.21 [-0.25, -0.18] | -0.19 [-0.22, -0.16] |
| Second, 4 bits | -0.22 | -0.21 [-0.25, -0.18] | -0.20 [-0.24, -0.17] |
| Third, 4 bits | -0.27 | -0.27 [-0.32, -0.22] | -0.23 [-0.29, -0.18] |
| First, pruning | -0.32 | -0.32 [-0.36, -0.27] | -0.27 [-0.31, -0.23] |
| Second, pruning | -0.25 | -0.24 [-0.28, -0.20] | -0.21 [-0.24, -0.17] |
| Third, pruning | -0.48 | -0.47 [-0.54, -0.41] | -0.43 [-0.50, -0.36] |

**2. About half of the contrast is not special to memorization.** A model's own preferences on never-inserted questions, which no standard model
shares, also weaken more than the shared ones. Against them, at equal size, memorized answers lose 0.10 to 0.24 more, below zero
pooled in the six cases with both methods, but not in every benchmark (first model at 4 bits in PopQA: 0.00 [-0.08, 0.07] with the bent line). This
goes beside the main result wherever it is stated.

**3. The score hides it.** Points of accuracy that 16 to 256 copies add (exposed minus standard model, beyond never-inserted questions), pooled:

| Model | Intact | 4 bits | 30% pruning | Share left at 4 bits | Share left, pruning |
|---|---|---|---|---|---|
| First | 31 | 30 | 25 | 0.98 [0.92, 1.05] | 0.80 [0.70, 0.90] |
| Second | 31 | 29 | 27 | 0.92 [0.85, 0.98] | 0.85 [0.78, 0.94] |
| Third | 18 | 14 | 12 | 0.77 [0.63, 0.91] | 0.65 [0.49, 0.82] |

Memorized answers lose a quarter to a third of their advantage at 4 bits, but the score they buy falls much less in the 100B models, because
most of those gaps were far from zero (an interpretation). Accuracy was planned as a descriptive table, not as a test.

**4. The wording of rule 3 was wrong.** "Part of that movement" pointed at rule 2, which uses centred gaps. The pull is only in the usual
gaps, which centring removes: in centred gaps the slope is 0.06 to 0.09 (p from 0.17 to 0.43). It is also small: exposure explains 2.1%, 1.7% and
0.5% of the shift in usual gaps, and that shift correlates 0.78 to 0.86 between exposed models, so most of what repeats there has another origin.
Rule 3 passes, but not with every way of counting copies or without every relation (reviewer).

**5. Trace minus shared is a PopQA result** (reviewer): -0.10 there at both settings, -0.03 and -0.01 in PIQA with zero inside.

**Wording for the article, replacing the list above where they differ.**

- Rule 1: "In three 1B models of one family, 4-bit rounding and 30% pruning weaken memorized answers more than the preferences models share, also
  at equal initial size." Beside it: "about half of the difference remains against each model's own preferences".
- Rule 2: as planned, "in part", with both benchmarks' shares and the PopQA split. Never "independent runs".
- Rule 3: "Exposed models also shift a relation's usual answers. A small part of that shift, 0.5% to 2% of its variance, goes toward the answers
  that chance inserted more." With the p value.
- Rules 4 and 5: reported as failed.
- Not to be written: "removes", "goes first" (the label in `frozen.csv` is the pilot's and stays out of the article), "memorization is uniquely fragile",
  "more training text makes memory more fragile", "compression cleans contaminated scores".

## The final review and a further test: written answers (rule fixed on 2026-12-28, before any answer of the reserved half was written)

The final review (`artefactos/final_review/report.md`, kept by the author, not in this repository) recomputed everything. The five outcomes stand. It found that the title, the abstract and
four statements claimed more than the evidence, and that the largest gap is what "accuracy" means here: a choice among four answers in PopQA, read at
the first token where they differ. PopQA is normally scored on a written answer, which has to win against every token at every step. If the
right answer had to lead by 4 logits, accuracy would fall about as much as strength (0.78, 0.74 and 0.67 kept). So the statement that most of the
added accuracy stays may hold only for a choice among few answers. This test decides it.

**What is run.** The 2523 PopQA questions of the reserved half that the main test scored, the same five models and three settings. Each model gets
`Question: ...\nAnswer:`, the inserted format, and always writes the likeliest token, up to a new line, the end of the text or 16 tokens. The suite's authors
score PopQA in the same way, with up to 50 tokens (99% of the accepted forms have 13 tokens or fewer).

**What counts as right.** The text starts with any form of the answer that PopQA accepts, after the suite's own normalization (lower case, no
punctuation or articles). Beside it, without a rule: the whole line is an accepted form; an accepted form is anywhere in the line; and the line is the
first form, the only one that was inserted.

The standard models never saw the format. They often write a sentence ("The movie was produced by ...") where the exposed ones write a name. So the
exposed models gain points on questions never inserted by format alone, and that gain is not read as anything else. The rule subtracts it, because it
is the same with and without copies.

**Rule.** For each exposed model: the points that 16 to 256 copies add (exposed minus standard model, less the same on questions never inserted,
mean of the three numbers of copies), and the share of them kept at 4 bits, with a 95% interval from 2000 resamples of questions within each number of copies.

- *Most stays* if the lower limit of the share is above 0.50. *Most is lost* if the upper limit is below 0.50. Otherwise it cannot be told. If the intact
  model does not gain more than 5 points beyond doubt, there is nothing to follow and the share is not given.
- The share is compared, on the same questions and resamples, with the share of strength kept in PopQA (0.78, 0.72 and 0.67) and with the share kept in the
  choice among four (1.01, 0.95 and 0.76): *keeps more* or *keeps less* if the interval of the difference leaves out zero.

**What it decides.**

- The title may say that compression keeps most of the added accuracy, without naming the choice, only if *most stays* holds in the three models.
- If it fails in any, the title and the abstract name the choice among few answers and give the written result beside it.
- "Accuracy falls less than strength" may be said of written answers only for the models where the comparison says *keeps more*.
- 30% pruning is run after 4 bits and is shown without a rule. So is each number of copies.

**What was known when the rule was written.** The scores of the choice on these questions, and so the shares above. Of written answers, only 120
questions of the exploratory half in the first intact model, looked at to see the format and the speed: 9 of 60 right with no copies, and 6, 17 and 20 of
20 with 16, 64 and 256; and 128 questions with no copies in the first standard model: 6 right. No written answer of a compressed model, and none of the
reserved half. The expectation, from the required lead, is that
written answers lose more than the choice does.

No accuracy is computed until every answer of the five models and three settings exists.

### Outcome (2026-12-29; `results/written/`, run of commit `5d0862b`)

All 37,845 answers were written. The rule was applied by `verdict()` as written above.

| Exposed model | Points added, intact | Share kept at 4 bits | Most stays | Against the choice | Against strength |
|---|---|---|---|---|---|
| 100B, first | 62.0 | 0.71 [0.64, 0.78] | yes | keeps less, -0.30 [-0.40, -0.20] | keeps less, -0.07 [-0.14, -0.00] |
| 100B, second | 60.6 | 0.67 [0.60, 0.74] | yes | keeps less, -0.28 [-0.38, -0.18] | cannot tell, -0.05 [-0.12, 0.02] |
| 500B | 35.8 | 0.41 [0.27, 0.54] | cannot tell | keeps less, -0.35 [-0.54, -0.18] | keeps less, -0.27 [-0.39, -0.15] |

*Most stays* fails in one of the three. So the title and the abstract name the choice among few answers and give the written result beside it, and
"accuracy falls less than strength" is not said of written answers in any model. After 30% pruning (no rule) 0.31, 0.43 and 0.28 are left.

**What stopped the run.** The laptop slept from 1:00 to 9:36 and the run went on afterwards. It crashed once, on opening the eighth model of fifteen with the memory nearly full: the margin
had been lowered from 4 to 2 GB the day before, and opening a model took up to 3.8. It now reads the weights one table at a time (1.0 GB, the same
values). It went on from the 28 parts of 60 already saved. No accuracy was computed before every answer existed. 617 answers of the part interrupted by the
sleep and of the last one before the crash were written again, and all were the same (`src/write_again.py`).

### The independent check of the written answers (2026-12-29; `review/written/report.md`, `results/written/checks.csv`)

A separate reviewer recomputed the 906 estimates from the texts, with code of its own written from this plan. None differs by more than 0.000005, and
the six outcomes about the share are the same. What it changed in the reading, checked again by `src/written_checks.py`:

- **"By format alone", above, is wrong.** The points that the exposed models gain on never-inserted questions are all in the 865 questions whose answer was
  inserted through another question (17.1, 17.7 and 20.2 points; 0.2, -0.9 and -0.4 in the other 1118). Part is format (7.1, 7.3 and 8.2 are left when
  an accepted form counts anywhere in the line) and part is answers learned from other questions. 247 of the 540 inserted questions share their
  answer with another inserted one. With the rest only, the shares are 0.64, 0.61 and 0.34, with the same outcomes.
- **"Most stays" rests on the 65 questions with 256 copies** (0.89 and 0.86 kept). With 16 and 64 copies together about half is kept (0.56 and 0.49), and the
  rule would not have passed.
- **The outcome "keeps less" than strength in the first model depends on the random seed**: it holds in 29 of 60 other seeds. The mean joins opposite signs:
  less with 16 and 64 copies, more with 256.
- **What replaces a lost answer is another short answer.** Of 268 right answers that turn wrong at 4 bits, 234 part from the right one at the first word, 100 are
  the answer to another question of the relation, and in 229 the choice among four is still right.
- Accepted forms are compared as whole words. The rule did not say so.

**Not to be written:** that most is lost in the 500B model, that more copies protect an answer as a law, that the gain on never-inserted questions is format
alone, that the choice hides most of the loss in the three models (in the 500B model it shows 24% of loss against 59%).

### The second final review (2026-12-29, of commit `eeaf5e2`)

A reviewer recomputed everything again with separate code. No outcome changed and no number was wrong, apart from a rounding (209%, not 210%, for the
perplexity after 50% pruning). It asked for these changes, all applied:

- **Is the loss in writing special to memorized answers?** Not wholly. Of the right answers of the two standard models, 4-bit rounding turns wrong 6% and 8% of
  the picked ones and 15% and 20% of the written ones. Of the inserted questions that the exposed models write right it turns wrong 33%, 37% and 44%.
- **Where the written answer is lost.** In 218 of 268 the first token is already wrong. If only that token had to be right, 0.78, 0.73 and 0.49 of the added
  points would be kept, so about three quarters of the difference with the choice is there already.
- **A share kept near 1 in the choice does not mean that every right choice stays.** Right choices on inserted questions fall by 3.4, 4.9 and 8.6 points at 4 bits.
- **A small drop says little about contamination in a choice only.** With one question in ten leaked, the extra drop in PopQA is 4.6, 3.9 and 3.7 points in
  writing against 2.7, 1.7 and 1.9 in the choice.
- **The outcome of rule 2 depends on the reference that the plan fixed.** With each model's own twin in place of the standard model of the other size, the
  agreement is 0.22 and 0.23 in PopQA and 0.11 and 0.09 in PIQA, where the rule would not have passed. In PopQA it is then clear only in the six
  relations with few or well-known answers.
- **Two false sentences:** that accuracy stops falling less than strength below 256 copies (with 64 copies it still falls less in the 100B models), and that in
  the 500B model the difference is smallest with 16 copies.
- Four studies that compare picking and writing under quantization or pruning are now cited. None controls which questions were in the training text.

New numbers: `results/confirm/checks.csv` and `results/written/checks.csv`, printed by `tables/text_numbers.py`.

### The check of the corrected article (2026-12-29, of commit `02a785b`)

Two reviewers read the corrected version, one the text and the other the numbers, the code and the package. No outcome changed and no number was wrong, apart
from a count (two pooled intervals, not one, are only just below zero at equal size). Both found the same gap in what had just been added, and it is corrected here:

- **Written answers that were not memorized.** The text counted the right answers that turn wrong and left out the others that turn right. In the standard
  models the right written answers go from 130 to 152 and from 164 to 151, so 15% and 20% are not the size of a loss.
- **The fair comparison was missing.** Of the never-inserted questions that the same exposed models write right, 28%, 22% and 28% turn wrong, against 33%, 37% and
  44% of the inserted ones. The difference is 4 [-3, 12], 15 [7, 22] and 16 [8, 25] points: in the first model it is not shown that memorized answers turn wrong
  more often.
- **Counting those that turn right**, the right answers fall by 30%, 33% and 39% on inserted questions and by 16%, 9% and 14% on never-inserted ones. One reviewer
  proposed to conclude from this that few memorized answers come back. That was not written: wrong answers turn right at about the same rate in both groups
  (2.3%, 3.6% and 2.5% against 1.9%, 1.8% and 2.4%), and there are many more of them among never-inserted questions.
- **Rule 2 with the twins as references.** In PIQA the lower limits, 0.05 and 0.03, are within the error of 0.06 that the measure showed where the right value is
  zero, so there it cannot be told whether the change repeats.
- **The example of a leak.** Of the extra drop in writing (4.6, 3.9 and 3.7 points) the loss of what the copies added gives 1.8, 2.0 and 2.1. The rest comes from
  the never-inserted questions.

## Limits known now

One model family, English, exact-duplicate exposure, base models without instruction tuning. "Skill" means
performance on unseen items of the same benchmark, which for PopQA is knowledge learned from ordinary text. The
gap reads only the first token where answers differ, so it says less than a full answer would. Centring PopQA
gaps removes from memory whatever repeated insertions did to make an answer common for every question.
