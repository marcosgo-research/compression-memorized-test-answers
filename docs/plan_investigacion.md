# Research plan: compression, skill and memorized answers

Written 2026-12-27, before any compressed model was scored.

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

For item *i* in model *m* under compression *c*, the **margin** is the log-likelihood of the right answer
minus the mean log-likelihood of the wrong ones. A model that knows nothing about the question has an
expected margin of zero, and the margin does not saturate as accuracy does.

- **Skill** K(c): mean margin of dose-0 items in the perturbed model.
- **Memory** M(c, d): how much higher the margin is at dose d than at dose 0 in the perturbed model, minus the
  same difference in the standard model. The second part removes chance imbalance between dose groups.
- **Retention**: K(c)/K(intact) and M(c, d)/M(intact, d).
- **Main contrast**: memory retention minus skill retention, pooled over doses 16, 64 and 256.
- The same quantities in accuracy, minus chance, because that is what users of benchmarks see.

Intervals: bootstrap over items (paired across conditions and models), 95%.

## Confounder that must be ruled out

Memorized answers may be held with a larger margin, and large margins survive any damage. The second test
therefore compares memory and skill **at equal intact margin**: among items the intact model gets right,
exposed items the standard model gets wrong (memory) against dose-0 items both models get right (skill),
matched on intact margin. Outcome: how often the compressed model flips to a wrong answer.

## Reproduce the known result first

On the same models, measure exact recitation of inserted texts and perplexity, as Sasi does. If recitation
falls faster than perplexity while the same-scale contrast is null or reversed, the published selectivity
comes from the measure.

## Conditions

Quantization by round-to-nearest in groups of 128 (8, 6, 5, 4, 3 bits) and layerwise magnitude pruning (10 to
60%). Embeddings and output head stay intact. If the pilot works: GPTQ, Wanda and the GGUF formats people
download, then the 500B-token and 8B models.

## Rules fixed in advance

- Items are split in two halves by a hash of their id. All exploration uses the *explore* half. The *confirm*
  half is opened once, after the analysis code is frozen and audited.
- Benchmarks whose intact skill margin is not above zero (95% interval) give no skill retention. They are
  reported, not dropped in silence.
- Conditions where skill retention falls below 10% are reported as collapse and left out of the contrast.
- Exclusions, both unrelated to dose: 17 PopQA items of the "color" relation (too few distinct answers) and 68
  HellaSwag items whose inserted text was cut short.

## What counts as a breakthrough, and what ends the idea

- **Breakthrough:** the main contrast has the same sign in at least four of the six benchmarks and in both
  compression families, its pooled interval excludes zero, and it survives matching on margin. Then a
  compressed model's score drop can be read as memory or skill, which changes how anyone reads those scores.
- **Also a result:** the pooled interval lies within ±10 points of retention. Compression would then treat
  memory and skill alike, against the published claim.
- **End of the idea:** intact memory or skill is too weak to measure at 1B and also at 8B, or the sign changes
  between benchmarks with no pattern that the margin explains.

## Limits known now

One model family, English, exact-duplicate exposure, base models without instruction tuning. "Skill" means
performance on unseen items of the same benchmark, which for PopQA is knowledge learned from ordinary text.
