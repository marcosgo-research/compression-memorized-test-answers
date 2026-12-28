# Writing plan

Language: English (user's decision, 2026-12-28). Venue: open, for the user to decide. Nothing is published without their yes.

1. **Intention.** Let anyone who reads the benchmark score of a compressed model know what compression does to answers that were memorized
   from the test, and whether it makes a contaminated score more honest.
2. **Reader.** An engineer who picks a 4-bit model because "only one point was lost" and knows that test questions leak into training text. They
   know what quantization is. They do not know the memorization literature, and may have read that compression "forgets selectively".
3. **Central claim, in a sentence.** Compression weakens memorized test answers more than the preferences models share, but a score inflated by
   them stays mostly inflated at 4 bits.
4. **What the reader believes before.** Either that compression is a uniform loss, or that it wipes out memorized text and so cleans the model.
   Both are half right.
5. **Discourse and tone.** Neutral, academic, impersonal, in plain English. Short sentences. No dashes as pauses, no adjectives of importance.
   The new terms (memorized advantage, shared preferences, own preferences) are defined once, with one worked question.
6. **Structure.**
   1. Introduction: the engineer's question, why earlier evidence cannot answer it (different texts and scales on each side), the claim.
   2. What was known: compression and memorization, compression and facts, randomized exposure.
   3. Design: Hubble models, the gap, memorized and shared parts on one scale, settings, the reserved half and the rules fixed before opening it.
   4. Results: (a) memorized answers weaken more; (b) also at equal size; (c) about half of it is not special to memorization; (d) the score hides it;
      (e) training on tests also moves questions never inserted, and what of that failed.
   5. What it means for a benchmark reader. Limits. Data and code.
   Appendix: the rules as written with their verdicts, exploratory stage, all tables, checks and incidents.
7. **Figures.** (1) How the gap of a question splits, with a real example, and how the two halves were used. (2) Share kept of memorized, own, never
   inserted and shared answers, three models by two settings. (3) Strength kept against accuracy kept, the paradox of the title.
   Tables: models and doses; the verdicts of the five rules; equal size.
8. **Rules.** Every number comes from `results/`, through a script. What was fixed in advance, what was added later and what failed are told
   apart in the text. The wordings are those at the end of `docs/plan_investigacion.md`.
9. **Last step.** Full review by Claude Opus 5.6 at `max`, and its sound improvements applied.
