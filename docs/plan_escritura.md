# Writing plan (draft, to be confirmed by the user)

1. **Intention.** Let anyone who reads a compressed model's benchmark score know whether the drop means lost
   skill or lost memorized answers.
2. **Reader.** An engineer choosing a 4-bit model who has seen "only two points lost" and does not know the
   memorization literature.
3. **Central claim.** Open until the confirm half is scored. It will be one sentence on whether memory or
   skill goes first, with its interval.
4. **Discourse and tone.** Neutral, academic, impersonal, in plain English.
5. **Structure.** One worked example of a score drop split in two; why random exposure allows it; the known
   result reproduced; the same-scale result; the test at equal margin; what a reader of benchmarks should do;
   limits.
6. **Figures.** (1) Retention of memory against retention of skill, by compression level. (2) Flip rate at
   equal margin. (3) A benchmark drop split into its two parts by share of contaminated items.
7. **Rules.** Every figure comes from `results/`. What was fixed in advance and what was added later is said.
8. **Venue.** For the user to decide. Nothing is published without their yes.
