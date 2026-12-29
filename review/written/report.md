# Independent check of the written-answer test

Checked on 2026-12-29. Everything here was recomputed from `answers.csv.gz`, `items.csv`, `gaps.csv.gz` and the suite's own PopQA rows.
No model was loaded and nothing in the worktree was changed. Intervals are 95%. "Share" is the share of the added points kept at 4 bits unless pruning is named.

## Result in short

- **The numbers reproduce.** With the project's definition, none of the 906 estimates in `written.csv` differs by more than 0.000005.
- **Eleven of the twelve comparison verdicts and all six share verdicts reproduce.** The other one, "the first model keeps less than strength" at 4 bits, depends on the seed.
- **Three readings are wrong or too strong:**
  1. The gain on questions never inserted is not "format alone".
  2. "Most stays" in the 100B models rests on the 65 questions with 256 copies.
  3. "No more than strength" hides a change of sign: less at 16 and 64 copies, more at 256.

## 1 and 2. Blind recomputation and comparison

`recompute.py` was written from the plan's text before any project code or result was opened. Its tables are `accuracy.csv` and `shares.csv`.

| Model | Points added, intact | Share at 4 bits | Rule | Minus choice | Minus strength |
|---|---|---|---|---|---|
| First | 0.620 [0.587, 0.652] | 0.711 [0.639, 0.782] | most stays | -0.30 [-0.40, -0.21] | -0.069 [-0.139, 0.001] |
| Second | 0.606 [0.573, 0.640] | 0.669 [0.596, 0.741] | most stays | -0.28 [-0.38, -0.18] | -0.049 [-0.119, 0.021] |
| Third | 0.358 [0.319, 0.399] | 0.405 [0.273, 0.536] | cannot be told | -0.35 [-0.53, -0.17] | -0.267 [-0.396, -0.139] |

At 30% pruning: 0.311 (most is lost), 0.427 (cannot be told), 0.284 (most is lost). All three keep less than the choice and less than strength.

**One difference of definition.** The plan says "the text starts with any form". The code asks for whole words. I first read it as a plain prefix.
That moves 234 of the 906 estimates by more than 0.001. The largest moves are 0.028 in a share for `starts` and 0.094 for `inside`, both at a single number of copies.
The headline shares become 0.712, 0.669 and 0.406 at 4 bits. No rule verdict changes. The whole-word reading is the better one; the text should say "whole words".

**The rule was not touched.** `src/written.py`, `src/write.py` and the rule are the same as in commit 7e390aa, made before the run.

## 3a. Do the verdicts move?

| What was changed | Share verdict, 4 bits | Against the choice | Against strength |
|---|---|---|---|
| Reading (4), interval (percentile, basic, normal) | never | never | first: whole line gives no difference. Second: first form gives "keeps less" |
| No standard model | never | never | first: keeps less in the four readings. Second: as with the standard model |
| 60 seeds with 2000 draws | never | never | **first: "keeps less" in 26, "no clear difference" in 34**. Second and third: never |
| Answers resampled instead of questions | never: 0.71 [0.62, 0.81], 0.67 [0.59, 0.75], 0.41 [0.24, 0.55] | not run | not run |

With 100,000 draws the first model against strength is -0.069 [-0.1388, 0.0005], p = 0.051. It is a coin toss at the limit, not a finding.
Under pruning, the second model's "cannot be told" becomes "most is lost" in the other three readings.
Files: `variants.csv`, `seeds.csv`, `out_long.txt`, `out_readings.txt`.

## 3d first, because it changes the reading: which copies carry the result

| Copies (questions) | First: share | against strength | Second: share | against strength | Third: share | against strength |
|---|---|---|---|---|---|---|
| 16 (355) | 0.55 [0.32, 0.79] | less | 0.39 [0.09, 0.66] | less | gain too small | not told |
| 64 (120) | 0.56 [0.46, 0.66] | less, -0.24 | 0.51 [0.41, 0.61] | less, -0.21 | 0.39 [-0.02, 0.73] | not told |
| 256 (65) | 0.89 [0.78, 0.99] | **more, +0.14 [0.05, 0.24]** | 0.86 [0.75, 0.97] | **more, +0.15 [0.04, 0.25]** | 0.42 [0.28, 0.56] | less, -0.24 |
| 16 and 64 only | **0.56 [0.46, 0.65]** | less | **0.49 [0.40, 0.59]** | less | 0.34 [-0.03, 0.63] | less |
| All, each question counting once | 0.64 [0.56, 0.73] | less | **0.58 [0.50, 0.67]**, not told | less | 0.37 [0.18, 0.54] | less |

- **100B models.** Without 256 copies neither passes "most stays". 256 copies keep more than 64 by 0.33 [0.18, 0.48] and 0.35 [0.21, 0.50]. They carry 46% and 48% of the points with 12% of the inserted questions.
- **Third model.** 256 copies give 79% of the points added and 77% of the points lost. Of 64 answers right when intact, 33 are lost. The other two numbers of copies add little (5.8 and 16.4 points), so they say almost nothing about the share.

**What may be said of the third model.** At 4 bits its share cannot be placed on either side of one half. It kept less than strength and less than the choice.
It also kept less than the first and second models, by 0.31 [0.17, 0.45] and 0.26 [0.12, 0.41]. This last comparison was not planned.

**What may not be said.** That most is lost in it, or that more training text makes memory more fragile (one training run of each size, and the copies are diluted in more text).

**Of copies at large.** Not "written memory survives", nor "more copies protect" as a law. In the two 100B models 256 copies kept more than 64. The third does not show it (+0.04 [-0.34, 0.45]).
Files: `copies.csv`, `out_copies.txt`.

## 3b. What is written instead

268 answers were right when intact and wrong at 4 bits (91, 98 and 79 by model; 16 to 256 copies). All were classified by rule. I read 118 of them, and the 25 won.

| Written at 4 bits | Answers | Part |
|---|---|---|
| Short name, an accepted answer of another question of the same relation | 93 | 35% |
| Short name, another one | 127 | 47% |
| Right first word, then something else | 34 | 13% |
| Right first letters, then something else | 13 | 5% |
| Sentence | 1 | 0% |
| Broken or empty text | 0 | 0% |

- **The form stays and the content goes.** Examples: `Serbia -> Vietnam`, `Akira Kurosawa -> Woo Shik Theseus`, `Harold Lloyd -> Harold Becker`, `Brad Falchuk -> Brad Falchoff`.
- **It is lost at the start.** 236 of 268 (88%) part at the first word and 32 later. By tokens, 221 (82%) part at the first.
- **The choice does not see it.** In 229 of the 268 (85%) the model still picks the right answer among four at 4 bits.
- **The reverse is rare.** 25 answers were won, 24 of them with 16 copies. None was won at 256.
- **Scoring is a little strict.** One lost answer I read is arguably right (`Catholic Church -> Catholicism`). It does not matter for the result.

Files: `changed.csv` (every case), `out_eye.txt` (those read), `out_errors.txt`.

## 3c. Does the intact lead explain the loss?

Only in small part. Among 722 answers right when intact:

- 64% are lost when the nearest gap was 2 logits or less (36 of 56), and 25% when it was above 8 (55 of 223).
- The gap ranks lost below kept answers with an area under the curve of 0.64 (0.60, 0.63 and 0.70 by model). It explains 5% of the deviance (2%, 4% and 11%).
- With the gap held, copies still matter (p = 0.0008, 0.001 and 0.01). The third model loses more at the same gap (log-odds +0.50, standard error 0.21).

The gap is the lead over three given rivals at the first token where they differ. Writing has to beat every token. So "the lead explains the loss" is not supported with this measure. A lead over the whole vocabulary was not saved.

## 3e. Points gained on questions never inserted

| | First | Second | Third |
|---|---|---|---|
| Intact | 7.6 [6.1, 9.1] | 7.2 [5.7, 8.7] | 8.6 [7.0, 10.1] |
| 4 bits | 4.7 | 5.3 | 7.0 |
| Change | -2.8 [-4.1, -1.5] | -1.9 [-3.1, -0.8] | -1.6 [-2.9, -0.2] |
| Intact, answer anywhere in the line | 2.4 | 2.0 | 2.3 |

**It is not format alone.** Intact, by kind of question (`zero_copies.csv`):

| Questions with zero copies | n | First | Second | Third |
|---|---|---|---|---|
| Genre, sport, religion, country, occupation | 595 | +26.2 | +27.1 | +29.9 |
| Names and places | 1388 | -0.4 | -1.3 | -0.6 |
| Answer inserted through other questions | 865 | +17.1 | +17.7 | +20.2 |
| Answer never inserted | 1118 | +0.2 | -0.9 | -0.4 |

- The whole gain is in relations with few possible answers, where the same answer was inserted through other questions. When an answer had more than 256 such copies, the first model writes it right in 56% of cases and its standard model in 11%.
- In those 865 questions the choice among four also gains 11 to 14 points. About 40% of the written gain (7 to 8 points) stays when an answer anywhere in the line counts.
- So part is format (the standard models write "He is a politician") and part is answers learned from other inserted questions. The two cannot be separated cleanly here.

**Does subtracting it bias the share?** Little, and no verdict of the 100B models changes:

| What is taken off | First | Second | Third |
|---|---|---|---|
| The rule | 0.71 | 0.67 | 0.41 |
| Nothing at zero copies | 0.70 | 0.68 | 0.49 [0.38, 0.59] |
| The intact gain, in both settings | 0.67 | 0.64 | 0.36 [0.23, 0.49] |
| Out of the room left above zero copies | 0.68 | 0.65 | 0.40 |
| Only questions whose answer was never inserted elsewhere | 0.64 [0.55, 0.73] | 0.61 [0.52, 0.69] | 0.35 [0.18, 0.51] |

The last row is the cleanest: there the gain at zero copies is nil, so nothing depends on the subtraction. It gives lower shares, and all three models keep less than strength. These splits were made after seeing the data.

## 3f. What else a hostile reviewer would raise

- **Length limit: harmless for the rule.** 3354 of 37,845 answers reach 16 tokens with no new line (tokens counted by encoding the text again). Of these, 3301 are from the standard models. Only 2 could still have become right by starting. The limit does lower the standard models in the "inside" reading.
- **Empty answers:** 1.
- **Short forms.** PopQA accepts "in" and "IN" for India, so any sentence starting with "In" counts as right. That happened 12 times, all in the standard models at zero copies: 5 do say India and 7 are right by chance. 49 of 4420 right answers rest on a form of 3 letters or fewer. Without those questions: 0.69, 0.66, 0.40, with the same share verdicts.
- **Chance.** Against the answer of another question of the same relation, exposed models match in 3.1% to 4.5% of cases and standard ones in 0.3% to 1.3%.
- **Repeated questions:** none. **Repeated answers:** 247 of the 540 inserted questions (46%) have an answer also inserted through others, so their answer had more copies than the label says.
- **Few-answer relations left out:** 0.66 [0.58, 0.73], 0.61 [0.53, 0.70], 0.34 [0.19, 0.49]. The third would then read "most is lost".
- **Not three independent replications.** The three exposed models saw the same questions with the same copies, and the first two share one standard model. There is one training run of each.
- **Two scales.** Strength is in logits and accuracy is a threshold. At 256 copies accuracy starts at 98% to 100%, so strength can fall unseen. That is why the comparison changes sign with copies.

## 4. Wording

**(1) "Written out, the added accuracy falls more than the choice among four does, in the three models." Supported.** It holds in every reading, seed and interval, and under pruning. For the third model it is shown only at 256 copies and in the mean. Allowed:

> Averaged over 16, 64 and 256 copies, the models kept a smaller share of the added accuracy when they wrote the answer than when they chose among four, in the three models and at both settings.

**(2) "At 4 bits, most of the added written accuracy stays in the two 100B models (0.71 and 0.67); in the 500B model it cannot be told (0.41, interval 0.27 to 0.54)." True under the rule, but not alone.** Allowed:

> At 4 bits the two 100B models kept 0.71 [0.64, 0.78] and 0.67 [0.60, 0.74] of the added written accuracy. This rests on the questions inserted 256 times (0.89 and 0.86); at 16 and 64 copies they kept about half (0.56 [0.46, 0.65] and 0.49 [0.40, 0.59]). In the 500B model it cannot be told whether most stays (0.41 [0.27, 0.54]).

**(3) "Written accuracy keeps no more than strength does: less in the first and third models, no clear difference in the second." Not supported as written.** Allowed:

> On average over copies, written accuracy did not keep more than strength in any model. It kept less in the 500B model (-0.27 [-0.40, -0.14]). In the 100B models the average difference is not clear (-0.07 [-0.14, 0.00] and -0.05 [-0.12, 0.02]), because it changes sign: less at 16 and 64 copies, more at 256.

Say in the record that the fixed rule, with its own seed, gave "keeps less" for the first model, and that the limit moves with the seed.

**(4) "The choice among a few answers hides most of the weakening." Supported at 4 bits in the 100B models only.** The loss seen by the choice, over the loss seen in writing, is -0.04 [-0.34, 0.22], 0.17 [-0.08, 0.41] and 0.41 [0.14, 0.69]. Under pruning it is 0.34, 0.17 and 0.51 [0.28, 0.78]. Allowed:

> At 4 bits the choice among four showed almost none of the loss in the 100B models (-1% and 6% of the added points, against 29% and 33% in writing) and part of it in the 500B model (24% against 59%).

## Problems by severity

1. **High.** "By format alone" (plan, line 607) is contradicted by the data. Call it "the gain on questions never inserted" and say where it comes from.
2. **High.** "Most stays" hides that 16 and 64 copies keep about half. Give the shares by copies beside the mean.
3. **High.** Statement 3 mixes a verdict that depends on the seed with a mean of opposite signs.
4. **Medium.** The third model's result is 65 questions with 256 copies.
5. **Medium.** For 46% of the inserted questions, "copies" is not the number of copies of the answer.
6. **Medium.** Statement 4 does not hold for the third model.
7. **Medium.** The three models share questions and copies, and two share a standard model.
8. **Low.** The plan does not say that forms are matched as whole words; the form "in"; the length limit in the "inside" reading.

## Limits of this check

- The splits by copies, by repeated answers and by relation were chosen after seeing the data, with no correction for their number.
- The kinds in 3b come from a rule of mine. "Another name" was not checked to be a real person or place.
- `recompute.py` was edited once after the blind run, to correct a field it did not use (the number of copies in the suite's rows). A resampling shortcut replaced the slow one in `common.py`. The blind tables did not change.

## Files

`recompute.py` (blind) · `common.py`, `compare.py`, `robust.py`, `errors.py`, `other.py`, `zero.py`, `eye.py` · tables `accuracy.csv`, `shares.csv`, `compare.csv`, `variants.csv`, `seeds.csv`, `copies.csv`, `changed.csv`, `zero_copies.csv`, `scored.csv.gz` · printed output `out_*.txt`

Note of the repository: `scored.csv.gz` is not kept here. `common.py` makes it again when it is missing.
