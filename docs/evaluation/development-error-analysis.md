# What the development errors show

Reviewed November 26, 2026. These observations use the existing held-out predictions for 150 development sentences, 4,427 tokens and 27 source opinions. No model was loaded, retrained or tuned. No final legal test was opened.

The comparison is against the development-selected best individual tagger, spaCy transformer (`SPACY_TRF`). “Correct” below means agreement with the supplied gold label. It does not establish that the gold label itself is beyond dispute.

## What changed

| Baseline and Random Forest result | Tokens |
| --- | ---: |
| Both correct | 4,217 |
| Baseline wrong, forest correct | 121 |
| Baseline correct, forest wrong | 40 |
| Both wrong | 49 |
| Total | 4,427 |

The forest makes 89 errors versus the baseline's 170: 81 net fewer errors, a 1.83 percentage point accuracy gain. The improvement is uneven. Of the 121 corrections, **61 are the token `to`**, where the baseline predicts `IN` and gold/forest use `TO`; 12 are `v.` and 9 are `States`. These three strings account for 82 corrections. The forest is learning repeated tag conventions and patterns, which is useful for this dataset, but the overall gain should not be described as proof of broadly improved legal understanding.

The documented annotation rules call for `v.` as `IN`, `States` as `NNPS`, Latin terms as `FW`, and citation signals such as `Cf.` as `VB`. Results depend partly on these choices and on the conversion of taggers' different tag inventories. Keep those choices explicit in the paper rather than treating every disagreement as a grammatical failure.

## What the fuller scores add

There are 4,105 known and 322 unknown development tokens relative to the **exact-case WSJ 02–21 reference vocabulary**. This is a common reference, not proof of what every pretrained tagger has seen.

| Subset | Baseline correct | Random Forest correct | Net change |
| --- | ---: | ---: | ---: |
| Known | 3,973 / 4,105 (96.78%) | 4,051 / 4,105 (98.68%) | +78 tokens |
| Unknown | 284 / 322 (88.20%) | 287 / 322 (89.13%) | +3 tokens |

Most of the total gain therefore comes from already-known words. Avoid describing this result chiefly as a solution to unfamiliar legal vocabulary.

The paired whole-opinion bootstrap interval for the forest's development gain is **+1.27 to +2.38 percentage points**, using 10,000 shared draws with seed 18. The forest's own accuracy interval is 97.24–98.63%. These are sampling intervals for the existing predictions, not results from retraining the system on new data.

Majority voting loses one correct token; weighted voting gains five. Their paired intervals are −0.41 to +0.36 and −0.26 to +0.48 percentage points respectively. Both include no improvement, so the development evidence supports the forest more strongly than either voting scheme. This remains development-selected evidence.

The seven-base-tagger any-correct reference score is 99.48%. The forest recovers 55.10% of the baseline-to-reference gap. This reference describes choosing among the taggers' proposed labels; the forest is not mathematically restricted to those choices. Do not call it an absolute ceiling for every classifier.

## Concrete examples

Locations below are development sentence IDs and **zero-based** token positions. The gold/reference label is shown separately from model predictions. These are selected inspected examples, not an independently annotated error taxonomy.

| Case | Location | Gold | Baseline → forest | Interpretation |
| --- | --- | --- | --- | --- |
| Case-name separator fixed | `wol-105835-s00055:21`, `v.` in `Western Fuel Co. v. Garcia` | `IN` | `NNP → IN` | The forest matches the dataset's explicit rule for case-name separators. |
| Citation signal still missed | `wol-105835-s00055:36`, `cf.` before `Just v. Chambers` | `VB` | `FW → NN` | The prediction changes but remains wrong; this is a changed error, not a correction. |
| Case name damaged by combination | `wol-105835-s00055:37`, `Just` | `NNP` | `NNP → RB` | The forest introduces an error on a case-name token that the baseline got right. |
| Latin/foreign expression still missed | `wol-108713-s00492:3`, `amicus` | `FW` | `NN → NN` | Both systems miss the label prescribed by the project conventions. |
| Noun–verb error introduced | `wol-96529-s00045:24`, `train` in `denied as to train four` | `NN` | `NN → VB` | The forest misreads a common word in context; a higher aggregate score does not remove ordinary ambiguity. |
| Older legal usage | `wol-2620739-s00049:36`, `said` in `discharge said Roby` | `JJ` | `VBN → VBD` | Both miss the reference adjective use. The other `said` occurrences at positions 58 and 65 also remain wrong. |
| Source-text damage | `wol-2680439-s00546:41`, `rea-` in `rea- soning` | `NN` | `NN → JJ` | Splitting one word creates unusual tokens; this is also an input-quality issue. |
| Source-text damage | `wol-2812588-s00525:8` and `:10`, `[ T ] he` | `DT` / `DT` | `FW → NNP` / `PRP → PRP` | The pieces of `The` are not normal standalone words. Do not use these errors alone to claim a language-understanding weakness. |

Other inspected residuals include `§`, `id.`, `ibid.`, plural proper nouns, ordinal dates, and adjective/noun or adjective/participle disagreements. The largest forest confusion cell is gold `JJ` predicted `NN` (10 tokens), followed by gold `NN` predicted `JJ` (6). Those are development counts, not estimates of all legal text.

## How to use the generated categories

The evaluator exports complete error/change rows with context and provisional flags. Citation patterns, a finite Latin/older-word list, proper-noun tags and noun–verb confusions help find examples. Flags can overlap, and proper-noun flags do not prove a token is a case name. An older-word marker does not establish an archaic construction. Treat category counts as screening summaries; the examples above supply human interpretation of concrete contexts.

## Annotation evidence that remains missing

The repo has merged gold labels and documented conventions. It does **not** contain the independent per-annotator labels or adjudicated common-sentence records needed to reproduce the planned 50-sentence agreement round. A sampling summary saying 50 sentences were allocated does not establish that three people independently tagged them or agreed.

Some individual choices also warrant adjudication. For example, `wol-112218-s00051:16` labels `sideswiped` as `VBN` in the clause `the police cruiser had pulled alongside the fleeing car and sideswiped it`. The baseline agrees with that label and the forest predicts `VBD`. The available context alone does not justify counting the model's disagreement as a clear semantic error without reviewing the full annotation rule and how the shared auxiliary is analyzed. The example illustrates why a gold-label review is separate from score calculation. No gold labels were changed during this work.

Before making a strong final claim, obtain the actual independent annotation/adjudication records and calculate agreement. Do not substitute agreement among model predictions or a duplicate of the merged gold labels for human agreement.

## Reporting limits

Use development-only wording. Scores and any intervals use the existing predictions, and this data has already supported model design and baseline selection. Whole-opinion resampling reflects variation across these sampled opinions; it does not include retraining uncertainty or verify all official case identities. Token-level McNemar probabilities are exploratory because words from the same opinion are related. Neither these scores nor the selected examples establish final-test performance.

The generated metrics and examples were independently cross-checked in the completed local development evaluation. Use the repository README to regenerate evaluation from saved development predictions. Generated reports remain under ignored `results/evaluation/`; no final-test performance is claimed.
