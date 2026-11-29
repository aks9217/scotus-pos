# Case-outcome classification

This package classifies whether the Supreme Court gave the petitioner a favorable outcome. It is separate from the word-level POS tagging forest. Existing corpus matching yields 62 usable labels out of 153 source documents: 28 favorable and 34 without apparent petitioner favor. No missing answers are guessed.

## Input selection and measurements

Use verified oral-argument transcript text when available; otherwise use the original cleaned written ruling. Citation and date conflicts trigger the ruling fallback. Keep all selected speakers and argument/reargument sessions together as one case. The accepted run used 17 oral arguments and 45 written rulings.

Tokenize within each source text unit, preserving speaker/session IDs and character offsets. Run the seven existing taggers unchanged. For each tagger, pool its 45 normalized POS counts across the entire case and divide by all tagged tokens, including punctuation. For example, 200 NN tags among 1,000 tokens gives an NN proportion of 0.20. Seven taggers times 45 tags gives exactly 315 inputs. Each 45-tag block sums to one. Raw counts and case/source/outcome/date/identity metadata stay outside the model inputs. No Gunning Fog or ideology measurements are used.

## Development procedure and observed result

Use five stratified development folds, seed 18, holding every case out once. Each forest has 200 trees, minimum leaf size 2, square-root feature sampling and one worker, with no tuning search. Compare with the most common outcome in each training fold. Save a separate all-development model for later inference; its training accuracy is not evaluation.

| Text group | Cases | Forest correct / accuracy | Baseline correct / accuracy |
| --- | ---: | ---: | ---: |
| All cases | 62 | 33 / 53.23% | 34 / 54.84% |
| Oral arguments | 17 | 8 / 47.06% | 8 / 47.06% |
| Written rulings | 45 | 25 / 55.56% | 26 / 57.78% |

Overall macro-F1 is 0.5032 versus 0.3542. Source breakdowns reuse the same mixed-source held-out predictions, not separate source-specific training. The forest did not beat baseline accuracy. No final outcome holdout was created or scored, and the original POS final test was not accessed.

## Fresh setup and reproduction

From the repository root, create a Python 3.12 environment and install the outcome requirements. This includes the original seven tagger libraries, a process-local Java runtime, and the forest dependencies. The separate model store prevents changing the original POS resources.

```sh
python3.12 -m venv .venv-outcomes
.venv-outcomes/bin/python -m pip install -r requirements-outcomes.txt
.venv-outcomes/bin/python -m outcome_prediction.download_models
```

Download `opinions_deduplicated.jsonl` from the existing [source dataset](https://huggingface.co/datasets/yuyanghu06/scotus-cleaned-opinions-153) into `data/raw/`. The file must retain its original SCDB matching/provenance fields. `docs/outcomes/oral-candidates.json` contains the recorded metadata-only Oyez candidates; selection rechecks the live citation/dates and records raw response provenance. A fresh checkout must retrieve its Oyez cache before `--offline` can work.

```sh
.venv-outcomes/bin/python -m outcome_prediction.enrich --source data/raw/opinions_deduplicated.jsonl
.venv-outcomes/bin/python -m outcome_prediction.assemble --source data/raw/opinions_deduplicated.jsonl
.venv-outcomes/bin/python -m outcome_prediction.tag_cases --batch-size 128
.venv-outcomes/bin/python -m outcome_prediction.features
.venv-outcomes/bin/python -m outcome_prediction.train
```

These commands rebuild/tag/train the outcome experiment; do not run them merely to read its existing results. They do not score the original final POS test. After successful retrieval, add `--offline` to `assemble` to reuse cached responses. Generated data go to ignored `data/outcomes/`, models to `.outcome-models/`, and outcome reports/model to ignored `results/outcomes/`.

To use the already fitted model, see the [published bundle and loading instructions](https://huggingface.co/datasets/yuyanghu06/scotus-cleaned-opinions-153/tree/ruling-classifier/ruling-classifier). It requires 315 correctly ordered proportions, not raw text, and does not include pretrained tagger weights.

## Limits and attribution

Written rulings are produced after the decision and can reveal its result. This is retrospective mixed-text classification, not future forecasting. Even oral-only scores above arise from mixed-source development training. Small sample size, text timing/source differences, inherited case joins, consolidated/combined documents and POS errors limit interpretation. The measurements do not establish causation, argument quality or original trial-defendant outcomes.

Oyez transcript content is attributed to [Oyez](https://www.oyez.org/) under its [CC BY-NC 4.0 content terms](https://www.oyez.org/views/static/license.html). Raw transcript responses and pretrained tagger weights are not committed. Recorded candidate research is not a guarantee that current transcript availability is unchanged.
