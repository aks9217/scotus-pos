# scotus-pos

This repo is for Stage 1 of the Group 18 project: how well do news-trained part-of-speech taggers, and ensembles of them, work on U.S. Supreme Court opinions? So far it holds the legal gold set, the code that builds it, the seven taggers' output on it, and their accuracy (see Results), plus the three ensembles and the full dev evaluation (see Ensembles and evaluation).

## Layout

```
scotus_pos/          code: gold set, tagger loading, tagging runs
data/gold/           the gold set: dev.tsv, test.tsv and the annotation files
                     (data/gold/README.md has the tagging conventions)
data/tagged/         the legal dev/test and WSJ 24 files with one column per tagger
data/wsj/            WSJ sections 02-21 and 24 from Homework 3 (data/wsj/README.md)
data/raw/            the source opinions (not in git; see Setup)
results/             ensemble predictions, fitted models, dev metrics and plots
tests/               unit tests (python -m pytest tests)
models/              downloaded tagger models (not in git; see Setup)
```

## Setup

You need Python 3.10 or later. The gold-set code uses only the standard library. The taggers need some libraries and their model files (about 1.5 GB in all, mostly torch), and the Stanford tagger also needs Java 8 or later:

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m scotus_pos.download_models     # fills models/ and installs the spaCy models
python -m scotus_pos.taggers             # loads every tagger and tags a test sentence
```

The tagged files in `data/tagged/` are committed, so you only need this setup to re-run a tagger or add a new one. You don't need it to score or combine the existing output.

To re-sample the gold set, you also need the source corpus. Put `opinions_deduplicated.jsonl`, from the team's Hugging Face dataset, in `data/raw/`. 

## File format

Every `.tsv` file has one token per line, with tab-separated columns and a blank line between sentences, as in Homework 3. The first column is `TOKEN`, the second is `GOLD`, and the files in `data/tagged/` add one column per tagger. Comment lines name the columns and give each sentence's ID and text:

```
# columns = TOKEN	GOLD
# sent_id = wol-100009-s00065
# text = Atlantic Transport Co. v. Imbrovek, 234 U.S. 52, 59, 60.
Atlantic	NNP
Transport	NNP
Co.	NNP
v.	IN
...
```

`_` means the token has no tag yet. A sentence ID such as `wol-100009-s00065` starts with the ID of its opinion (`wol-100009`), which you can use to group sentences by opinion.

## Commands

| Command | What it does |
|---|---|
| `python -m scotus_pos.sample_gold` | Samples 500 sentences from 90 opinions and splits them by opinion into dev (150) and test (350). Writes the manifest and the annotation files. Always picks the same sentences (`--seed 18`). It won't overwrite annotation files that already contain tags unless you pass `--force`. |
| `python -m scotus_pos.download_models` | Downloads the tagger models into `models/` and installs the two spaCy models. Skips anything already there. Name models (`nltk stanford spacy_sm spacy_trf flair stanza`) to fetch only those. |
| `python -m scotus_pos.taggers` | Loads every tagger and prints their tags for one legal sentence side by side. Reports which taggers fail to load. |
| `python -m scotus_pos.run_taggers` | Tags `data/gold/dev.tsv` and `test.tsv` and writes `data/tagged/dev.tsv` and `test.tsv` with one column per tagger. `--taggers flair stanza` runs only those and keeps the other columns. `--split wsj24` tags WSJ section 24 for the in-domain comparison. `--input` / `--output` tag any other column file. |
| `python -m scotus_pos.stats` | Prints each tagger's token accuracy on WSJ 24 and legal dev as a Markdown table (the Results table below). `--split` picks other files; scoring the legal test set needs `--final`. |
| `python -m scotus_pos.build_gold` | Builds `data/gold/dev.tsv` and `test.tsv` from the annotation files. It checks that every tag is a valid Penn Treebank tag and that no tokens were edited, and writes nothing if anything is untagged. `--allow-incomplete` writes a partial set instead. |

Add `--help` to any command to see all its options.

## Modules

| File | Contents |
|---|---|
| `sample_gold.py` | Filters out unusable sentences, splits opinions by era, samples sentences evenly across opinions, and divides the annotation work among annotators |
| `build_gold.py` | Merges the annotation files into the gold dev and test sets and checks them |
| `taggers.py` | Loads each pretrained tagger behind one method, `tag_sents(list of token lists) -> list of tag lists`. Taggers receive the gold tokens, so there is no re-tokenizing or alignment. Tags come back raw; pass them through `normalize_tag` before comparing. |
| `bigram_hmm_hw3.py` | The Homework 3 bigram HMM with Viterbi decoding. `taggers.py` trains it on WSJ 02-21 when it is loaded, which takes about a second |
| `download_models.py` | Fetches the model files |
| `run_taggers.py` | Adds tagger columns to a column file |
| `stats.py` | Scores the tagged files against gold |
| `io.py` | `read_columns` / `write_columns` for the `.tsv` format above, and the `Sentence` class |
| `tagset.py` | The Penn Treebank tagset, and `normalize_tag`, which maps OntoNotes/UD extras (`HYPH`, `NFP`, `(`, …) onto it |
| `paths.py` | Default file locations |

## Results

Token accuracy of each tagger, from `python -m scotus_pos.stats`. Gold and predicted tags are both passed through `normalize_tag` first. The legal test set has not been scored.

| Tagger | Trained on | WSJ 24 | Legal dev | Change |
|---|---|---:|---:|---:|
| NLTK | WSJ | 0.963 | 0.942 | −2.1 |
| Stanford | WSJ | 0.956 | 0.942 | −1.4 |
| spaCy small | OntoNotes 5 | 0.957 | 0.953 | −0.4 |
| spaCy transformer | OntoNotes 5 | 0.960 | 0.962 | +0.2 |
| Flair | OntoNotes 5 | 0.975 | 0.954 | −2.1 |
| Stanza | UD English | 0.955 | 0.956 | +0.1 |
| HMM (Homework 3) | WSJ 02-21 | 0.949 | 0.920 | −2.9 |

Tokens scored: WSJ 24 32,853, legal dev 4,427. Change is in percentage points.

- The HMM drops the most on legal text (2.9 points), then NLTK and Flair (2.1 each). spaCy transformer and Stanza hold steady.
- Legal dev is small: with about 4,400 tokens, a 95% confidence interval is roughly ±0.6 points, so differences of under a point between taggers are not reliable yet.
- OntoNotes 5 includes WSJ text, so the spaCy and Flair WSJ 24 scores may be inflated if section 24 was in their training data. Flair's 0.975 suggests it was.

## Ensembles and evaluation

Three ensembles combine the seven taggers' saved predictions. None of this needs the tagger models, Hugging Face or a GPU:

```
pip install -r requirements-analysis.txt   # numpy, pandas, scikit-learn, scipy, joblib, matplotlib, pytest
python -m scotus_pos.validate              # step 0 checks on data/tagged/dev.tsv
python -m scotus_pos.ensemble              # grouped folds, majority + weighted vote (out-of-fold)
python -m scotus_pos.meta_classifier       # Random Forest (same folds, out-of-fold) + final model
python -m scotus_pos.evaluate              # all dev metrics, CIs, McNemar, WSJ 24 comparison, plots
python -m scotus_pos.error_analysis        # dev-only error categories, file for manual review
python -m scotus_pos.agreement             # Cohen's kappa (needs the independent annotation files)
python -m pytest tests
```

Run them in this order. Everything is deterministic (fixed seed 18, no shuffling), so rerunning reproduces `results/` exactly.

| Module | Contents |
|---|---|
| `validate.py` | Checks that every row has all columns, no tag is missing or invalid, tokens and gold match `data/gold`, and IDs match the manifest |
| `folds.py` | 10 grouped folds by `case_group_id` (27 groups in dev); a case never appears in both training and held-out parts |
| `ensemble.py` | Majority vote; accuracy-weighted vote; tie rule; oracle; gap recovered |
| `meta_classifier.py` | Random Forest over the 7 tags, suffixes, capitalization and a WSJ-unknown flag |
| `evaluate.py` | Accuracy (overall, known/unknown, excluding "to"), per-tag P/R/F1, confusion matrices, diff vs best tagger, clustered bootstrap CIs, McNemar + Holm, plots, `--freeze`, `--final` |
| `error_analysis.py` | Rule-based candidate flags for case names, Latin, citations, noun–verb ambiguity and archaic forms |
| `agreement.py` | Pairwise Cohen's kappa from the independent annotation files; adjudication sheet for `build_gold` |

**Method decisions** (fixed before any test-set use):

- Votes use the normalized tags of all seven taggers. A missing prediction is an error; there is no abstention.
- Weighted-vote weights are each tagger's token accuracy on the training folds.
- Ties in either vote go to the tag proposed by the highest-ranked tagger, ranked by training-fold accuracy (column order on exact ties). With all-dev weights the order is spaCy transformer > Stanza > Flair > spaCy small > Stanford > NLTK > HMM.
- Random Forest: `n_estimators=300, max_features="sqrt", random_state=18`, otherwise defaults. One-hot encoding ignores unseen categories, and the encoder and forest are fitted inside each fold. The configuration was not tuned.
- Unknown word: a word form not in `WSJ_02-21.pos`, exact case-sensitive match (322 dev tokens, 7.3%).
- Bootstrap intervals resample whole case groups (2,000 resamples). Tokens in the same opinion are not independent, so McNemar p-values are optimistic; treat the intervals as the main evidence.
- The baseline is the best individual tagger on dev: spaCy transformer.
- Tuggener (2017) is reimplemented from the paper (sections 2–3, Eq. 1, Algorithm 1, Tables 3, 4 and 9):
  - diff = the share of tokens two outputs label differently;
  - the differing tokens split into corrections, new errors and changed errors, each also as a % of the differing tokens;
  - the top label changes in each class;
  - the oracle overall and for each tag.

  A unit test reproduces the paper's Table 2 example.

### Tuggener comparison (dev)

| Ensemble vs spaCy transformer | diff | Corrections | New errors | Changed errors |
|---|---:|---:|---:|---:|
| Majority vote | 1.87% (83 tokens) | 44.6% | 39.8% | 15.7% |
| Weighted vote | 1.97% (87) | 44.8% | 39.1% | 16.1% |
| Random Forest | 3.86% (171) | 73.7% | 21.6% | 4.7% |

- Voting changes few tokens, and almost 40% of its changes break a correct tag. Tuggener found the same pattern: every improved system introduces new errors.
- About 74% of the Random Forest's changes are corrections. Its most common correction is IN→TO on "to" (48% of corrections).
- Similar accuracy does not mean similar output. NLTK and Stanford differ by 0.02 points in accuracy but tag 7.45% of tokens differently.
- The oracle gain over spaCy transformer is largest for JJ (+8.1 points) and NNP (+3.1).

### Dev results

Ensemble numbers are out-of-fold. 4,427 tokens. From `results/dev_metrics.csv` and `results/dev_significance.csv`.

| System | Accuracy | 95% CI | Unknown words | Excluding "to" | Gap recovered |
|---|---:|---|---:|---:|---:|
| spaCy transformer (best single) | 0.962 | 0.953–0.969 | 0.882 | 0.975 | – |
| Majority vote | 0.963 | 0.955–0.970 | 0.891 | 0.975 | 2.7% |
| Weighted vote | 0.963 | 0.955–0.970 | 0.888 | 0.975 | 3.4% |
| Random Forest | 0.982 | 0.976–0.987 | 0.907 | 0.981 | 60.5% |
| Oracle (any tagger right) | 0.995 | 0.992–0.997 | | | |

- Majority and weighted voting do not differ reliably from spaCy transformer. The paired 95% interval for the difference includes zero, and McNemar Holm p = 1. They fix about 38 of its errors but introduce about 34 new ones. The weights are too similar (0.92–0.96) for weighting to change much: the two votes disagree on 4 tokens.
- The Random Forest is 2.0 points better than spaCy transformer: paired CI +1.4 to +2.5 points, 126 corrections, 37 new errors.
- Much of the Random Forest's gain comes from learning the gold set's conventions. The gold set tags every "to" as TO, while Stanford, both spaCy models, Flair and Stanza tag about half of them IN (the newer convention for prepositional "to"). Voting splits roughly 4–3 and gets 63 of 122 right; the forest gets all 122. It also learns "States" → NNPS, "v." → IN and "id." → FW. Excluding "to", the gain over spaCy transformer is 0.65 points.
- The Random Forest predicted a tag none of the seven taggers proposed 11 times (3 were correct). The oracle does not bound such outputs.
- `results/wsj24_vs_legal.png`: HMM (−2.9), NLTK (−2.1) and Flair (−2.1) drop most from WSJ 24 to legal text. The "to" convention lowers the legal scores of the five modern taggers.

### Error analysis (dev, reviewed)

The 219 dev tokens where spaCy transformer or an ensemble is wrong were reviewed in three passes:

1. Rule-based flags (`error_analysis.py`).
2. A category for each token drafted by an AI assistant (Claude), with a reason (`results/error_review_ai_draft.csv`).
3. Review by the team, who accepted the draft for all 219 rows (`results/error_review_confirmed.csv`).

In the paper: "Error categories were drafted by an AI assistant and verified by the authors." A token can have two categories (e.g. `latin; citation`).

| Confirmed category | Error tokens | All 7 taggers wrong | spaCy trf errors | Voting errors (maj / wtd) | RF errors | RF fixes | RF new errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Case names | 18 | 1 | 17 | 14 / 12 | 3 | 15 | 1 |
| Latin / foreign | 17 | 10 | 14 | 17 / 17 | 12 | 4 | 2 |
| Citations | 28 | 10 | 25 | 23 / 23 | 13 | 13 | 1 |
| Noun–verb ambiguity | 3 | 0 | 1 | 3 / 3 | 3 | 0 | 2 |
| Archaic English | 9 | 4 | 6 | 5 / 5 | 7 | 2 | 3 |
| Other | 157 | 6 | 118 | 117 / 118 | 51 | 96 | 29 |

- The Random Forest fixes case names almost completely (17 → 3 errors) and halves citation errors (25 → 13).
- Latin and archaic forms stay hard. Most of their errors are made by all seven taggers, so no ensemble that picks among them can fix those.
- Noun–verb ambiguity is rare here: 3 tokens.
- Most errors are "other". 61 of them are the "to" tagging rule; the rest include OCR and tokenization damage, participle vs. adjective, and small tag-rule differences.
- The rule-based flags were often wrong. They flagged 44 error tokens as case names; the review kept 18, because most were "United States" or "State" used as names of places. That is why the reviewed counts are used here.

### Outputs in `results/`

| File | Contents |
|---|---|
| `dev_predictions.tsv` | dev with MAJORITY, WEIGHTED and RANDOM_FOREST columns (out-of-fold) |
| `fold_assignments.csv` | sentence → case group → fold |
| `ensemble_weights.json` | weights and tie order for each fold, and the final all-dev fit |
| `meta_classifier.joblib`, `meta_classifier_config.json` | final Random Forest pipeline fitted on all dev, and its settings |
| `dev_metrics.csv`, `dev_per_tag.csv`, `dev_top_confusions.csv`, `confusion/` | metrics |
| `dev_diff_vs_best.csv`, `dev_label_changes.csv` | Tuggener breakdown against spaCy transformer: counts, % of differing tokens, top label changes |
| `dev_pairwise_diff.csv`, `dev_per_tag_upper_bound.csv` | Tuggener diff for every pair of systems; oracle upper bound for each tag |
| `dev_significance.csv` | paired CIs, McNemar |
| `wsj24_vs_legal.csv`, `*.png` | comparison and plots |
| `error_analysis.csv`, `error_analysis_summary.csv` | every error token with all predictions and rule flags; summary by rule flag |
| `error_review.csv` | the review sheet: rule flag, AI draft, confirmed category and reviewer for each error token |
| `error_review_ai_draft.csv`, `error_review_confirmed.csv` | the AI draft and the team's sign-off, kept separate; `error_analysis.py` merges them |
| `error_analysis_confirmed_summary.csv` | the reviewed error table above |
| `environment.txt` | Python and library versions |

To load the final Random Forest:

```python
import joblib
from scotus_pos.ensemble import load_table
from scotus_pos.meta_classifier import build_features
model = joblib.load("results/meta_classifier.joblib")
table = load_table("some_tagged_file.tsv")        # needs the seven tagger columns
tags = model.predict(build_features(table))
```

### Final test run (done, once)

1. After team sign-off, `python -m scotus_pos.evaluate --freeze` recorded the baseline, the weights, and SHA-256 hashes of the models and the ensemble code in `results/frozen_config.json`.
2. `python -m scotus_pos.evaluate --final` was run once. It refuses to run if there is no frozen config or if any frozen file has changed. Outputs are in `results/final/`.

Legal test set (350 sentences, 63 opinions, 10,664 tokens); baseline = spaCy transformer:

| System | Dev | Test | Test 95% CI | Gap recovered (test) |
|---|---:|---:|---|---:|
| spaCy transformer | 0.9616 | 0.9597 | 0.953–0.965 | – |
| Majority vote | 0.9625 | 0.9601 | 0.955–0.965 | 1.1% |
| Weighted vote | 0.9627 | 0.9597 | 0.954–0.965 | 0.0% |
| Random Forest | 0.9817 | 0.9786 | 0.973–0.983 | 57.4% |
| Oracle | 0.9948 | 0.9927 | 0.990–0.995 | – |

- The Random Forest beats spaCy transformer by 1.89 points (paired CI +1.46 to +2.34; McNemar Holm p < 0.001). Neither vote differs significantly from the baseline.
- Excluding "to", the Random Forest still leads: 0.9781 vs. 0.9705.
- Tuggener breakdown vs. spaCy transformer: the Random Forest changes 3.84% of tokens (70.4% corrections, 21.0% new errors, 8.6% changed errors). Of its 288 corrections, 123 are IN→TO.
- All test scores fall within the dev 95% CIs; test is 0.2–0.3 points lower for the ensembles.

### Open issues

- Inter-annotator agreement: the independent annotation files (`data/gold/annotation/agreement/A1.tsv` etc.) are not in the repo. `python -m scotus_pos.agreement` reports "not available" until they are added.
- The "to" convention mismatch is kept as is and reported separately; nothing in the gold set or `normalize_tag` was changed.

## Rules for the test set

Do all tuning, weight fitting and error analysis on `dev.tsv`. Score each final system on `test.tsv` once.
