# scotus-pos

This repo contains Stage 1 of the Group 18 project: how well do news-trained part-of-speech taggers, and ensembles of them, work on U.S. Supreme Court opinions? It holds the legal gold set, the code that builds it, the seven taggers' output, and their accuracy (see Results). The ensemble implementation adds majority voting, accuracy-weighted voting, and a Random Forest combiner, checked on development data only. A separate `outcome_prediction/` package uses whole-case POS proportions to classify petitioner-favorable outcomes from oral arguments or written rulings. That mixed-text experiment is retrospective classification, not forecasting.

## Layout

```
scotus_pos/          code: gold set, tagger loading, tagging runs
data/gold/           the gold set: dev.tsv, test.tsv and the annotation files
                     (data/gold/README.md has the tagging conventions)
data/tagged/         the legal dev/test and WSJ 24 files with one column per tagger
data/wsj/            WSJ sections 02-21 and 24 from Homework 3 (data/wsj/README.md)
data/raw/            the source opinions (not in git; see Setup)
models/              downloaded tagger models (not in git; see Setup)
```

## Setup

You need Python 3.11 or later for the full requirements, which now include the ensemble dependency. The gold-set code uses only the standard library. The taggers need some libraries and their model files (about 1.5 GB in all, mostly torch), and the Stanford tagger also needs Java 8 or later:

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

## Combine saved predictions (development only)

Use Python 3.11 or later for the ensemble dependency (the local environment uses Python 3.12). The example commands create a separate Python environment. Combining the committed predictions requires no pretrained tagger libraries, model downloads, Java, or new tagging runs:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-ensembles.txt
.venv/bin/python -m scotus_pos.run_ensembles
```

The command reads **only** `data/tagged/dev.tsv` and the vocabulary from WSJ training sections 02–21. It never opens or scores the final legal test. `--output-dir` changes the destination; `--folds` and `--seed` default to 10 and 18. No final-test option is provided.

- **Majority:** one vote from each of the seven taggers.
- **Weighted:** a tagger's vote weight is its token accuracy on the current development training fold.
- **Random Forest:** inputs are each tagger's proposed tag, the token's lowercase final 1–3 characters, uppercase/titlecase/initial-uppercase flags, and whether the exact-case token is absent from WSJ 02–21. Whole-token identity, source IDs, and gold tags are not features. Fixed settings: 200 trees, minimum 2 samples per leaf, square-root feature sampling, seed 18, one worker.
- Gold and predicted tags use the existing `normalize_tag` mapping. Voting ties go to the first tag proposed in this fixed order: NLTK, Stanford, spaCy small, spaCy transformer, Flair, Stanza, HMM. No held-out labels determine ties.

The command holds out one portion of development opinions at a time using 10-fold `GroupKFold`. All sentences from an opinion stay together. Weights, feature categories and the forest are fitted on the other nine portions, then predict the held-out portion. The reported ensemble accuracies use only those held-out predictions. This separates training from evaluation inside development data; it does not establish that different opinion documents from the same court case are grouped together. These are development comparisons, not final-test results, and no improvement is assumed.

Outputs are separate from the original data, under the ignored `results/ensembles/` directory:

| File | Contents |
| --- | --- |
| `dev_oof.tsv` | Original development rows plus `MAJORITY`, `WEIGHTED`, and `RANDOM_FOREST`; each ensemble prediction was made while its opinion was held out. |
| `dev_metrics.json` | Development accuracy, each fold's training/validation opinion IDs and training-only weights, feature/model settings, library version, source hashes, and explicit final-test-unrun status. |
| `ensemble.joblib` | Combiner refitted on all development data, including vote weights, WSJ vocabulary, feature encoder and forest, for later prediction. Its training accuracy is not reported as evaluation. |

The Python API supports `EnsembleModel.fit(sentences, vocabulary)`, `predict(sentences)`, `save(path)`, and `EnsembleModel.load(path)`. Predictions are a dictionary from ensemble column name to sentence/token tag lists. Gold labels are ignored by `predict`; they are required by `fit`. Load only trusted local model bundles. The current user instruction is to leave the final test unrun; future final evaluation requires a separate explicit instruction.

## Evaluate saved development predictions

```sh
.venv/bin/python -m scotus_pos.evaluate_dev
```

This separate command reads the existing `results/ensembles/dev_oof.tsv` and `dev_metrics.json`, verifies their consistency with the original development rows and source hashes, and evaluates all ten systems. It does **not** run taggers, load a fitted model, retrain, tune, or open the final legal test. Use `--output-dir`, `--seed` and `--bootstrap` to change the report destination or sampling settings; defaults are `results/evaluation/`, seed 18 and 10,000 whole-opinion bootstrap draws.

Outputs are `evaluation.json`, readable `report.md`, `per_tag.csv`, full `confusion.csv`, and complete `errors.csv`. They cover exact-case WSJ-known/unknown accuracy, per-tag precision/recall/F1 with counts, gold-row/prediction-column confusions, and comparisons of each ensemble with the development-selected best individual (`SPACY_TRF`). Undefined subset accuracies and change/gap fractions are null; undefined per-tag scores are zero with counts shown.

Every system uses the same normalized 45-tag Penn Treebank inventory, including tags absent from development data; support and predicted counts make absent tags explicit. No macro average over absent tags is added.

Known/unknown is relative to this shared WSJ 02–21 reference vocabulary. Other pretrained taggers used different corpora, so unknown here does not mean unseen by every model.

The comparisons count changed predictions, corrections, newly introduced errors and changed errors. The oracle is correct wherever any of the seven base taggers is correct; recovered gap is `(ensemble accuracy - baseline accuracy)/(oracle accuracy - baseline accuracy)`, without clipping. A forest can propose another tag, so the selection oracle is not its strict upper bound.

Accuracy intervals and paired accuracy-difference intervals resample all 27 development opinions with replacement, retaining every token in each drawn opinion. All systems share the same draws; each sampled accuracy is correct tokens divided by total sampled tokens. These percentile 95% intervals condition on fixed saved predictions and omit model-retraining uncertainty; cross-validation training portions also overlap. Exact two-sided McNemar p values use the correction/new-error discordances. They are exploratory because tokens within an opinion are related and this is development-selected analysis.

Error rows retain source IDs, zero-based token indices, sentence context and compared tags. Citation, Latin, proper-noun, noun–verb and candidate older/legal usage markers are deterministic, overlapping **heuristics**, with marker lists/definitions/count denominators in JSON; they are not a manual linguistic audit. The older/legal marker list includes observed development words such as `said` and `therefrom`, which can have ordinary uses and do not prove archaic constructions. The development-only manifest audit checks case-group mappings as recorded, without independently verifying official case identity or final-test separation. The saved WSJ 24 overview covers only the seven base systems and acknowledges possible pretrained training overlap. Human annotation agreement cannot be computed from absent separate-rater labels and is not invented.

Consistency checks verify the original data hashes, sentence/token/gold/base alignment, complete disjoint fold coverage, training-only vote weights, votes and saved accuracies. The original generation metadata lacks an OOF output hash, so this cannot independently prove the forest's training origin; the evaluation records the actual saved OOF hash. See [development error analysis](docs/evaluation/development-error-analysis.md), [Tuggener's diff](https://aclanthology.org/E17-1018/), [SciPy exact binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html), and [cluster-resampling reference](https://www.econ.ucdavis.edu/faculty/cameron/research/Cameron_Miller_JHR_2014_July_09.pdf).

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
| `ensembles.py` | Voting, Random Forest features/fitting, and opinion-grouped development validation |
| `run_ensembles.py` | Development-only command that saves predictions, validation report, and fitted combiner |
| `evaluation.py` | Pure saved-prediction metrics, paired opinion bootstrap, errors and provenance consistency checks |
| `evaluate_dev.py` | Development-only evaluation command; no model loading, training or final legal test |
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

## Rules for the test set

Do all tuning, weight fitting and error analysis on `dev.tsv`. Score each final system on `test.tsv` once.

## Separate case-outcome classifier

The outcome forest answers a different question from the word-level POS combiner: whether the petitioner received a favorable result. Each case becomes 315 proportions (seven taggers times 45 tags). The existing 153-document source pool yields 62 usable labels: 17 inputs use verified oral arguments and 45 use written rulings under the requested fallback.

Five-fold development accuracy is **53.23% (33/62)** versus **54.84% (34/62)** for the training-majority baseline. The forest does not improve accuracy on this small sample. Post-decision rulings may reveal the result, so these are not future-forecasting results. The saved forest has 200 trees; no final outcome holdout was created or scored. The original POS final test remains unrun.

- [Process, setup and commands](docs/outcomes/process.md)
- [Outcome label definitions](docs/outcomes/outcome-labels.md)
- [Published model, schema and development results](https://huggingface.co/datasets/yuyanghu06/scotus-cleaned-opinions-153/tree/ruling-classifier/ruling-classifier)

Only source code, tests and supporting metadata/documentation are committed here. Outcome models, downloaded taggers, transcript caches, derived case tables, personal notes and project PDF stay outside the code release.
