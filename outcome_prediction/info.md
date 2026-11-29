# Case-outcome classification code

This is a separate experiment from the word-level POS combiner. It uses verified oral-argument text when available and the original written ruling otherwise, following the requested fallback. Written rulings are post-decision: the mixed-source experiment is retrospective classification, not evidence of forecasting future decisions.

- `enrich.py` builds nullable petitioner-favorable labels from existing source citation/date matches.
- `arguments.py` caches Oyez responses and verifies citations and dates.
- `assemble.py` chooses verified oral turns or a full written-ruling fallback, retaining provenance and keeping sessions within their case. Its default audited URL inventory is `docs/outcomes/oral-candidates.json`.
- `runtime.py` locates the unchanged `scotus_pos/` package in this repository root and keeps outcome resources in `.outcome-models/`.
- `download_models.py` reuses the seven existing taggers' resource downloader in the separate outcome environment.
- `tag_cases.py` preserves text-unit/token boundaries and runs the seven unchanged taggers. Cached outputs require matching source, library and tagger-code hashes.
- `features.py` pools whole-case tag counts and produces exactly 315 POS proportions. Labels, identities and source/timing metadata stay outside prediction inputs.
- `train.py` compares a fixed 200-tree forest with a training-majority baseline in five case-level development folds, then saves an all-development inference bundle.
- `tests/` contains portable fixtures and optional checks of regenerated local artifacts; see its [guide](tests/info.md).

See [process and commands](../docs/outcomes/process.md) for setup and limits. The [published saved model and development results](https://huggingface.co/datasets/yuyanghu06/scotus-cleaned-opinions-153/tree/ruling-classifier/ruling-classifier) remain on the dataset repository's separate branch. This code does not run or score the original POS final test.
