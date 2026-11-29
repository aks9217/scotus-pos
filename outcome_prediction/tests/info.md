# Outcome classifier checks

Run from the repository root after installing outcome requirements:

```sh
.venv-outcomes/bin/python -m unittest discover -s outcome_prediction/tests -v
```

The fixture checks run without downloaded source data, Oyez responses or pretrained weights:

- `OutcomeLabelTests`: known/missing outcome codes, uncertain citation/date matches, source provenance and unknown original-defendant roles.
- `ArgumentSelectionTests` and `AssemblyProvenanceTests`: verified oral text selection, full ruling fallback, date/citation checks, rearguments and cached source integrity. Fixtures use injected responses instead of live requests.
- `TokenizationAndFeatureTests`: fake taggers, preserved turn boundaries, exact tag normalization and hand-counted pooled POS proportions.
- `OutcomeTrainingTests`: small synthetic forests, held-out case exclusion, training-fold baseline, source scores, metadata exclusion and fresh-process serialization. No real-case model is fitted.

Real-source/artifact classes are retained, but skip with an explicit reason when their ignored local inputs are missing. They expect the original corpus at `data/raw/opinions_deduplicated.jsonl`, rebuilt outputs under `data/outcomes/`, and saved development artifacts under `results/outcomes/`. They check the recorded 153-document/62-case experiment, so changed corpora or model/library settings require an explicit new experiment rather than changing expected counts silently.

`RealSourceCommandTests` rebuilds the original outcome labels offline. `RealAssemblyTests` compares selected text with cached sources and repeats assembly offline. `RealTokenizationTests` and `RealTaggedFeaturesTests` recount token offsets, all 434 saved tagger artifacts and 315 pooled shares per case. `RealOutcomeReportTests` recounts saved development metrics and reloads the trusted saved outcome bundle; it does not retrain the real forest or calculate training accuracy.

These checks do not retrieve live transcripts, run pretrained taggers, establish legal-label correctness or demonstrate forecasting. The original POS final test stays untouched. See [the process guide](../../docs/outcomes/process.md) and [published development report](https://huggingface.co/datasets/yuyanghu06/scotus-cleaned-opinions-153/blob/ruling-classifier/ruling-classifier/report.md).
