# Tagging and combination code

Existing modules prepare labeled sentences, run the seven base taggers, normalize tags, and read/write token tables. `ensembles.py` implements majority vote, accuracy-weighted vote, a Random Forest, saved-model prediction, and opinion-grouped development validation. `run_ensembles.py` reads only saved development predictions and WSJ training vocabulary, and writes separate predictions, a report and a fitted model under `results/ensembles/`. Original inputs are preserved; the command has no final-test mode.

`evaluation.py` calculates scores, differences, opinion-level intervals and errors from saved development predictions. `evaluate_dev.py` checks input consistency and writes reproducible reports/tables under `results/evaluation/`, with no model loading, training or final-test mode. Human interpretation is in [docs/evaluation](../docs/evaluation/development-error-analysis.md).

The separate outcome_prediction package reuses these seven taggers without changing their implementations. See the root README and outcome guide for commands and results.
