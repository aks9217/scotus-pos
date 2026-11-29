# POS ensemble and evaluation tests

`test_ensembles.py` covers voting rules, training-only weights/features, grouped validation and model serialization. Its DevelopmentCommandTests class runs real development retraining; do not invoke that class during a publication-only check. `test_evaluation.py` checks scores, comparisons, opinion resampling and saved-report consistency. Its actual-artifact checks require ignored results/ensembles outputs from a prior run.

For fixture-only publication checks (no real corpus training), add tests/ to PYTHONPATH and run VotingTests, TrainingTests, ClassificationMetricTests, PairedComparisonTests and BootstrapTests explicitly. The separate outcome fixtures are under outcome_prediction/tests/. No final-test access is required.
