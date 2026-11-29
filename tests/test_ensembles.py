"""Independent combiner checks using synthetic examples and development data only."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scotus_pos.ensembles import (
    ENSEMBLE_COLUMNS,
    TAGGERS,
    EnsembleModel,
    cross_validate,
    fit_vote_weights,
    majority_vote,
    token_features,
    weighted_vote,
)
from scotus_pos.io import Sentence, read_columns
from scotus_pos.run_ensembles import load_wsj_vocabulary
from scotus_pos.tagset import normalize_tag


ROOT = Path(__file__).resolve().parents[1]


def sentence(group: str, number: int = 0, *, gold: str = "NN") -> Sentence:
    """Seven differing predictions with a known 4-to-3 majority."""
    tags = ["NN", "NN", "NN", "NN", "VB", "VB", "VB"]
    return Sentence(
        f"{group}-s{number:05d}",
        ["Court", "reasoning"],
        {"GOLD": [gold, gold], **{name: [tag, tag] for name, tag in zip(TAGGERS, tags)}},
    )


class VotingTests(unittest.TestCase):
    def test_majority_and_weighted_vote_can_disagree(self) -> None:
        tags = ["NN", "NN", "NN", "NN", "VB", "VB", "VB"]
        self.assertEqual(majority_vote(tags), "NN")
        self.assertEqual(weighted_vote(tags, [0.1] * 4 + [0.9] * 3), "VB")

    def test_ties_follow_first_tagger_supporting_a_tied_label(self) -> None:
        tags = ["VB", "NN", "NN", "VB", "JJ", "NN", "VB"]
        self.assertEqual(majority_vote(tags), "VB")
        self.assertEqual(weighted_vote(tags, [1.0] * 7), "VB")
        # Earliest prediction is not a tied winner and must not win.
        self.assertEqual(majority_vote(["JJ", "NN", "VB", "NN", "VB", "NN", "VB"]), "NN")

    def test_normalization_precedes_vote_counting(self) -> None:
        tags = ["(", "-LRB-", "[", "-LSB-", ")", "]", "-RRB-"]
        self.assertEqual(majority_vote(tags), "-LRB-")
        self.assertEqual(weighted_vote(tags, [1.0] * 7), "-LRB-")

    def test_weights_are_token_accuracies_on_supplied_training_rows(self) -> None:
        a = sentence("training", gold="NN")
        b = sentence("training", 1, gold="VB")
        b.tokens = ["Run"]
        b.columns = {key: value[:1] for key, value in b.columns.items()}
        # Two NN gold tokens plus one VB token: first four systems 2/3,
        # remaining systems 1/3. Counts are per token, not per sentence.
        weights = fit_vote_weights([a, b])
        for tagger in TAGGERS[:4]:
            self.assertAlmostEqual(weights[tagger], 2 / 3)
        for tagger in TAGGERS[4:]:
            self.assertAlmostEqual(weights[tagger], 1 / 3)

    def test_weight_accuracy_normalizes_gold_and_prediction(self) -> None:
        tags = ["-LRB-", "[", "-LSB-", "(", ")", "]", "-RRB-"]
        row = Sentence(
            "training-s00000", ["("],
            {"GOLD": ["("], **{name: [tag] for name, tag in zip(TAGGERS, tags)}},
        )
        weights = fit_vote_weights([row])
        self.assertEqual([weights[name] for name in TAGGERS], [1.0] * 4 + [0.0] * 3)

    def test_missing_training_gold_is_rejected(self) -> None:
        invalid = sentence("training", gold="_")
        with self.assertRaises(ValueError):
            EnsembleModel.fit([invalid], {"Court"}, n_estimators=5)

    def test_wsj_vocabulary_and_unknown_flag_preserve_token_case(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "training.pos"
            source.write_text("Court\tNNP\nreasoning\tNN\n\n", encoding="utf-8")
            vocabulary = load_wsj_vocabulary(source)
        self.assertEqual(vocabulary, {"Court", "reasoning"})
        guesses = ["NN"] * len(TAGGERS)
        self.assertFalse(token_features("Court", guesses, vocabulary)["unknown"])
        self.assertTrue(token_features("court", guesses, vocabulary)["unknown"])
        self.assertTrue(token_features("COURT", guesses, vocabulary)["unknown"])
        self.assertEqual(token_features("Court", guesses, vocabulary)["suffix_3"], "urt")


class TrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [
            sentence(f"opinion-{i}", j, gold="NN" if i % 3 else "VB")
            for i in range(10)
            for j in range(2)
        ]
        self.vocabulary = {"Court", "reasoning"}

    def test_grouped_validation_fits_only_training_opinions(self) -> None:
        before = copy.deepcopy(self.rows)
        original_fit = EnsembleModel.fit
        supplied_training_groups: list[set[str]] = []

        def record_fit(rows, vocabulary, **kwargs):
            supplied_training_groups.append({row.group for row in rows})
            return original_fit(rows, vocabulary, **kwargs)

        with patch.object(EnsembleModel, "fit", side_effect=record_fit):
            predictions, report = cross_validate(
                self.rows, self.vocabulary, n_splits=10, seed=18, n_estimators=5
            )

        self.assertEqual(self.rows, before, "Combining must preserve input sentences")
        self.assertEqual(report["evaluation"], "out_of_fold_development")
        self.assertEqual(len(report["folds"]), 10)
        seen = []
        for fold, passed_to_fit in zip(report["folds"], supplied_training_groups):
            train = set(fold["train_groups"])
            valid = set(fold["validation_groups"])
            self.assertFalse(train & valid)
            self.assertEqual(train, passed_to_fit)
            self.assertEqual(train | valid, {row.group for row in self.rows})
            seen.extend(valid)
            training = [row for row in self.rows if row.group in train]
            for tagger in TAGGERS:
                pairs = [
                    (guess, gold)
                    for row in training
                    for guess, gold in zip(row.columns[tagger], row.columns["GOLD"])
                ]
                expected = sum(normalize_tag(a) == normalize_tag(b) for a, b in pairs) / len(pairs)
                self.assertAlmostEqual(fold["weights"][tagger], expected)
        self.assertCountEqual(seen, [f"opinion-{i}" for i in range(10)])
        self.assertEqual(len(supplied_training_groups), 10)
        for column in ENSEMBLE_COLUMNS:
            self.assertEqual(len(predictions[column]), len(self.rows))
            self.assertEqual(sum(map(len, predictions[column])), 40)
            self.assertNotIn("_", [tag for row in predictions[column] for tag in row])

    def test_bundle_roundtrip_preserves_predictions_without_gold(self) -> None:
        model = EnsembleModel.fit(self.rows, self.vocabulary, seed=18, n_estimators=10)
        unknown = sentence("future-opinion")
        unknown.tokens = ["Novelzzz", "RUNNING"]
        unknown.columns.pop("GOLD")
        learned_features = dict(model.vectorizer.vocabulary_)
        self.assertNotIn("suffix_3=zzz", learned_features)
        expected = model.predict([unknown])
        self.assertEqual(model.vectorizer.vocabulary_, learned_features)
        self.assertEqual(model.vocabulary, self.vocabulary)
        with tempfile.TemporaryDirectory() as temp:
            bundle = Path(temp) / "ensemble.joblib"
            model.save(bundle)
            restored = EnsembleModel.load(bundle)
            self.assertEqual(restored.predict([unknown]), expected)


class DevelopmentCommandTests(unittest.TestCase):
    def test_actual_development_command_is_repeatable_and_never_opens_final_test(self) -> None:
        # Audit the Python open calls in the same process that executes the real
        # CLI. Rejecting an attempted test-file open fails before data is read.
        audit_script = r'''
import json
import os
from pathlib import Path
import runpy
import sys

output_dir, audit_file, repository = map(Path, sys.argv[1:])
opened = set()
def audit(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = os.path.abspath(os.fsdecode(args[0]))
    normalized = path.replace("\\", "/")
    if normalized.endswith("/data/gold/test.tsv") or normalized.endswith("/data/tagged/test.tsv"):
        raise AssertionError("Final test access prohibited: " + normalized)
    if str(repository) in path and "/.venv/" not in path:
        opened.add(path)
sys.addaudithook(audit)
sys.argv = ["scotus_pos.run_ensembles", "--output-dir", str(output_dir)]
runpy.run_module("scotus_pos.run_ensembles", run_name="__main__")
heavy = sorted(name for name in ("torch", "spacy", "flair", "stanza", "nltk") if name in sys.modules)
audit_file.write_text(json.dumps({"opened": sorted(opened), "heavy_modules": heavy}, indent=2))
'''
        development = ROOT / "data/tagged/dev.tsv"
        original = development.read_bytes()
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            runs = []
            for name in ("first", "second"):
                output, audit_file = base / name, base / f"{name}-audit.json"
                result = subprocess.run(
                    [sys.executable, "-c", audit_script, str(output), str(audit_file), str(ROOT)],
                    cwd=ROOT, capture_output=True, text=True, timeout=90,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                report = json.loads((output / "dev_metrics.json").read_text())
                audit = json.loads(audit_file.read_text())
                self.assertFalse(report["final_test_evaluated"])
                self.assertEqual(report["tokens"], 4427)
                self.assertEqual(report["sentences"], 150)
                self.assertEqual(report["opinion_groups"], 27)
                self.assertEqual(report["n_splits"], 10)
                self.assertEqual(audit["heavy_modules"], [])
                self.assertTrue(any(path.endswith("/data/tagged/dev.tsv") for path in audit["opened"]))
                self.assertTrue(any(path.endswith("/data/wsj/WSJ_02-21.pos") for path in audit["opened"]))
                self.assertFalse(any(path.endswith("/test.tsv") for path in audit["opened"]))
                columns, rows = read_columns(output / "dev_oof.tsv")
                self.assertEqual(len(rows), 150)
                self.assertEqual(sum(map(len, rows)), 4427)
                for column in ENSEMBLE_COLUMNS:
                    self.assertIn(column, columns)
                    self.assertFalse(any("_" in row.columns[column] for row in rows))
                    pairs = [(a, b) for row in rows for a, b in zip(row.columns[column], row.columns["GOLD"])]
                    accuracy = sum(normalize_tag(a) == normalize_tag(b) for a, b in pairs) / 4427
                    self.assertAlmostEqual(accuracy, report["accuracies"][column])
                validations = []
                for fold in report["folds"]:
                    self.assertFalse(set(fold["train_groups"]) & set(fold["validation_groups"]))
                    validations.extend(fold["validation_groups"])
                self.assertEqual(len(validations), 27)
                self.assertEqual(len(set(validations)), 27)
                self.assertEqual(sum(fold["validation_tokens"] for fold in report["folds"]), 4427)
                self.assertTrue((output / "ensemble.joblib").is_file())
                runs.append(((output / "dev_oof.tsv").read_bytes(), report))
            self.assertEqual(runs[0], runs[1], "Repeated runs must reproduce predictions and report")
        self.assertEqual(development.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
