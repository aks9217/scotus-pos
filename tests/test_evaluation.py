"""Independent saved-prediction evaluation checks; never fit or load a model."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from scotus_pos.evaluation import (
    BASELINE,
    BASE_TAGGERS,
    ENSEMBLES,
    classification_metrics,
    cluster_bootstrap,
    compare_predictions,
    heuristic_categories,
    oracle_metrics,
    validate_development,
)
from scotus_pos.evaluate_dev import case_group_audit
from scotus_pos.io import Sentence, read_columns
from scotus_pos.tagset import normalize_tag


ROOT = Path(__file__).resolve().parents[1]


class ClassificationMetricTests(unittest.TestCase):
    def test_hand_counted_scores_and_gold_row_confusion(self) -> None:
        gold = ["NN", "VB", "VB", "NN"]
        predicted = ["NN", "NN", "VB", "JJ"]
        result = classification_metrics(gold, predicted, [True, False, False, True])
        self.assertEqual(result["overall"], {"tokens": 4, "correct": 2, "accuracy": 0.5})
        self.assertEqual(result["known"], {"tokens": 2, "correct": 1, "accuracy": 0.5})
        self.assertEqual(result["unknown"], {"tokens": 2, "correct": 1, "accuracy": 0.5})
        per_tag = {row["tag"]: row for row in result["per_tag"]}
        for tag, support, count, precision, recall, f1 in [
            ("NN", 2, 2, 0.5, 0.5, 0.5),
            ("VB", 2, 1, 1.0, 0.5, 2 / 3),
            ("JJ", 0, 1, 0.0, 0.0, 0.0),
        ]:
            with self.subTest(tag=tag):
                row = per_tag[tag]
                self.assertEqual((row["support"], row["predicted"]), (support, count))
                self.assertAlmostEqual(row["precision"], precision)
                self.assertAlmostEqual(row["recall"], recall)
                self.assertAlmostEqual(row["f1"], f1)
        labels, matrix = result["confusion"]["labels"], result["confusion"]["matrix"]
        index = {tag: i for i, tag in enumerate(labels)}
        self.assertEqual(sum(map(sum, matrix)), 4)
        self.assertEqual(matrix[index["NN"]][index["JJ"]], 1)
        self.assertEqual(matrix[index["JJ"]][index["NN"]], 0)
        self.assertEqual(sum(matrix[index["NN"]]), 2)
        self.assertEqual(sum(matrix[index["VB"]]), 2)

    def test_normalization_precedes_scoring(self) -> None:
        result = classification_metrics(["(", "]", "HYPH"], ["-LRB-", "-RRB-", ":"], [True] * 3)
        self.assertEqual(result["overall"]["accuracy"], 1.0)
        rows = {row["tag"]: row for row in result["per_tag"]}
        self.assertEqual(rows["-LRB-"]["support"], 1)
        self.assertNotIn("(", result["confusion"]["labels"])


class PairedComparisonTests(unittest.TestCase):
    def test_three_change_types_have_explicit_denominators(self) -> None:
        gold = ["NN", "VB", "JJ", "NN", "VB", "NN"]
        baseline = ["NN", "NN", "NN", "VB", "VB", "VB"]
        candidate = ["VB", "VB", "VB", "JJ", "VB", "VB"]
        result = compare_predictions(gold, baseline, candidate)
        self.assertEqual(result["changed"], 4)
        self.assertEqual(result["corrections"], 1)
        self.assertEqual(result["new_errors"], 1)
        self.assertEqual(result["changed_errors"], 2)
        self.assertAlmostEqual(result["rates_all_tokens"]["changed"], 4 / 6)
        for name, count in [("corrections", 1), ("new_errors", 1), ("changed_errors", 2)]:
            self.assertAlmostEqual(result["rates_all_tokens"][name], count / 6)
            self.assertAlmostEqual(result["fractions_of_changes"][name], count / 4)

    def test_exact_mcnemar_matches_hand_calculated_binomial_probability(self) -> None:
        gold = ["NN"] * 10
        baseline = ["VB"] * 8 + ["NN"] * 2
        candidate = ["NN"] * 8 + ["VB"] * 2
        result = compare_predictions(gold, baseline, candidate)
        self.assertEqual(result["corrections"], 8)
        self.assertEqual(result["new_errors"], 2)
        # 2 * (C(10,0) + C(10,1) + C(10,2)) / 2**10.
        self.assertAlmostEqual(result["mcnemar"]["pvalue"], 0.109375)

    def test_unchanged_predictions_have_no_change_denominator(self) -> None:
        result = compare_predictions(["NN", "VB"], ["NN", "NN"], ["NN", "NN"])
        self.assertEqual(result["changed"], 0)
        self.assertEqual(result["mcnemar"]["pvalue"], 1.0)
        for name in ("corrections", "new_errors", "changed_errors"):
            self.assertIsNone(result["fractions_of_changes"][name])

    def test_selection_oracle_is_not_a_bound_on_forest_labels(self) -> None:
        gold = ["NN", "VB", "JJ", "NN"]
        baseline = ["NN", "NN", "NN", "VB"]
        bases = {name: list(baseline) for name in BASE_TAGGERS}
        bases[BASE_TAGGERS[0]] = ["NN", "VB", "NN", "VB"]
        result = oracle_metrics(gold, bases, baseline, {"RANDOM_FOREST": list(gold)})
        self.assertEqual(result["oracle_accuracy"], 0.5)
        self.assertEqual(result["baseline_accuracy"], 0.25)
        self.assertEqual(result["gap"], 0.25)
        self.assertEqual(result["recovered_gap"]["RANDOM_FOREST"], 3.0)

    def test_zero_oracle_gap_remains_undefined(self) -> None:
        gold, baseline = ["NN", "VB"], ["NN", "NN"]
        result = oracle_metrics(
            gold, {name: list(baseline) for name in BASE_TAGGERS}, baseline,
            {"RANDOM_FOREST": list(gold)},
        )
        self.assertEqual(result["gap"], 0.0)
        self.assertIsNone(result["recovered_gap"]["RANDOM_FOREST"])


class BootstrapTests(unittest.TestCase):
    def test_unequal_opinion_lengths_use_token_ratios_and_paired_draws(self) -> None:
        # Opinions have 1, 2 and 4 tokens. Equal weighting of opinion accuracy
        # would give different intervals from pooled correct-token ratios.
        gold = ["NN"] * 7
        baseline = ["NN", "VB", "VB", "NN", "VB", "VB", "VB"]
        candidate = ["NN", "NN", "VB", "NN", "NN", "NN", "VB"]
        groups = ["A", "B", "B", "C", "C", "C", "C"]
        result = cluster_bootstrap(
            gold, {BASELINE: baseline, "RANDOM_FOREST": candidate}, groups,
            n_resamples=3, seed=18,
        )
        # Seed18's first three whole-opinion samples are CBA, CCA, BAC.
        expected_baseline = [2 / 7, 3 / 9, 2 / 7]
        expected_candidate = [5 / 7, 7 / 9, 5 / 7]
        expected_delta = [b - a for a, b in zip(expected_baseline, expected_candidate)]
        for system, values in [(BASELINE, expected_baseline), ("RANDOM_FOREST", expected_candidate)]:
            np.testing.assert_allclose(result["accuracy_intervals"][system], np.percentile(values, [2.5, 97.5]))
        np.testing.assert_allclose(
            result["paired_delta_intervals"]["RANDOM_FOREST"],
            np.percentile(expected_delta, [2.5, 97.5]),
        )
        self.assertEqual(result["n_resamples"], 3)
        self.assertEqual(result["seed"], 18)
        self.assertEqual(result["opinion_groups"], 3)


class ProvenanceAndCategoryTests(unittest.TestCase):
    def test_heuristic_flags_overlap_without_claiming_semantic_certainty(self) -> None:
        self.assertEqual(
            set(heuristic_categories("certiorari", "NNP", "VB", "NN")),
            {"latin", "proper_noun", "noun_verb"},
        )
        self.assertIn("citation", heuristic_categories("28", "CD", "CD", "NN"))
        self.assertIn("archaic", heuristic_categories("hath", "VBZ", "NN", "VBZ"))

    def test_case_mapping_uses_only_development_manifest_entries(self) -> None:
        dev = [Sentence("opinion-A-s00000", ["Court"])]
        entries = [
            {"split": "dev", "sentence_id": "opinion-A-s00000", "record_id": "opinion-A", "case_group_id": "case-1"},
            # This intentionally inconsistent non-dev record must not affect the
            # development-only case audit. It contains no real test data.
            {"split": "test", "sentence_id": "opinion-A-s00000", "record_id": "WRONG", "case_group_id": "different"},
        ]
        with tempfile.TemporaryDirectory() as temp:
            manifest = Path(temp) / "synthetic-manifest.jsonl"
            manifest.write_text("\n".join(json.dumps(row) for row in entries) + "\n")
            report = case_group_audit(manifest, dev)
        self.assertEqual(report["mapping"], {"opinion-A": "case-1"})
        self.assertEqual(report["development_opinions"], 1)

    def test_provenance_rejects_misaligned_columns_and_stale_hashes(self) -> None:
        _, original = read_columns(ROOT / "data/tagged/dev.tsv")
        _, saved = read_columns(ROOT / "results/ensembles/dev_oof.tsv")
        metadata = json.loads((ROOT / "results/ensembles/dev_metrics.json").read_text())
        hashes = {
            "development": hashlib.sha256((ROOT / "data/tagged/dev.tsv").read_bytes()).hexdigest(),
            "wsj_training": hashlib.sha256((ROOT / "data/wsj/WSJ_02-21.pos").read_bytes()).hexdigest(),
        }
        self.assertEqual(validate_development(original, saved, metadata, hashes)["status"], "passed")
        for change in ("token", "gold", "baseline", "hash"):
            with self.subTest(change=change):
                modified, changed_metadata = copy.deepcopy(saved), copy.deepcopy(metadata)
                if change == "token":
                    modified[0].tokens[0] = "synthetic-misalignment"
                elif change in ("gold", "baseline"):
                    column = "GOLD" if change == "gold" else BASELINE
                    tag = modified[0].columns[column][0]
                    modified[0].columns[column][0] = "NN" if tag != "NN" else "VB"
                else:
                    changed_metadata["inputs"]["development"]["sha256"] = "0" * 64
                with self.assertRaises(ValueError):
                    validate_development(original, modified, changed_metadata, hashes)


class SavedDevelopmentCommandTests(unittest.TestCase):
    def test_real_saved_prediction_reports_are_consistent_repeatable_and_model_free(self) -> None:
        guard = r'''
import json
import os
from pathlib import Path
import runpy
import sys
output_dir, audit_file, root = map(Path, sys.argv[1:])
opened, imported = set(), set()
forbidden_modules = ("scotus_pos.ensembles", "scotus_pos.run_ensembles", "sklearn.ensemble", "joblib")
def audit(event, args):
    if event == "import":
        name = args[0]
        imported.add(name)
        if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden_modules):
            raise AssertionError("Evaluation must not import training/model-loading code: " + name)
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.path.abspath(os.fsdecode(args[0]))
        normalized = path.replace("\\", "/")
        if normalized.endswith("/data/gold/test.tsv") or normalized.endswith("/data/tagged/test.tsv"):
            raise AssertionError("Final legal test access prohibited: " + normalized)
        if str(root) in path and "/.venv/" not in path:
            opened.add(path)
sys.addaudithook(audit)
sys.argv = ["scotus_pos.evaluate_dev", "--output-dir", str(output_dir)]
runpy.run_module("scotus_pos.evaluate_dev", run_name="__main__")
assert not any(name in sys.modules for name in forbidden_modules)
heavy = sorted(name for name in ("torch", "spacy", "flair", "stanza", "nltk") if name in sys.modules)
audit_file.write_text(json.dumps({"opened": sorted(opened), "heavy_modules": heavy}, indent=2))
'''
        source_paths = [
            ROOT / "data/tagged/dev.tsv", ROOT / "data/wsj/WSJ_02-21.pos", ROOT / "data/tagged/wsj24.tsv",
            ROOT / "results/ensembles/dev_oof.tsv", ROOT / "results/ensembles/dev_metrics.json",
            ROOT / "results/ensembles/ensemble.joblib", ROOT / "scotus_pos/ensembles.py",
            ROOT / "scotus_pos/run_ensembles.py",
        ]
        before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
        with tempfile.TemporaryDirectory() as temp:
            output_sets = []
            for name in ("first", "second"):
                directory, audit_file = Path(temp) / name, Path(temp) / f"{name}-audit.json"
                command = subprocess.run(
                    [sys.executable, "-c", guard, str(directory), str(audit_file), str(ROOT)],
                    cwd=ROOT, capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(command.returncode, 0, command.stdout + command.stderr)
                audit = json.loads(audit_file.read_text())
                self.assertEqual(audit["heavy_modules"], [])
                self.assertTrue(any(path.endswith("/results/ensembles/dev_oof.tsv") for path in audit["opened"]))
                self.assertFalse(any(path.endswith("/ensemble.joblib") or path.endswith("/test.tsv") for path in audit["opened"]))
                output_sets.append({filename: (directory / filename).read_bytes() for filename in (
                    "evaluation.json", "report.md", "per_tag.csv", "confusion.csv", "errors.csv",
                )})
                result = json.loads(output_sets[-1]["evaluation.json"])
                self.assertEqual((result["tokens"], result["sentences"], result["opinion_groups"]), (4427, 150, 27))
                self.assertFalse(result["final_test_evaluated"])
                self.assertFalse(result["models_loaded_or_fitted"])
                self.assertEqual(result["baseline"], BASELINE)
                self.assertEqual(set(result["systems"]), set(BASE_TAGGERS) | set(ENSEMBLES))
                self.assertEqual(result["bootstrap"]["n_resamples"], 10000)
                self.assertEqual(result["bootstrap"]["seed"], 18)
                self.assertEqual(set(result["wsj24"]["systems"]), set(BASE_TAGGERS))
                self.assertTrue(all(row["tokens"] == 32853 for row in result["wsj24"]["systems"].values()))
                self.assertEqual(result["annotation_agreement"]["status"], "not_computable")
                self.assertIn("heuristic", result["categories"]["interpretation"])
                self._check_exported_counts(directory, result)
                self._check_known_counts(result)
                report = output_sets[-1]["report.md"].decode()
                for system, scores in result["systems"].items():
                    self.assertIn(f"| {system} | {scores['overall']['accuracy'] * 100:.2f}% |", report)
                self.assertIn("10,000 shared whole-opinion draws", report)
            self.assertEqual(output_sets[0], output_sets[1])
        after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
        self.assertEqual(after, before)

    def _check_known_counts(self, result) -> None:
        with (ROOT / "data/wsj/WSJ_02-21.pos").open() as source:
            vocabulary = {line.split("\t", 1)[0] for line in source if line.strip()}
        _, sentences = read_columns(ROOT / "results/ensembles/dev_oof.tsv")
        known = sum(token in vocabulary for sent in sentences for token in sent.tokens)
        for system, metrics in result["systems"].items():
            self.assertEqual(metrics["known"]["tokens"], known)
            self.assertEqual(metrics["unknown"]["tokens"], 4427 - known)
            count = sum(normalize_tag(tag) == normalize_tag(gold) for sent in sentences
                        for tag, gold in zip(sent.columns[system], sent.columns["GOLD"]))
            self.assertEqual(metrics["overall"]["correct"], count)

    def _check_exported_counts(self, directory, result) -> None:
        with (directory / "per_tag.csv").open(newline="") as source:
            per_tag_rows = list(csv.DictReader(source))
        with (directory / "confusion.csv").open(newline="") as source:
            confusion_rows = list(csv.DictReader(source))
        with (directory / "errors.csv").open(newline="") as source:
            errors = list(csv.DictReader(source))
        for system, metrics in result["systems"].items():
            exported = {row["tag"]: row for row in per_tag_rows if row["system"] == system}
            self.assertEqual(sum(int(row["support"]) for row in exported.values()), 4427)
            for row in metrics["per_tag"]:
                record = exported[row["tag"]]
                for key in ("support", "predicted"):
                    self.assertEqual(int(record[key]), row[key])
                for key in ("precision", "recall", "f1"):
                    self.assertEqual(float(record[key]), row[key])
            confusion = [row for row in confusion_rows if row["system"] == system]
            self.assertEqual(sum(int(row["count"]) for row in confusion), 4427)
            self.assertEqual(sum(int(row["count"]) for row in confusion if row["gold"] == row["predicted"]), metrics["overall"]["correct"])
            for tag, record in exported.items():
                self.assertEqual(sum(int(row["count"]) for row in confusion if row["gold"] == tag), int(record["support"]))
                self.assertEqual(sum(int(row["count"]) for row in confusion if row["predicted"] == tag), int(record["predicted"]))
        for system in ENSEMBLES:
            rows = [row for row in errors if row["system"] == system]
            comparison = result["comparisons"][system]
            for event, metric in (("correction", "corrections"), ("new_error", "new_errors"), ("changed_error", "changed_errors")):
                self.assertEqual(sum(row["event"] == event for row in rows), comparison[metric])
            wrong = sum(row["candidate"] != row["gold"] for row in rows)
            self.assertEqual(wrong, 4427 - result["systems"][system]["overall"]["correct"])
            self.assertTrue(all(row["context"] and row["sentence_id"] and row["opinion_id"] for row in rows))


if __name__ == "__main__":
    unittest.main()
