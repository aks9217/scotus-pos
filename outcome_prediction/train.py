"""Development-only mixed-text outcome classification; never future forecasting."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from .features import FEATURE_NAMES, TAGGERS, feature_schema
from .runtime import ROOT
from .tag_cases import content_hash, read_jsonl, write_jsonl

FOREST_SETTINGS = {"n_estimators": 200, "min_samples_leaf": 2,
                   "max_features": "sqrt", "n_jobs": 1}
WARNING = ("Small-sample development classification of mixed text timing. Written rulings are post-decision "
           "and may reveal outcomes. This is not pre-decision forecasting, and no held-out final test is created or scored.")


def validate_schema(schema: dict) -> None:
    expected = feature_schema()
    if schema != expected:
        raise ValueError("The exact ordered 315-feature schema is required")


def _matrix(rows: list[dict], schema: dict) -> np.ndarray:
    validate_schema(schema)
    if not rows or any(row.get("feature_schema_sha256") != schema["schema_sha256"] for row in rows):
        raise ValueError("Nonempty feature rows with matching schema hashes required")
    x = np.asarray([row["X"] for row in rows], dtype=float)
    if x.shape != (len(rows), len(FEATURE_NAMES)) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Each X must contain exactly 315 finite nonnegative POS proportions")
    if not np.allclose(x.reshape(len(rows), len(TAGGERS), -1).sum(axis=2), 1.0, atol=1e-12, rtol=0):
        raise ValueError("Each 45-tag feature block must sum to one")
    return x


@dataclass
class OutcomeModel:
    schema: dict
    forest: RandomForestClassifier

    def predict(self, rows: list[dict], schema: dict) -> list[dict]:
        if schema != self.schema:
            raise ValueError("Inference schema differs from the fitted feature order")
        x = _matrix(rows, schema)
        predictions = self.forest.predict(x)
        probabilities = self.forest.predict_proba(x)[:, list(self.forest.classes_).index(1)]
        return [{"prediction": int(pred), "probability_1": float(prob)}
                for pred, prob in zip(predictions, probabilities)]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # A plain payload remains reloadable when the CLI runs this module as __main__.
        joblib.dump({"schema": self.schema, "forest": self.forest}, path)

    @classmethod
    def load(cls, path: str | Path) -> OutcomeModel:
        """Load only this project's trusted local model artifacts."""
        payload = joblib.load(path)
        return cls(payload["schema"], payload["forest"])


def _scores(y, predicted) -> dict:
    return {"accuracy": float(accuracy_score(y, predicted)),
            "macro_f1": float(f1_score(y, predicted, labels=[0, 1], average="macro", zero_division=0)),
            "confusion": {"labels": [0, 1], "rows": "gold", "columns": "predicted",
                          "matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist()}}


def train_outcome_model(rows: list[dict], schema: dict, *, n_splits: int = 5, seed: int = 18):
    x = _matrix(rows, schema)
    if any(row.get("label_status") != "usable" or row.get("target_value") not in (0, 1)
           or row.get("target_name") != "petitioner_favorable" for row in rows):
        raise ValueError("Only usable binary petitioner_favorable labels can train this model")
    case_ids = [row.get("scdb_case_id") for row in rows]
    record_ids = [row["record_id"] for row in rows]
    if not all(case_ids) or len(set(case_ids)) != len(rows) or len(set(record_ids)) != len(rows):
        raise ValueError("Each development row must have a unique nonempty SCDB case ID and record ID")
    y = np.asarray([row["target_value"] for row in rows], dtype=int)
    balance = Counter(map(int, y))
    if set(balance) != {0, 1} or min(balance.values()) < n_splits:
        raise ValueError("Both classes need at least one case in each stratified development fold")
    split = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = [None] * len(rows)
    folds = []
    for fold, (training, validation) in enumerate(split.split(x, y), start=1):
        model = RandomForestClassifier(random_state=seed, **FOREST_SETTINGS)
        model.fit(x[training], y[training])
        prediction = model.predict(x[validation])
        probability = model.predict_proba(x[validation])[:, list(model.classes_).index(1)]
        majority = int(np.argmax(np.bincount(y[training], minlength=2)))
        folds.append({"fold": fold,
                      "training_case_ids": [case_ids[i] for i in training],
                      "validation_case_ids": [case_ids[i] for i in validation],
                      "training_class_counts": {str(k): int((y[training] == k).sum()) for k in (0, 1)},
                      "validation_class_counts": {str(k): int((y[validation] == k).sum()) for k in (0, 1)},
                      "training_majority_label": majority})
        for i, pred, prob in zip(validation, prediction, probability):
            row = rows[int(i)]
            oof[int(i)] = {"record_id": row["record_id"], "scdb_case_id": row["scdb_case_id"],
                           "case_group_id": row["case_group_id"], "text_source": row["text_source"],
                           "text_time": row["text_time"], "target_value": int(y[i]), "fold": fold,
                           "prediction": int(pred), "probability_1": float(prob),
                           "training_majority_prediction": majority}
    sources = {}
    for source in sorted({row["text_source"] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row["text_source"] == source]
        selected = [rows[i] for i in indices]
        sources[source] = {"cases": len(selected),
                           "class_counts": {str(k): sum(row["target_value"] == k for row in selected) for k in (0, 1)},
                           "text_times": dict(sorted(Counter(row["text_time"] for row in selected).items())),
                           "random_forest": _scores(y[indices], [oof[i]["prediction"] for i in indices]),
                           "training_majority_baseline": _scores(y[indices], [oof[i]["training_majority_prediction"] for i in indices])}
    report = {"task": "mixed_text_petitioner_outcome_classification", "evaluation": "all_cases_development_cross_validation",
              "warning": WARNING, "cases": len(rows), "features": len(FEATURE_NAMES),
              "target_name": "petitioner_favorable", "class_counts": {str(k): balance[k] for k in (0, 1)},
              "n_splits": n_splits, "seed": seed, "forest": {**FOREST_SETTINGS, "random_state": seed},
              "random_forest": _scores(y, [row["prediction"] for row in oof]),
              "training_majority_baseline": _scores(y, [row["training_majority_prediction"] for row in oof]),
              "baseline_tie_rule": "choose 0 when training class counts tie", "folds": folds,
              "source_breakdowns": sources, "feature_schema_sha256": schema["schema_sha256"],
              "feature_content_sha256": content_hash(rows), "oof_content_sha256": content_hash(oof),
              "sklearn_version": sklearn.__version__, "numpy_version": np.__version__,
              "held_out_final_test_created": False, "final_test_evaluated": False,
              "all_data_fit": "final forest fitted on all development rows; no training-set score reported"}
    final = RandomForestClassifier(random_state=seed, **FOREST_SETTINGS)
    final.fit(x, y)
    return OutcomeModel(schema, final), report, oof


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "data/outcomes/features.jsonl")
    parser.add_argument("--schema", type=Path, default=ROOT / "data/outcomes/feature_schema.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/outcomes")
    args = parser.parse_args(argv)
    rows = read_jsonl(args.features)
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    model, report, oof = train_outcome_model(rows, schema)
    report["input_files"] = {"features_sha256": hashlib.sha256(args.features.read_bytes()).hexdigest(),
                             "schema_sha256": hashlib.sha256(args.schema.read_bytes()).hexdigest()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "development_oof.jsonl", oof)
    model.save(args.output_dir / "outcome_forest.joblib")
    (args.output_dir / "feature_schema.json").write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "development_metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    text = ("# Mixed-text outcome development classification\n\n" + WARNING + "\n\n"
            f"Cases: {len(rows)}; ordered POS features: {len(FEATURE_NAMES)}; stratified development folds: 5, seed 18.\n\n"
            "| System | Development accuracy | Macro F1 |\n| --- | ---: | ---: |\n"
            f"| Random Forest | {100 * report['random_forest']['accuracy']:.2f}% | {report['random_forest']['macro_f1']:.4f} |\n"
            f"| Most common training outcome | {100 * report['training_majority_baseline']['accuracy']:.2f}% | {report['training_majority_baseline']['macro_f1']:.4f} |\n\n"
            "The following source groups reuse those same held-out development predictions; no source-specific model is fitted.\n\n"
            "| Text source | Cases | Class 0 / 1 | Forest accuracy | Forest macro F1 | Most common training outcome accuracy | Baseline macro F1 |\n"
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n" +
            "".join(f"| {source.replace('_', ' ')} | {scores['cases']} | {scores['class_counts']['0']} / {scores['class_counts']['1']} | "
                    f"{100 * scores['random_forest']['accuracy']:.2f}% | {scores['random_forest']['macro_f1']:.4f} | "
                    f"{100 * scores['training_majority_baseline']['accuracy']:.2f}% | {scores['training_majority_baseline']['macro_f1']:.4f} |\n"
                    for source, scores in report["source_breakdowns"].items()) + "\n"
            "Confusions, class balance, text-source counts, fold case membership and hashes are in `development_metrics.json`. "
            "Every development prediction/probability is in `development_oof.jsonl`. "
            "The final local inference bundle was fitted on all development rows; its training accuracy was not evaluated.\n")
    (args.output_dir / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
