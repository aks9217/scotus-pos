"""Validate and fit combiners on development data; never open the legal test.

    python -m scotus_pos.run_ensembles

Reads only saved development predictions and the WSJ 02-21 training vocabulary.
Writes separate out-of-fold predictions, a JSON report, and an all-dev model.
There is deliberately no final-test command in this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .ensembles import ENSEMBLE_COLUMNS, EnsembleModel, cross_validate
from .io import Sentence, read_columns, write_columns
from .paths import ROOT, TAGGED_DIR, WSJ_DIR


def load_wsj_vocabulary(path: str | Path) -> set[str]:
    """Read case-sensitive source tokens from the WSJ training column file."""
    with Path(path).open(encoding="utf-8") as fh:
        return {line.rstrip("\n").split("\t", 1)[0] for line in fh if line.strip()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results" / "ensembles")
    ap.add_argument("--folds", type=int, default=10, help="opinion-grouped development folds (default: 10)")
    ap.add_argument("--seed", type=int, default=18, help="fixed Random Forest seed (default: 18)")
    args = ap.parse_args(argv)

    input_path = TAGGED_DIR / "dev.tsv"
    vocabulary_path = WSJ_DIR / "WSJ_02-21.pos"
    columns, sentences = read_columns(input_path)
    vocabulary = load_wsj_vocabulary(vocabulary_path)
    predictions, report = cross_validate(sentences, vocabulary, n_splits=args.folds, seed=args.seed)
    # Fit the bundle for later prediction, but do not evaluate its training predictions.
    model = EnsembleModel.fit(sentences, vocabulary, seed=args.seed)
    report["inputs"] = {
        "development": {"path": "data/tagged/dev.tsv",
                        "sha256": hashlib.sha256(input_path.read_bytes()).hexdigest()},
        "wsj_training": {"path": "data/wsj/WSJ_02-21.pos",
                         "sha256": hashlib.sha256(vocabulary_path.read_bytes()).hexdigest()},
    }
    report["all_dev_weights"] = model.weights
    report["vocabulary_size"] = len(vocabulary)
    report["final_test_evaluated"] = False
    report["model_fit"] = "all development data; no training accuracy reported"
    output_sentences = []
    for i, sent in enumerate(sentences):
        cols = {name: list(values) for name, values in sent.columns.items()}
        cols.update({name: predictions[name][i] for name in ENSEMBLE_COLUMNS})
        output_sentences.append(Sentence(sent.sent_id, list(sent.tokens), cols, dict(sent.meta)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_columns(args.output_dir / "dev_oof.tsv", output_sentences,
                  [*columns, *ENSEMBLE_COLUMNS], meta_keys=("text", "record_id"))
    model.save(args.output_dir / "ensemble.joblib")
    (args.output_dir / "dev_metrics.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Opinion-grouped {args.folds}-fold development validation ({report['tokens']:,} tokens)")
    print("| System | Development accuracy |")
    print("| --- | ---: |")
    for name, accuracy in report["accuracies"].items():
        print(f"| {name} | {accuracy:.4f} |")
    print(f"\nSaved predictions, report, and all-dev model to {args.output_dir}")
    print("Final legal test was not opened or scored.")


if __name__ == "__main__":
    main()
