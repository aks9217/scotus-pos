"""Random Forest meta-classifier over the seven taggers.

    python -m scotus_pos.meta_classifier     # run after python -m scotus_pos.ensemble

Each token is one example. The target is the normalized GOLD tag; GOLD is
never a feature. Features (all computed from the token and the seven
normalized predictions only):

  tag_NLTK ... tag_HMM   the seven predicted tags                  (categorical)
  suf1, suf2, suf3       last 1, 2, 3 characters, lowercased        (categorical)
  init_upper             first character is uppercase               (0/1)
  all_upper              has a letter and every letter is uppercase (0/1)
  has_digit              contains a digit                           (0/1)
  sent_initial           token is the first in its sentence         (0/1)
  unknown                token not in the WSJ 02-21 vocabulary,
                         exact case-sensitive match                 (0/1)

Categorical features are one-hot encoded with handle_unknown="ignore", so a
tag or suffix never seen in training simply has no active column. Encoder
and forest are fitted inside each training fold only (one sklearn Pipeline).

Configuration (declared before the first run; not tuned on these folds):
  RandomForestClassifier(n_estimators=300, max_features="sqrt",
                         random_state=18, n_jobs=-1), other settings default.

Uses the same grouped folds as the voting ensembles (results/fold_assignments.csv).
Unlike the votes, the forest can output a tag none of the seven taggers
proposed; such outputs are counted and reported, because the oracle bound
only applies to systems that choose among the seven predictions.

Outputs (in results/):
  dev_predictions.tsv           adds a RANDOM_FOREST column (out-of-fold)
  meta_classifier.joblib        final Pipeline fitted on all of legal dev
  meta_classifier_config.json   configuration, features, per-fold accuracy
"""

from __future__ import annotations

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .ensemble import RESULTS_DIR, TAGGER_COLUMNS, TokenTable, accuracy, load_table, token_folds
from .folds import N_FOLDS, sentence_folds
from .io import read_columns, write_columns
from .paths import TAGGED_DIR, WSJ_DIR
from .validate import load_manifest

RANDOM_STATE = 18
RF_PARAMS = {"n_estimators": 300, "max_features": "sqrt", "random_state": RANDOM_STATE, "n_jobs": -1}
TAG_FEATURES = [f"tag_{t}" for t in TAGGER_COLUMNS]
SUFFIX_FEATURES = ["suf1", "suf2", "suf3"]
CATEGORICAL = TAG_FEATURES + SUFFIX_FEATURES
BINARY = ["init_upper", "all_upper", "has_digit", "sent_initial", "unknown"]
WSJ_TRAIN = WSJ_DIR / "WSJ_02-21.pos"


@lru_cache(maxsize=None)
def wsj_vocabulary(path: Path = WSJ_TRAIN) -> frozenset[str]:
    """Case-sensitive set of word forms in the WSJ training file (first column)."""
    vocab = set()
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.strip():
                vocab.add(line.split("\t", 1)[0])
    return frozenset(vocab)


def token_features(token: str, preds: dict[str, str], sent_initial: bool, vocab: frozenset[str]) -> dict:
    low = token.lower()
    letters = [c for c in token if c.isalpha()]
    feats = {f"tag_{t}": preds[t] for t in TAGGER_COLUMNS}
    feats.update({
        "suf1": low[-1:], "suf2": low[-2:], "suf3": low[-3:],
        "init_upper": int(token[:1].isupper()),
        "all_upper": int(bool(letters) and all(c.isupper() for c in letters)),
        "has_digit": int(any(c.isdigit() for c in token)),
        "sent_initial": int(sent_initial),
        "unknown": int(token not in vocab),
    })
    return feats


def build_features(table: TokenTable, vocab: frozenset[str] | None = None) -> pd.DataFrame:
    vocab = wsj_vocabulary() if vocab is None else vocab
    rows = []
    prev = None
    for tok, preds, si in zip(table.tokens, table.preds, table.sent_index):
        rows.append(token_features(tok, preds, si != prev, vocab))
        prev = si
    return pd.DataFrame(rows, columns=CATEGORICAL + BINARY)


def make_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("bin", "passthrough", BINARY),
    ])
    return Pipeline([("features", pre), ("forest", RandomForestClassifier(**RF_PARAMS))])


def cross_validate(X: pd.DataFrame, y: list[str], fold_of_token: list[int], n_folds: int = N_FOLDS):
    n = len(y)
    oof: list[str | None] = [None] * n
    per_fold = []
    for k in range(n_folds):
        train = [i for i in range(n) if fold_of_token[i] != k]
        held = [i for i in range(n) if fold_of_token[i] == k]
        model = make_pipeline().fit(X.iloc[train], [y[i] for i in train])
        for i, p in zip(held, model.predict(X.iloc[held])):
            if oof[i] is not None:
                raise AssertionError(f"token {i} predicted twice")
            oof[i] = p
        per_fold.append({"fold": k, "n_train": len(train), "n_held_out": len(held),
                         "accuracy": accuracy([oof[i] for i in held], [y[i] for i in held])})
    if any(p is None for p in oof):
        raise AssertionError("some tokens received no out-of-fold prediction")
    return oof, per_fold


def _saved_folds(path: Path) -> dict[str, int]:
    with path.open(newline="", encoding="utf-8") as fh:
        return {r["sentence_id"]: int(r["fold"]) for r in csv.DictReader(fh)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()
    out: Path = args.out
    pred_path = out / "dev_predictions.tsv"
    if not pred_path.exists():
        raise SystemExit("run python -m scotus_pos.ensemble first (it writes the folds and vote predictions)")

    table = load_table(TAGGED_DIR / "dev.tsv")
    fold_of_sent = sentence_folds(table.sentences, load_manifest())
    saved = _saved_folds(out / "fold_assignments.csv")
    if [saved[s.sent_id] for s in table.sentences] != fold_of_sent:
        raise SystemExit("fold_assignments.csv differs from the current fold rule; rerun scotus_pos.ensemble")
    fold_of_token = token_folds(table, fold_of_sent)

    X = build_features(table)
    y = table.gold
    oof, per_fold = cross_validate(X, y, fold_of_token)

    final = make_pipeline().fit(X, y)
    joblib.dump(final, out / "meta_classifier.joblib", compress=3)

    columns, sents = read_columns(pred_path)
    pos = 0
    for s in sents:
        s.columns["RANDOM_FOREST"] = oof[pos:pos + len(s)]
        pos += len(s)
    cols = [c for c in columns if c != "RANDOM_FOREST"] + ["RANDOM_FOREST"]
    write_columns(pred_path, sents, cols)

    outside = sum(p not in set(pr.values()) for p, pr in zip(oof, table.preds))
    outside_right = sum(p not in set(pr.values()) and p == g for p, pr, g in zip(oof, table.preds, y))
    acc = accuracy(oof, y)
    n_unknown = int(X["unknown"].sum())
    (out / "meta_classifier_config.json").write_text(json.dumps({
        "model": "sklearn Pipeline(OneHotEncoder(handle_unknown='ignore') + RandomForestClassifier)",
        "random_forest_params": RF_PARAMS,
        "categorical_features": CATEGORICAL, "binary_features": BINARY,
        "feature_notes": {
            "suffixes": "last 1-3 characters of the lowercased token",
            "unknown": "token not in data/wsj/WSJ_02-21.pos word forms, exact case-sensitive match",
            "sent_initial": "first token of its sentence",
        },
        "target": "normalize_tag(GOLD)",
        "tuning": "none; configuration fixed before the first run",
        "folds": "results/fold_assignments.csv (same as voting ensembles)",
        "oof_accuracy": acc, "per_fold": per_fold,
        "oof_tags_outside_seven_predictions": outside,
        "oof_tags_outside_seven_predictions_correct": outside_right,
        "dev_unknown_tokens": n_unknown,
        "load": "joblib.load('results/meta_classifier.joblib').predict(build_features(table))",
    }, indent=2) + "\n")

    print(f"Random Forest out-of-fold dev accuracy: {acc:.4f} ({sum(p == g for p, g in zip(oof, y))}"
          f"/{len(y)})")
    print("Per-fold: " + ", ".join(f"{f['accuracy']:.3f}" for f in per_fold))
    print(f"Predictions outside the seven taggers' tags: {outside} ({outside_right} of them correct)")
    print(f"Dev tokens unknown to WSJ 02-21: {n_unknown:,} ({n_unknown / len(y):.1%})")
    print(f"Wrote {pred_path.name}, meta_classifier.joblib, meta_classifier_config.json to {out}")


if __name__ == "__main__":
    main()
