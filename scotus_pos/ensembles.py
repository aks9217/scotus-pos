"""Combine saved POS predictions; fit and validate on development opinions only."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from pathlib import Path
from typing import Sequence

import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import GroupKFold

from .io import Sentence
from .tagset import PTB_TAGS, normalize_tag

TAGGERS = ("NLTK", "STANFORD", "SPACY_SM", "SPACY_TRF", "FLAIR", "STANZA", "HMM")
ENSEMBLE_COLUMNS = ("MAJORITY", "WEIGHTED", "RANDOM_FOREST")
FEATURE_DEFINITION = {
    "tags": "one categorical feature per normalized tagger prediction",
    "suffixes": "lowercase final 1, 2, and 3 characters of the source token",
    "capitalization": "isupper, istitle, and initial character is uppercase",
    "unknown": "source token absent, case-sensitively, from WSJ 02-21 vocabulary",
}
FOREST_SETTINGS = {"min_samples_leaf": 2, "max_features": "sqrt", "n_jobs": 1}


def weighted_vote(tags: Sequence[str], weights: Sequence[float]) -> str:
    """Sum weights by normalized tag; ties use the first proposing tagger.

    Callers supply tags and weights in TAGGERS order. The tie order is fixed,
    never learned from the held-out labels.
    """
    if not tags or len(tags) != len(weights):
        raise ValueError("Voting requires equal, nonempty tag and weight sequences")
    normalized = [normalize_tag(t) for t in tags]
    totals = {tag: fsum(w for t, w in zip(normalized, weights) if t == tag)
              for tag in normalized}
    return max(normalized, key=totals.__getitem__)


def majority_vote(tags: Sequence[str]) -> str:
    """One vote per tagger, using the same fixed tie rule as weighted_vote."""
    return weighted_vote(tags, [1.0] * len(tags))


def _validate(sentences: Sequence[Sentence], *, require_gold: bool) -> None:
    if not sentences or not any(len(s) for s in sentences):
        raise ValueError("At least one nonempty sentence is required")
    required = (*TAGGERS, "GOLD") if require_gold else TAGGERS
    for sent in sentences:
        for col in required:
            values = sent.columns.get(col)
            if values is None or len(values) != len(sent):
                raise ValueError(f"{sent.sent_id}: missing or misaligned {col} column")
            for value in values:
                if normalize_tag(value) not in PTB_TAGS:
                    raise ValueError(f"{sent.sent_id}: invalid or missing {col} tag {value!r}")


def fit_vote_weights(sentences: Sequence[Sentence]) -> dict[str, float]:
    """Each tagger's token accuracy on the supplied training sentences only."""
    _validate(sentences, require_gold=True)
    total = sum(map(len, sentences))
    return {
        col: sum(normalize_tag(pred) == normalize_tag(gold)
                 for s in sentences for pred, gold in zip(s.columns[col], s.columns["GOLD"])) / total
        for col in TAGGERS
    }


def token_features(token: str, predictions: Sequence[str], vocabulary: set[str]) -> dict:
    """Features contain no gold labels, source IDs, or whole-token identity."""
    features = {f"tag_{col}": normalize_tag(tag) for col, tag in zip(TAGGERS, predictions)}
    features.update({f"suffix_{n}": token.lower()[-n:] for n in (1, 2, 3)})
    features.update(is_upper=token.isupper(), is_title=token.istitle(),
                    initial_upper=token[:1].isupper(), unknown=token not in vocabulary)
    return features


def _features(sentences: Sequence[Sentence], vocabulary: set[str]) -> list[dict]:
    return [token_features(token, [s.columns[col][i] for col in TAGGERS], vocabulary)
            for s in sentences for i, token in enumerate(s.tokens)]


def _gold(sentences: Sequence[Sentence]) -> list[str]:
    return [normalize_tag(t) for s in sentences for t in s.columns["GOLD"]]


@dataclass
class EnsembleModel:
    """Fitted voting weights, word vocabulary, feature encoder, and forest.

    Serialized bundles are local Python objects: load only artifacts you trust.
    Prediction ignores GOLD even when callers' Sentence objects contain it.
    """

    weights: dict[str, float]
    vocabulary: set[str]
    vectorizer: DictVectorizer
    forest: RandomForestClassifier
    seed: int
    n_estimators: int

    @classmethod
    def fit(cls, sentences: Sequence[Sentence], vocabulary: set[str], *, seed: int = 18,
            n_estimators: int = 200) -> EnsembleModel:
        weights = fit_vote_weights(sentences)
        vocabulary = set(vocabulary)
        vectorizer = DictVectorizer()
        x = vectorizer.fit_transform(_features(sentences, vocabulary))
        forest = RandomForestClassifier(n_estimators=n_estimators, random_state=seed,
                                        **FOREST_SETTINGS)
        forest.fit(x, _gold(sentences))
        return cls(weights, vocabulary, vectorizer, forest, seed, n_estimators)

    def predict(self, sentences: Sequence[Sentence]) -> dict[str, list[list[str]]]:
        _validate(sentences, require_gold=False)
        forest_tags = iter(self.forest.predict(
            self.vectorizer.transform(_features(sentences, self.vocabulary))))
        result: dict[str, list[list[str]]] = {col: [] for col in ENSEMBLE_COLUMNS}
        weights = [self.weights[col] for col in TAGGERS]
        for sent in sentences:
            majority, weighted, forest = [], [], []
            for i in range(len(sent)):
                tags = [sent.columns[col][i] for col in TAGGERS]
                majority.append(majority_vote(tags))
                weighted.append(weighted_vote(tags, weights))
                forest.append(str(next(forest_tags)))
            for col, values in zip(ENSEMBLE_COLUMNS, (majority, weighted, forest)):
                result[col].append(values)
        return result

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> EnsembleModel:
        return joblib.load(path)


def cross_validate(sentences: Sequence[Sentence], vocabulary: set[str], *, n_splits: int = 10,
                   seed: int = 18, n_estimators: int = 200) -> tuple[dict, dict]:
    """Out-of-fold development predictions, keeping entire opinions together.

    Weights, feature categories, and forest are freshly fitted within each
    training fold. No all-development fitted model contributes to these scores.
    Opinion grouping does not prove different documents from one case are grouped.
    """
    _validate(sentences, require_gold=True)
    groups = [s.group for s in sentences]
    if len(set(groups)) < n_splits:
        raise ValueError(f"Need at least {n_splits} opinion groups for {n_splits}-fold validation")
    predictions = {col: [None] * len(sentences) for col in ENSEMBLE_COLUMNS}
    folds = []
    splitter = GroupKFold(n_splits=n_splits)
    for fold, (train_indices, validation_indices) in enumerate(
            splitter.split(sentences, groups=groups), start=1):
        training = [sentences[i] for i in train_indices]
        validation = [sentences[i] for i in validation_indices]
        model = EnsembleModel.fit(training, vocabulary, seed=seed, n_estimators=n_estimators)
        held_out = model.predict(validation)
        for col in ENSEMBLE_COLUMNS:
            for index, tags in zip(validation_indices, held_out[col]):
                predictions[col][index] = tags
        folds.append({"fold": fold,
                      "train_groups": sorted({s.group for s in training}),
                      "validation_groups": sorted({s.group for s in validation}),
                      "train_tokens": sum(map(len, training)),
                      "validation_tokens": sum(map(len, validation)),
                      "weights": model.weights})
    gold = _gold(sentences)
    accuracies = {col: sum(normalize_tag(t) == g for s in sentences
                           for t, g in zip(s.columns[col],
                                           map(normalize_tag, s.columns["GOLD"]))) / len(gold)
                  for col in TAGGERS}
    for col in ENSEMBLE_COLUMNS:
        flat = [tag for sent in predictions[col] for tag in sent]
        accuracies[col] = sum(p == g for p, g in zip(flat, gold)) / len(gold)
    report = {"evaluation": "out_of_fold_development", "n_splits": n_splits, "seed": seed,
              "sentences": len(sentences), "tokens": len(gold),
              "opinion_groups": len(set(groups)), "accuracies": accuracies, "folds": folds,
              "forest": {"n_estimators": n_estimators, "random_state": seed, **FOREST_SETTINGS},
              "feature_definition": FEATURE_DEFINITION,
              "tie_rule": "first proposing tagger in fixed TAGGERS order",
              "tagger_order": list(TAGGERS), "sklearn_version": sklearn.__version__}
    return predictions, report
