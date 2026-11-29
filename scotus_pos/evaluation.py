"""Metrics and consistency checks for saved development predictions. No fitting."""

from __future__ import annotations

from collections import Counter
from math import fsum, isclose
from typing import Sequence

import numpy as np
from scipy.stats import binomtest

from .io import Sentence
from .tagset import PTB_TAGS, normalize_tag

BASE_TAGGERS = ("NLTK", "STANFORD", "SPACY_SM", "SPACY_TRF", "FLAIR", "STANZA", "HMM")
ENSEMBLES = ("MAJORITY", "WEIGHTED", "RANDOM_FOREST")
SYSTEMS = (*BASE_TAGGERS, *ENSEMBLES)
BASELINE = "SPACY_TRF"
LABELS = sorted(PTB_TAGS)
LATIN = {"certiorari", "habeas", "corpus", "rem", "res", "judicata", "facto", "se",
         "amicus", "curiae", "mandamus", "prima", "facie", "quo", "warranto",
         "supra", "infra", "ante", "post", "ibid", "id"}
ARCHAIC = {"aforesaid", "whereof", "wherein", "whereby", "thereof", "therein", "thereby",
           "herein", "hereof", "heretofore", "thereupon", "therefrom", "said", "whilst", "hath", "doth"}
CATEGORIES = ("citation", "latin", "proper_noun", "noun_verb", "archaic", "unflagged")
CATEGORY_DEFINITIONS = {
    "citation": "token contains a digit or §, or is v./U.S./F.2d/F.3d/Stat./Wall./Cranch/Dall.",
    "latin": "lowercase punctuation-stripped token is in the documented Latin marker list",
    "proper_noun": "gold, baseline, or candidate tag is NNP or NNPS",
    "noun_verb": "the compared tags include both a noun-family and verb-family tag",
    "archaic": "candidate older/legal usage marker from the documented list; ordinary uses can also flag, not proof of an archaic construction",
    "unflagged": "none of the five heuristic flags apply",
}


def _tags(values: Sequence[str]) -> list[str]:
    tags = [normalize_tag(t) for t in values]
    if any(t not in PTB_TAGS for t in tags):
        raise ValueError("Missing or invalid Penn Treebank tag")
    return tags


def _aligned(gold, *others) -> list[str]:
    if any(len(x) != len(gold) for x in others):
        raise ValueError("Token arrays must have equal lengths")
    return _tags(gold)


def _fraction(n: int, d: int) -> float | None:
    return n / d if d else None


def classification_metrics(gold, predicted, known) -> dict:
    gold = _aligned(gold, predicted, known)
    predicted = _tags(predicted)
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    index = {tag: i for i, tag in enumerate(LABELS)}
    for g, p in zip(gold, predicted):
        matrix[index[g], index[p]] += 1
    slices = {}
    for name, keep in (("overall", [True] * len(gold)), ("known", known),
                       ("unknown", [not k for k in known])):
        count = sum(keep)
        correct = sum(g == p for g, p, k in zip(gold, predicted, keep) if k)
        slices[name] = {"tokens": int(count), "correct": int(correct),
                        "accuracy": _fraction(correct, count)}
    per_tag = []
    for i, tag in enumerate(LABELS):
        tp, support, count = int(matrix[i, i]), int(matrix[i].sum()), int(matrix[:, i].sum())
        precision = tp / count if count else 0.0
        recall = tp / support if support else 0.0
        per_tag.append({"tag": tag, "precision": precision, "recall": recall,
                        "f1": 2 * tp / (support + count) if support + count else 0.0,
                        "support": support, "predicted": count})
    return {**slices, "per_tag": per_tag, "confusion": {"labels": LABELS, "matrix": matrix.tolist()}}


def compare_predictions(gold, baseline, candidate) -> dict:
    gold = _aligned(gold, baseline, candidate)
    baseline, candidate = _tags(baseline), _tags(candidate)
    changed = corrections = new_errors = changed_errors = 0
    for g, b, c in zip(gold, baseline, candidate):
        if b != c:
            changed += 1
            corrections += int(b != g and c == g)
            new_errors += int(b == g and c != g)
            changed_errors += int(b != g and c != g)
    counts = dict(changed=changed, corrections=corrections, new_errors=new_errors,
                  changed_errors=changed_errors)
    discordant = corrections + new_errors
    return {**counts,
            "rates_all_tokens": {k: _fraction(v, len(gold)) for k, v in counts.items()},
            "fractions_of_changes": {k: _fraction(v, changed) for k, v in counts.items()},
            "mcnemar": {"discordant": discordant,
                        "pvalue": float(binomtest(min(corrections, new_errors), discordant,
                                                  p=0.5, alternative="two-sided").pvalue)
                        if discordant else 1.0,
                        "method": "exact two-sided binomial McNemar",
                        "interpretation": "exploratory token-level test; opinion dependence and development selection remain"}}


def oracle_metrics(gold, base_predictions: dict, baseline, candidates: dict) -> dict:
    gold = _aligned(gold, baseline, *base_predictions.values(), *candidates.values())
    bases = [_tags(tags) for tags in base_predictions.values()]
    baseline = _tags(baseline)
    correct = sum(any(tags[i] == g for tags in bases) for i, g in enumerate(gold))
    base_accuracy = sum(g == b for g, b in zip(gold, baseline)) / len(gold)
    accuracy = correct / len(gold)
    gap = accuracy - base_accuracy
    return {"correct": correct, "tokens": len(gold), "oracle_accuracy": accuracy,
            "baseline_accuracy": base_accuracy, "gap": gap,
            "recovered_gap": {name: ((sum(p == g for p, g in zip(_tags(tags), gold)) / len(gold)
                                      - base_accuracy) / gap) if gap else None
                              for name, tags in candidates.items()},
            "interpretation": "any-base-correct oracle bounds selection of a proposed base label; Random Forest may exceed it"}


def cluster_bootstrap(gold, predictions: dict, groups, *, baseline=BASELINE,
                      n_resamples: int = 10000, seed: int = 18) -> dict:
    gold = _aligned(gold, groups, *predictions.values())
    if not gold or n_resamples < 1:
        raise ValueError("Nonempty predictions and positive bootstrap count required")
    names = list(predictions)
    if baseline not in names:
        raise ValueError("Bootstrap baseline is missing")
    unique = sorted(set(groups))
    group_index = {group: i for i, group in enumerate(unique)}
    sizes = np.zeros(len(unique), dtype=np.int64)
    correct = np.zeros((len(unique), len(names)), dtype=np.int64)
    normalized = {name: _tags(tags) for name, tags in predictions.items()}
    for i, (group, g) in enumerate(zip(groups, gold)):
        j = group_index[group]
        sizes[j] += 1
        for k, name in enumerate(names):
            correct[j, k] += int(normalized[name][i] == g)
    # One shared draw array gives paired comparisons, preserving whole opinions.
    draws = np.random.default_rng(seed).integers(0, len(unique), size=(n_resamples, len(unique)))
    samples = correct[draws].sum(axis=1) / sizes[draws].sum(axis=1)[:, None]
    intervals = np.quantile(samples, [0.025, 0.975], axis=0)
    deltas = samples - samples[:, [names.index(baseline)]]
    delta_intervals = np.quantile(deltas, [0.025, 0.975], axis=0)
    return {"n_resamples": n_resamples, "seed": seed, "opinion_groups": len(unique),
            "confidence": 0.95, "method": "paired whole-opinion percentile bootstrap; token-weighted accuracy",
            "accuracy_intervals": {name: intervals[:, i].tolist() for i, name in enumerate(names)},
            "paired_delta_intervals": {name: delta_intervals[:, i].tolist() for i, name in enumerate(names)},
            "baseline": baseline,
            "interpretation": "conditional on saved predictions; does not include retraining uncertainty; fold models share training data"}


def heuristic_categories(token: str, gold: str, baseline: str, candidate: str) -> list[str]:
    tags = set(_tags([gold, baseline, candidate]))
    word = token.lower().strip(".,;:!?()[]{}\"'“”‘’")
    flags = []
    if any(c.isdigit() for c in token) or "§" in token or token.lower() in {
            "v.", "u.s.", "f.2d", "f.3d", "stat.", "wall.", "cranch", "dall."}:
        flags.append("citation")
    if word in LATIN:
        flags.append("latin")
    if tags & {"NNP", "NNPS"}:
        flags.append("proper_noun")
    if any(t.startswith("NN") for t in tags) and any(t.startswith("VB") for t in tags):
        flags.append("noun_verb")
    if word in ARCHAIC:
        flags.append("archaic")
    return flags or ["unflagged"]


def error_rows(sentences: Sequence[Sentence], *, baseline=BASELINE, candidates=ENSEMBLES) -> list[dict]:
    rows, offset = [], 0
    for sent in sentences:
        for i, token in enumerate(sent.tokens):
            g, b = normalize_tag(sent.columns["GOLD"][i]), normalize_tag(sent.columns[baseline][i])
            for name in candidates:
                c = normalize_tag(sent.columns[name][i])
                if g == b == c:
                    continue
                event = ("correction" if c == g else "new_error" if b == g else
                         "changed_error" if b != c else "residual_error")
                rows.append({"system": name, "global_token_index": offset + i,
                             "sentence_token_index": i, "sentence_id": sent.sent_id,
                             "opinion_id": sent.group, "token": token,
                             "context": sent.meta.get("text", " ".join(sent.tokens)),
                             "gold": g, "baseline": b, "candidate": c, "event": event,
                             "categories": "|".join(heuristic_categories(token, g, b, c))})
        offset += len(sent)
    return rows


def category_summary(rows: list[dict]) -> dict:
    report = {}
    for system in ENSEMBLES:
        subset = [row for row in rows if row["system"] == system]
        errors = [row for row in subset if row["candidate"] != row["gold"]]
        counts = Counter(flag for row in subset for flag in row["categories"].split("|"))
        error_counts = Counter(flag for row in errors for flag in row["categories"].split("|"))
        report[system] = {"rows": len(subset), "candidate_error_rows": len(errors),
                          "category_counts": {k: counts[k] for k in CATEGORIES},
                          "fractions_of_rows": {k: _fraction(counts[k], len(subset)) for k in CATEGORIES},
                          "candidate_error_category_counts": {k: error_counts[k] for k in CATEGORIES},
                          "fractions_of_candidate_errors": {k: _fraction(error_counts[k], len(errors)) for k in CATEGORIES}}
    return {"systems": report, "definitions": CATEGORY_DEFINITIONS,
            "lexicons": {"latin": sorted(LATIN), "archaic": sorted(ARCHAIC)},
            "interpretation": "heuristic overlapping flags, not manual semantic categories; fractions may sum above one"}


def validate_development(original_sentences, oof_sentences, metadata, source_hashes: dict) -> dict:
    """Reject stale/misaligned data and inconsistent saved OOF bookkeeping.

    Existing metadata lacks a generation-time OOF file hash. These checks audit
    consistency, not a cryptographic proof of the forest's training history.
    """
    def require(ok, message):
        if not ok:
            raise ValueError(message)

    require(metadata.get("evaluation") == "out_of_fold_development", "Saved predictions are not marked out-of-fold development")
    require(metadata.get("final_test_evaluated") is False, "Unexpected final-test metadata")
    for key in ("development", "wsj_training"):
        require(metadata.get("inputs", {}).get(key, {}).get("sha256") == source_hashes[key],
                f"Source hash mismatch: {key}")
    require(len(original_sentences) == len(oof_sentences) == metadata.get("sentences"), "Sentence count mismatch")
    require(metadata.get("tagger_order") == list(BASE_TAGGERS), "Tagger order mismatch")
    for original, saved in zip(original_sentences, oof_sentences):
        require((original.sent_id, original.group, original.tokens) ==
                (saved.sent_id, saved.group, saved.tokens), "Sentence/token alignment mismatch")
        for col in ("GOLD", *BASE_TAGGERS):
            require(original.columns.get(col) == saved.columns.get(col), f"Original column mismatch: {col}")
        for col in ("GOLD", *SYSTEMS):
            values = saved.columns.get(col, [])
            require(len(values) == len(saved), f"Missing or misaligned column: {col}")
            _tags(values)
    total = sum(map(len, original_sentences))
    groups = {s.group for s in original_sentences}
    require(total == metadata.get("tokens") and len(groups) == metadata.get("opinion_groups"), "Saved corpus counts mismatch")
    folds = metadata.get("folds", [])
    require(metadata.get("n_splits") == len(folds) == 10, "Expected ten saved development folds")
    require([f.get("fold") for f in folds] == list(range(1, 11)), "Fold indices mismatch")
    seen = Counter()
    for fold in folds:
        train, validation = set(fold["train_groups"]), set(fold["validation_groups"])
        require(bool(validation) and train == groups - validation and not train & validation,
                "Fold groups are not disjoint complements")
        require(validation <= groups, "Unknown validation opinion")
        seen.update(validation)
        training = [s for s in original_sentences if s.group in train]
        held_out = [s for s in oof_sentences if s.group in validation]
        ntrain = sum(map(len, training))
        require(ntrain == fold["train_tokens"] and sum(map(len, held_out)) == fold["validation_tokens"], "Fold token counts mismatch")
        for col in BASE_TAGGERS:
            correct = sum(normalize_tag(p) == normalize_tag(g) for s in training
                          for p, g in zip(s.columns[col], s.columns["GOLD"]))
            require(isclose(correct / ntrain, fold["weights"][col], rel_tol=0, abs_tol=1e-12),
                    "Fold weights do not match training-only accuracy")
        # Recounting votes audits saved outputs; it does not fit any model.
        for sent in held_out:
            for i in range(len(sent)):
                tags = [normalize_tag(sent.columns[col][i]) for col in BASE_TAGGERS]
                counts = Counter(tags)
                majority = max(tags, key=counts.__getitem__)
                totals = {tag: fsum(fold["weights"][col] for col, t in zip(BASE_TAGGERS, tags) if t == tag)
                          for tag in tags}
                weighted = max(tags, key=totals.__getitem__)
                require(majority == normalize_tag(sent.columns["MAJORITY"][i]) and
                        weighted == normalize_tag(sent.columns["WEIGHTED"][i]), "Saved votes disagree with fold weights/tie order")
    require(set(seen) == groups and all(n == 1 for n in seen.values()), "Every opinion must be held out exactly once")
    for col in SYSTEMS:
        accuracy = sum(normalize_tag(p) == normalize_tag(g) for s in oof_sentences
                       for p, g in zip(s.columns[col], s.columns["GOLD"])) / total
        require(isclose(accuracy, metadata["accuracies"][col], rel_tol=0, abs_tol=1e-12),
                f"Saved accuracy mismatch: {col}")
    return {"status": "passed", "folds": len(folds), "opinion_groups": len(groups),
            "limit": "generation metadata has no OOF file hash; consistency is checked, forest training origin is not independently reconstructed"}
