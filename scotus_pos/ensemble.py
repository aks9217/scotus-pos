"""Majority vote and accuracy-weighted vote over the seven taggers.

    python -m scotus_pos.ensemble          # 10-fold grouped CV on legal dev

Voting rules (fixed before any test-set evaluation):

* Inputs are the seven tagger columns, each passed through normalize_tag.
  GOLD is never an input; it is only used to estimate weights on the
  training part of a fold and to score.
* Missing predictions are rejected (ValueError). There is no abstention.
* Majority vote: each tagger has one vote; the tag with the most votes wins.
* Weighted vote: each tagger's vote counts as its token accuracy on the
  training data; the tag with the largest summed weight wins.
* Ties (both methods): among the tied tags, choose the one proposed by the
  highest-ranked tagger, where taggers are ranked by accuracy on the
  training data (training folds during CV, all of dev for the final model),
  and equal accuracies are broken by the fixed column order
  NLTK, STANFORD, SPACY_SM, SPACY_TRF, FLAIR, STANZA, HMM.
  Weighted sums are compared after rounding to 12 decimal places so that
  floating-point noise is not mistaken for a real difference.

Cross-validation uses the grouped folds from scotus_pos.folds. For each
fold, weights and the tie order come from the other nine folds only; the
held-out fold is then predicted. Pooling the ten held-out folds gives one
out-of-fold prediction per dev token.

Outputs (in results/):
  dev_predictions.tsv     the tagged dev file plus MAJORITY and WEIGHTED (out-of-fold)
  fold_assignments.csv    sentence -> case group -> fold
  ensemble_weights.json   per-fold weights and tie orders, plus the final all-dev fit
  dev_metrics_voting.csv  dev accuracy of every tagger, both votes and the oracle
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .folds import N_FOLDS, sentence_folds, write_fold_assignments
from .io import MISSING, Sentence, read_columns, write_columns
from .paths import ROOT, TAGGED_DIR
from .tagset import normalize_tag
from .validate import load_manifest, validate

TAGGER_COLUMNS = ["NLTK", "STANFORD", "SPACY_SM", "SPACY_TRF", "FLAIR", "STANZA", "HMM"]
RESULTS_DIR = ROOT / "results"
_ROUND = 12


# ---------------------------------------------------------------- data

@dataclass
class TokenTable:
    """Flat, token-level view of a tagged file (all tags normalized)."""
    sentences: list[Sentence]
    tokens: list[str]
    gold: list[str]
    preds: list[dict[str, str]]      # one {tagger: tag} per token
    sent_index: list[int]            # which sentence each token belongs to


def load_table(path: Path, taggers: list[str] = TAGGER_COLUMNS) -> TokenTable:
    columns, sents = read_columns(path)
    missing_cols = [t for t in ["GOLD", *taggers] if t not in columns]
    if missing_cols:
        raise ValueError(f"{path}: missing columns {missing_cols}")
    tokens, gold, preds, sidx = [], [], [], []
    for si, s in enumerate(sents):
        for i, tok in enumerate(s.tokens):
            tokens.append(tok)
            gold.append(normalize_tag(s.columns["GOLD"][i]))
            preds.append({t: normalize_tag(s.columns[t][i]) for t in taggers})
            sidx.append(si)
    return TokenTable(sents, tokens, gold, preds, sidx)


# ---------------------------------------------------------------- voting

def _check(votes: dict[str, str]) -> None:
    for tagger, tag in votes.items():
        if tag == MISSING or not tag:
            raise ValueError(f"missing prediction from {tagger}; abstention is not supported")


def tie_order(accuracy: dict[str, float], taggers: list[str] = TAGGER_COLUMNS) -> list[str]:
    """Taggers ranked best-first by accuracy; equal accuracy keeps column order."""
    return sorted(taggers, key=lambda t: (-round(accuracy[t], _ROUND), taggers.index(t)))


def _pick(scores: dict[str, float], votes: dict[str, str], order: list[str]) -> str:
    best = max(round(v, _ROUND) for v in scores.values())
    tied = {tag for tag, v in scores.items() if round(v, _ROUND) == best}
    if len(tied) == 1:
        return next(iter(tied))
    for tagger in order:
        if votes[tagger] in tied:
            return votes[tagger]
    raise AssertionError("tie order does not cover the voting taggers")


def is_tie(scores: dict[str, float]) -> bool:
    best = max(round(v, _ROUND) for v in scores.values())
    return sum(round(v, _ROUND) == best for v in scores.values()) > 1


def majority_scores(votes: dict[str, str]) -> dict[str, float]:
    _check(votes)
    return dict(Counter(votes.values()))


def weighted_scores(votes: dict[str, str], weights: dict[str, float]) -> dict[str, float]:
    _check(votes)
    scores: dict[str, float] = defaultdict(float)
    for tagger, tag in votes.items():
        scores[tag] += weights[tagger]
    return dict(scores)


def majority_vote(votes: dict[str, str], order: list[str]) -> str:
    return _pick(majority_scores(votes), votes, order)


def weighted_vote(votes: dict[str, str], weights: dict[str, float], order: list[str]) -> str:
    return _pick(weighted_scores(votes, weights), votes, order)


# ---------------------------------------------------------------- fitting

def tagger_accuracies(table: TokenTable, idx: list[int], taggers: list[str] = TAGGER_COLUMNS) -> dict[str, float]:
    """Token accuracy of each tagger on the tokens in idx (used as vote weights)."""
    if not idx:
        raise ValueError("no training tokens")
    return {t: sum(table.preds[i][t] == table.gold[i] for i in idx) / len(idx) for t in taggers}


def fit(table: TokenTable, idx: list[int]) -> dict:
    """Weights and tie order estimated from the tokens in idx only."""
    acc = tagger_accuracies(table, idx)
    return {"weights": acc, "tie_order": tie_order(acc), "n_tokens": len(idx)}


def predict(table: TokenTable, idx: list[int], model: dict) -> tuple[list[str], list[str]]:
    maj = [majority_vote(table.preds[i], model["tie_order"]) for i in idx]
    wtd = [weighted_vote(table.preds[i], model["weights"], model["tie_order"]) for i in idx]
    return maj, wtd


def token_folds(table: TokenTable, fold_of_sent: list[int]) -> list[int]:
    return [fold_of_sent[si] for si in table.sent_index]


def cross_validate(table: TokenTable, fold_of_token: list[int], n_folds: int = N_FOLDS) -> dict:
    """Out-of-fold MAJORITY and WEIGHTED predictions, one per token."""
    n = len(table.gold)
    oof = {"MAJORITY": [None] * n, "WEIGHTED": [None] * n}
    per_fold = []
    for k in range(n_folds):
        train = [i for i in range(n) if fold_of_token[i] != k]
        held = [i for i in range(n) if fold_of_token[i] == k]
        model = fit(table, train)
        maj, wtd = predict(table, held, model)
        for i, m, w in zip(held, maj, wtd):
            if oof["MAJORITY"][i] is not None:
                raise AssertionError(f"token {i} predicted twice")
            oof["MAJORITY"][i], oof["WEIGHTED"][i] = m, w
        per_fold.append({"fold": k, "n_train": len(train), "n_held_out": len(held), **model})
    if any(p is None for col in oof.values() for p in col):
        raise AssertionError("some tokens received no out-of-fold prediction")
    return {"oof": oof, "folds": per_fold}


# ---------------------------------------------------------------- scoring

def accuracy(pred: list[str], gold: list[str]) -> float:
    return sum(p == g for p, g in zip(pred, gold)) / len(gold)


def oracle_correct(table: TokenTable, taggers: list[str] = TAGGER_COLUMNS) -> list[bool]:
    """True where at least one tagger matches gold."""
    return [any(p[t] == g for t in taggers) for p, g in zip(table.preds, table.gold)]


def gap_recovered(system: float, best_single: float, oracle: float) -> float | None:
    """(system - best) / (oracle - best); None when the oracle equals the best tagger."""
    denom = oracle - best_single
    return None if denom == 0 else (system - best_single) / denom


# ---------------------------------------------------------------- main

def environment() -> str:
    import platform
    from importlib.metadata import PackageNotFoundError, version
    lines = [f"python {platform.python_version()}", f"platform {platform.platform()}"]
    for pkg in ["numpy", "pandas", "scikit-learn", "scipy", "joblib", "matplotlib", "pytest"]:
        try:
            lines.append(f"{pkg} {version(pkg)}")
        except PackageNotFoundError:
            lines.append(f"{pkg} not installed")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    problems = validate("dev")
    if problems:
        raise SystemExit("dev.tsv failed validation; run python -m scotus_pos.validate")

    table = load_table(TAGGED_DIR / "dev.tsv")
    manifest = load_manifest()
    fold_of_sent = sentence_folds(table.sentences, manifest)
    write_fold_assignments(out / "fold_assignments.csv", table.sentences, manifest, fold_of_sent)
    fold_of_token = token_folds(table, fold_of_sent)

    cv = cross_validate(table, fold_of_token)
    final = fit(table, list(range(len(table.gold))))

    # out-of-fold predictions added as new columns to a copy of the dev file
    pos = 0
    for s in table.sentences:
        n = len(s)
        for col, preds in cv["oof"].items():
            s.columns[col] = preds[pos:pos + n]
        pos += n
    write_columns(out / "dev_predictions.tsv", table.sentences,
                  ["GOLD", *TAGGER_COLUMNS, "MAJORITY", "WEIGHTED"])

    (out / "ensemble_weights.json").write_text(json.dumps({
        "description": "Vote weights = token accuracy on training tokens. 'folds' are the CV fits; "
                       "'final' is fit on all of legal dev and is the frozen model for --final.",
        "folds": cv["folds"], "final": final}, indent=2) + "\n")
    (out / "environment.txt").write_text(environment())

    # scores
    acc = {t: accuracy([p[t] for p in table.preds], table.gold) for t in TAGGER_COLUMNS}
    best = max(TAGGER_COLUMNS, key=lambda t: (acc[t], -TAGGER_COLUMNS.index(t)))
    oracle = sum(oracle_correct(table)) / len(table.gold)
    for col in ("MAJORITY", "WEIGHTED"):
        acc[col] = accuracy(cv["oof"][col], table.gold)
    maj_ties = sum(is_tie(majority_scores(p)) for p in table.preds)
    wtd_ties = sum(is_tie(weighted_scores(p, final["weights"])) for p in table.preds)
    unanimous = sum(len(set(p.values())) == 1 for p in table.preds)

    rows = []
    for name in [*TAGGER_COLUMNS, "MAJORITY", "WEIGHTED"]:
        kind = "tagger" if name in TAGGER_COLUMNS else "ensemble (out-of-fold)"
        gr = gap_recovered(acc[name], acc[best], oracle) if name not in TAGGER_COLUMNS else None
        rows.append([name, kind, f"{acc[name]:.4f}", sum(1 for _ in table.gold),
                     "" if gr is None else f"{gr:.3f}"])
    rows.append(["ORACLE", "upper bound (any tagger correct)", f"{oracle:.4f}", len(table.gold), ""])
    with (out / "dev_metrics_voting.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "kind", "accuracy", "n_tokens", "gap_recovered_vs_best"])
        w.writerows(rows)

    print(f"Legal dev: {len(table.sentences)} sentences, {len(table.gold):,} tokens, "
          f"{len(set(fold_of_sent))} folds\n")
    print("| System | Dev accuracy | Gap recovered |\n|---|---:|---:|")
    for r in rows:
        print(f"| {r[0]} | {r[2]} | {r[4] or '–'} |")
    print(f"\nBest individual tagger on dev (frozen baseline): {best}")
    print(f"All seven agree on {unanimous:,} tokens ({unanimous / len(table.gold):.1%})")
    print(f"Majority-vote ties: {maj_ties} tokens; weighted-vote ties (final weights): {wtd_ties}")
    print(f"Final all-dev weights: " + ", ".join(f"{t} {final['weights'][t]:.4f}" for t in TAGGER_COLUMNS))
    print(f"Final tie order: {' > '.join(final['tie_order'])}")
    print(f"\nWrote {', '.join(p.name for p in sorted(out.iterdir()))} to {out}")


if __name__ == "__main__":
    main()
