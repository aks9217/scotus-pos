"""Grouped 10-fold assignment for the legal dev set.

Every sentence is assigned to a fold through its case_group_id from
data/gold/manifest.jsonl (falling back to its opinion ID, Sentence.group,
if a sentence has no case_group_id). All sentences of one case group are in
the same fold, so no case or opinion is ever in both the training and the
held-out part of a fold.

Assignment is deterministic: groups are sorted by token count (largest
first, ties by group ID) and each is placed in the fold with the fewest
tokens so far (ties: lowest fold number). This balances token counts across
folds without any randomness. The same assignment is used for weighted
voting and the Random Forest.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from .io import Sentence

N_FOLDS = 10


def group_of(sent: Sentence, manifest: dict[str, dict]) -> str:
    rec = manifest.get(sent.sent_id) or {}
    return rec.get("case_group_id") or sent.group


def assign_folds(sents: list[Sentence], manifest: dict[str, dict], n_folds: int = N_FOLDS) -> dict[str, int]:
    """group ID -> fold number (0 .. n_folds-1)."""
    sizes: dict[str, int] = defaultdict(int)
    for s in sents:
        sizes[group_of(s, manifest)] += len(s)
    if len(sizes) < n_folds:
        raise ValueError(f"only {len(sizes)} groups; cannot make {n_folds} grouped folds")
    load = [0] * n_folds
    folds = {}
    for g in sorted(sizes, key=lambda g: (-sizes[g], g)):
        k = min(range(n_folds), key=lambda f: (load[f], f))
        folds[g] = k
        load[k] += sizes[g]
    return folds


def sentence_folds(sents: list[Sentence], manifest: dict[str, dict], n_folds: int = N_FOLDS) -> list[int]:
    """Fold number for each sentence, in order."""
    folds = assign_folds(sents, manifest, n_folds)
    return [folds[group_of(s, manifest)] for s in sents]


def write_fold_assignments(path: Path, sents: list[Sentence], manifest: dict[str, dict],
                           fold_of_sent: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sentence_id", "record_id", "case_group_id", "n_tokens", "fold"])
        for s, k in zip(sents, fold_of_sent):
            w.writerow([s.sent_id, s.group, group_of(s, manifest), len(s), k])
