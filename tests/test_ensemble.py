"""Unit tests for voting, tie-breaking, missing values, normalization and grouped folds."""

import pytest

from scotus_pos.ensemble import (
    TAGGER_COLUMNS, TokenTable, cross_validate, gap_recovered, majority_vote,
    oracle_correct, tie_order, token_folds, weighted_vote,
)
from scotus_pos.folds import assign_folds, sentence_folds
from scotus_pos.io import Sentence
from scotus_pos.tagset import normalize_tag

ORDER = TAGGER_COLUMNS  # column order as a neutral tie order for the tests


def votes(*tags):
    return dict(zip(TAGGER_COLUMNS, tags))


def test_majority_picks_most_common():
    # the first dev token, "There": five RB, two EX
    assert majority_vote(votes("EX", "RB", "RB", "RB", "RB", "RB", "EX"), ORDER) == "RB"


def test_majority_tie_uses_tie_order():
    v = votes("NN", "NN", "VB", "VB", "JJ", "JJ", "RB")  # three-way 2-2-2 tie
    assert majority_vote(v, ORDER) == "NN"  # NLTK ranks first
    order = ["SPACY_TRF", *[t for t in ORDER if t != "SPACY_TRF"]]
    assert majority_vote(v, order) == "VB"  # SPACY_TRF voted VB


def test_weighted_vote_overrules_count():
    w = {t: 0.1 for t in TAGGER_COLUMNS}
    w["SPACY_TRF"] = 1.0
    v = votes("NN", "NN", "NN", "VB", "JJ", "JJ", "RB")  # NN 0.3 vs VB 1.0
    assert weighted_vote(v, w, ORDER) == "VB"
    assert majority_vote(v, ORDER) == "NN"


def test_weighted_tie_uses_tie_order():
    w = {t: 1.0 for t in TAGGER_COLUMNS}
    v = votes("NN", "VB", "VB", "NN", "JJ", "JJ", "RB")
    assert weighted_vote(v, w, ["SPACY_TRF", *ORDER]) == "NN"


def test_tie_order_breaks_equal_accuracy_by_column_order():
    acc = {t: 0.9 for t in TAGGER_COLUMNS}
    acc["HMM"] = 0.95
    assert tie_order(acc) == ["HMM", *TAGGER_COLUMNS[:-1]]


@pytest.mark.parametrize("bad", ["_", ""])
def test_missing_prediction_is_rejected(bad):
    with pytest.raises(ValueError):
        majority_vote(votes("NN", bad, "NN", "NN", "NN", "NN", "NN"), ORDER)
    with pytest.raises(ValueError):
        weighted_vote(votes("NN", bad, "NN", "NN", "NN", "NN", "NN"), {t: 1 for t in TAGGER_COLUMNS}, ORDER)


def test_normalization():
    assert normalize_tag("(") == "-LRB-"
    assert normalize_tag("HYPH") == ":"
    assert normalize_tag(" NN ") == "NN"


def test_oracle_and_gap():
    t = TokenTable([], ["a", "b"], ["NN", "VB"],
                   [votes(*["NN"] * 7), votes(*["JJ"] * 7)], [0, 0])
    assert oracle_correct(t) == [True, False]
    assert gap_recovered(0.97, 0.96, 0.99) == pytest.approx(1 / 3)
    assert gap_recovered(0.95, 0.96, 0.99) < 0          # worse than best is allowed
    assert gap_recovered(0.97, 0.96, 0.96) is None      # zero denominator


def _toy(n_groups=12, per_group=2):
    sents, manifest = [], {}
    for g in range(n_groups):
        for k in range(per_group):
            sid = f"wol-{g}-s{k:05d}"
            sents.append(Sentence(sid, ["x"] * (g + 1)))
            manifest[sid] = {"case_group_id": f"cg-{g // 2}" if g < 4 else f"cg-{g}", "record_id": f"wol-{g}"}
    return sents, manifest


def test_folds_keep_case_groups_together():
    sents, manifest = _toy()
    folds = sentence_folds(sents, manifest)
    by_group = {}
    for s, k in zip(sents, folds):
        by_group.setdefault(manifest[s.sent_id]["case_group_id"], set()).add(k)
    assert all(len(ks) == 1 for ks in by_group.values())
    assert sentence_folds(sents, manifest) == folds  # deterministic


def test_too_few_groups_raises():
    sents, manifest = _toy(n_groups=3)
    with pytest.raises(ValueError):
        assign_folds(sents, manifest)


def test_cv_weights_never_see_held_out_fold():
    # each fold's held-out tokens: HMM is always right there and wrong elsewhere,
    # so if held-out data leaked, HMM would get a high weight in that fold.
    sents, manifest = _toy()
    fold_of_sent = sentence_folds(sents, manifest)
    preds, gold, sidx = [], [], []
    for si, s in enumerate(sents):
        for _ in s.tokens:
            preds.append(votes("NN", "NN", "NN", "NN", "NN", "NN", "VB"))
            gold.append("NN")
            sidx.append(si)
    table = TokenTable(sents, ["x"] * len(gold), gold, preds, sidx)
    ft = token_folds(table, fold_of_sent)
    held_fold = 0
    for i in range(len(gold)):
        if ft[i] == held_fold:
            gold[i] = "VB"
    cv = cross_validate(table, ft)
    f0 = cv["folds"][held_fold]
    assert f0["weights"]["HMM"] == 0.0              # no held-out token used
    assert f0["n_train"] + f0["n_held_out"] == len(gold)
    assert all(p is not None for p in cv["oof"]["WEIGHTED"])
