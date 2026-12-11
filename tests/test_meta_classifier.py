"""Feature encoding and fold isolation for the Random Forest meta-classifier."""

from scotus_pos.ensemble import TAGGER_COLUMNS, TokenTable
from scotus_pos.meta_classifier import BINARY, CATEGORICAL, build_features, make_pipeline, token_features

VOCAB = frozenset({"The", "court", "ruled"})


def preds(tag):
    return {t: tag for t in TAGGER_COLUMNS}


def test_token_features():
    f = token_features("Certiorari", preds("NNP"), True, VOCAB)
    assert (f["suf1"], f["suf2"], f["suf3"]) == ("i", "ri", "ari")
    assert f["init_upper"] == 1 and f["all_upper"] == 0 and f["sent_initial"] == 1
    assert f["unknown"] == 1
    assert f["tag_SPACY_TRF"] == "NNP"


def test_unknown_is_case_sensitive():
    assert token_features("court", preds("NN"), False, VOCAB)["unknown"] == 0
    assert token_features("Court", preds("NNP"), False, VOCAB)["unknown"] == 1


def test_short_tokens_and_flags():
    f = token_features("U.S.", preds("NNP"), False, VOCAB)
    assert f["all_upper"] == 1 and f["has_digit"] == 0 and f["suf3"] == ".s."
    f = token_features("§", preds("NN"), False, VOCAB)
    assert f["suf2"] == "§" and f["all_upper"] == 0
    assert token_features("1404(a)", preds("CD"), False, VOCAB)["has_digit"] == 1


def test_gold_is_never_a_feature():
    t = TokenTable([], ["The", "court"], ["DT", "NN"], [preds("DT"), preds("NN")], [0, 0])
    X = build_features(t, VOCAB)
    assert list(X.columns) == CATEGORICAL + BINARY
    assert not any("GOLD" in c.upper() for c in X.columns)
    assert X["sent_initial"].tolist() == [1, 0]


def test_pipeline_handles_unseen_categories():
    train = TokenTable([], ["The", "court"] * 5, ["DT", "NN"] * 5, [preds("DT"), preds("NN")] * 5, [0] * 10)
    model = make_pipeline().fit(build_features(train, VOCAB), train.gold)
    test = TokenTable([], ["zebra"], ["NN"], [preds("XYZ")], [0])  # unseen tag and suffix
    assert len(model.predict(build_features(test, VOCAB))) == 1
