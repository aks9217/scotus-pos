"""Evaluation metrics, test-set guard, error-analysis flags and agreement."""

import json

import numpy as np
import pytest

from scotus_pos import evaluate as ev
from scotus_pos.agreement import adjudication_sheet, pairwise_kappa
from scotus_pos.error_analysis import flag_sentence, outcome
from scotus_pos.io import Sentence


def test_diff_breakdown_categories():
    gold = ["NN", "VB", "JJ", "DT", "IN"]
    base = ["NN", "NN", "NN", "DT", "RB"]
    syst = ["VB", "VB", "RB", "DT", "RB"]
    d = ev.diff_breakdown(base, syst, gold)
    assert d["new_error"] == 1          # NN right -> VB wrong
    assert d["correction"] == 1         # VB fixed
    assert d["changed_error"] == 1      # JJ: NN wrong -> RB wrong
    assert d["unchanged_correct"] == 1  # DT
    assert d["unchanged_error"] == 1    # IN: RB -> RB
    assert d["tokens_differing"] == 3 and d["net_gain"] == 0 and d["n_tokens"] == 5


def test_accuracy_on_known_unknown():
    pred, gold = ["NN", "VB", "JJ"], ["NN", "NN", "JJ"]
    unknown = [False, True, True]
    assert ev.accuracy_on(pred, gold, [not u for u in unknown]) == (1.0, 1)
    assert ev.accuracy_on(pred, gold, unknown) == (0.5, 2)
    assert ev.accuracy_on(pred, gold, [False] * 3) == (None, 0)


def test_mcnemar_and_holm():
    a = np.array([True] * 10 + [False] * 2)
    b = np.array([False] * 10 + [True] * 2)
    bb, cc, p = ev.mcnemar(a, b)
    assert (bb, cc) == (10, 2) and p < 0.05
    assert ev.mcnemar(a, a)[2] == 1.0
    assert ev.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_cluster_bootstrap_identical_systems_have_zero_diff():
    corr = {"A": np.array([True, False, True, True]), "B": np.array([True, False, True, True])}
    ci, dci = ev.cluster_bootstrap(corr, ["c1", "c1", "c2", "c3"], [("A", "B")], n_boot=200)
    assert dci[("A", "B")] == (0.0, 0.0)
    assert 0.0 <= ci["A"][0] <= ci["A"][1] <= 1.0


def test_final_refuses_without_frozen_config(tmp_path):
    with pytest.raises(SystemExit):
        ev.check_frozen(tmp_path)


def test_final_refuses_when_artifact_changed(tmp_path, monkeypatch):
    for a in ev.FROZEN_ARTIFACTS:
        (tmp_path / a).write_text("x")
    cfg = {"artifacts_sha256": {a: ev._sha256(tmp_path / a) for a in ev.FROZEN_ARTIFACTS}, "code_sha256": {}}
    (tmp_path / ev.FROZEN.name).write_text(json.dumps(cfg))
    assert ev.check_frozen(tmp_path) == cfg
    (tmp_path / "meta_classifier.joblib").write_text("changed")
    with pytest.raises(SystemExit):
        ev.check_frozen(tmp_path)


def test_stats_requires_final_for_test(monkeypatch):
    from scotus_pos import stats
    monkeypatch.setattr("sys.argv", ["stats", "--split", "test"])
    with pytest.raises(SystemExit):
        stats.main()


def test_error_flags():
    toks = ["Coe", "v.", "Errol", ",", "116", "U.S.", "517", ";", "certiorari", "said", "lands", "thereof"]
    gold = ["NNP", "IN", "NNP", ",", "CD", "NNP", "CD", ":", "FW", "JJ", "NNS", "RB"]
    preds = [{g} for g in gold]
    preds[10] = {"NNS", "VBZ"}
    f = flag_sentence(toks, gold, preds)
    assert f[1]["case_name"] and f[2]["case_name"]
    assert f[4]["citation"] and f[5]["citation"]
    assert f[8]["latin"]
    assert f[9]["archaic"] and f[11]["archaic"]
    assert f[10]["noun_verb"]
    assert not f[3]["case_name"] and not any(f[7].values())


def test_outcome():
    assert outcome("NN", "VB", "VB") == "correction"
    assert outcome("VB", "NN", "VB") == "new_error"
    assert outcome("NN", "JJ", "VB") == "changed_error"
    assert outcome("NN", "NN", "VB") == "same_error"


def test_kappa_and_adjudication():
    def ann(tags):
        return [Sentence("s1", ["a", "b", "c", "d"], {"GOLD": tags})]
    data = {"A1": ann(["NN", "VB", "DT", "JJ"]), "A2": ann(["NN", "VB", "DT", "NN"]), "A3": ann(["NN", "VB", "DT", "JJ"])}
    rows = {(r["annotator_a"], r["annotator_b"]): r for r in pairwise_kappa(data)}
    assert rows[("A1", "A3")]["cohen_kappa"] == pytest.approx(1.0)
    assert rows[("A1", "A2")]["raw_agreement"] == 0.75
    assert adjudication_sheet(data)[0].columns["GOLD"] == ["NN", "VB", "DT", "?"]


def test_kappa_rejects_misaligned_files():
    a = [Sentence("s1", ["a", "b"], {"GOLD": ["NN", "VB"]})]
    b = [Sentence("s1", ["a", "c"], {"GOLD": ["NN", "VB"]})]
    with pytest.raises(ValueError):
        pairwise_kappa({"A1": a, "A2": b})


def test_tuggener_paper_table2_example():
    # Tuggener (2017) Table 2: five cases A-E; S1 = A B C X Y, S2 = Z B C D U, S3 = Z W C D E.
    # The paper's overlap (1 - diff) is S1,S2 40%, S2,S3 60%, S1,S3 20%.
    s1, s2, s3 = list("ABCXY"), list("ZBCDU"), list("ZWCDE")
    assert 1 - ev.diff_rate(s1, s2) == pytest.approx(0.4)
    assert 1 - ev.diff_rate(s2, s3) == pytest.approx(0.6)
    assert 1 - ev.diff_rate(s1, s3) == pytest.approx(0.2)


def test_tuggener_class_shares_and_label_changes():
    gold = ["NN", "VB", "JJ", "DT", "NN"]
    base = ["NN", "NN", "NN", "DT", "VB"]
    syst = ["VB", "VB", "RB", "DT", "NN"]
    d = ev.diff_breakdown(base, syst, gold)
    assert d["tokens_differing"] == 4 and d["share_differing"] == pytest.approx(0.8)
    assert d["correction_pct_of_diff"] == pytest.approx(0.5)   # NN->VB, VB->NN
    assert d["new_error_pct_of_diff"] == pytest.approx(0.25)
    assert d["changed_error_pct_of_diff"] == pytest.approx(0.25)
    rows = {(r[0], r[1]): r[2] for r in ev.label_changes(base, syst, gold)}
    assert rows[("correction", "NN→VB")] == 1 and rows[("correction", "VB→NN")] == 1
    assert rows[("new_error", "NN→VB")] == 1
    assert rows[("changed_error", "JJ→NN→RB")] == 1   # gold -> baseline -> system
