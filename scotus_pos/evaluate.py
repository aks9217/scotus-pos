"""Evaluation of the seven taggers and the three ensembles.

    python -m scotus_pos.evaluate              # legal dev (out-of-fold ensembles) -> results/
    python -m scotus_pos.evaluate --freeze     # record the frozen configuration (after team sign-off)
    python -m scotus_pos.evaluate --final      # legal TEST, once, with the frozen systems -> results/final/

Run python -m scotus_pos.ensemble and python -m scotus_pos.meta_classifier first.

Metrics, for every system on the same tokens (all tags normalize_tag'd):
  * token accuracy, plus accuracy on known / unknown tokens (unknown = word form
    not in WSJ 02-21, exact case-sensitive match) with counts;
  * accuracy excluding the token "to" (the gold set tags every "to" TO, while
    several taggers use IN for prepositional "to"; reported separately, no tags changed);
  * per-tag precision, recall, F1 and support; confusion matrices; top confusions;
  * oracle accuracy (correct if any of the seven taggers is correct) and the share
    of the best-tagger-to-oracle gap each ensemble recovers. The oracle bounds
    systems that choose one of the seven tags; the Random Forest may output other tags;
  * Tuggener's (2017) comparative evaluation, checked against the paper (EACL 2017,
    sections 2-3, Eq. 1, Algorithm 1, Tables 3, 4 and 9):
      - diff(S1, S2) = share of all tokens whose labels differ between two outputs,
        regardless of correctness (Eq. 1); reported for every pair of systems
        next to their accuracy difference (Table 3);
      - with S1 = frozen best tagger and S2 = each ensemble, the differing tokens are
        split into corrections (S1 wrong, S2 right), new errors (S1 right, S2 wrong)
        and changed errors (both wrong, different labels), each given as a count and
        as a share of the differing tokens (Algorithm 1, Table 4);
      - the most frequent label changes per class: S1->S2 for corrections and new
        errors, gold->S1->S2 for changed errors (Table 4);
      - oracle upper bound overall and for the ten most frequent gold tags, with its
        gain over the best tagger (section 3, Table 9).
    unchanged_correct / unchanged_error are extra counts not in the paper;
  * 95% percentile bootstrap intervals that resample whole case groups
    (case_group_id; 2,000 resamples, seed 18), and paired intervals for differences;
  * exact McNemar tests on paired token correctness, with Holm correction over the
    comparisons made. Tokens within an opinion are not independent, so the nominal
    p-values are optimistic; the clustered bootstrap intervals are the main evidence.
  * WSJ 24 vs legal dev accuracy for the seven taggers (dev runs only). spaCy and
    Flair are trained on OntoNotes 5, which contains WSJ text, so their WSJ 24 scores
    may be inflated.

Dev numbers for MAJORITY, WEIGHTED and RANDOM_FOREST are out-of-fold predictions
from results/dev_predictions.tsv. --final uses the models fitted on all of dev
(results/ensemble_weights.json "final", results/meta_classifier.joblib) and refuses
to run unless they match the hashes recorded by --freeze.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import precision_recall_fscore_support

from .ensemble import (
    RESULTS_DIR, TAGGER_COLUMNS, TokenTable, gap_recovered, load_table, majority_vote,
    oracle_correct, weighted_vote,
)
from .folds import group_of
from .io import read_columns, write_columns
from .paths import TAGGED_DIR
from .tagset import normalize_tag
from .validate import load_manifest

ENSEMBLES = ["MAJORITY", "WEIGHTED", "RANDOM_FOREST"]
SYSTEMS = TAGGER_COLUMNS + ENSEMBLES
COMPARISONS = [("MAJORITY", None), ("WEIGHTED", None), ("RANDOM_FOREST", None),  # None = frozen baseline
               ("WEIGHTED", "MAJORITY"), ("RANDOM_FOREST", "MAJORITY"), ("RANDOM_FOREST", "WEIGHTED")]
N_BOOT = 2000
SEED = 18
FROZEN = RESULTS_DIR / "frozen_config.json"
FROZEN_ARTIFACTS = ["ensemble_weights.json", "meta_classifier.joblib", "meta_classifier_config.json",
                    "fold_assignments.csv"]
FROZEN_CODE = ["ensemble.py", "meta_classifier.py", "evaluate.py", "tagset.py", "folds.py"]


# ---------------------------------------------------------------- metrics

def accuracy_on(pred: list[str], gold: list[str], mask: list[bool]) -> tuple[float | None, int]:
    idx = [i for i, m in enumerate(mask) if m]
    if not idx:
        return None, 0
    return sum(pred[i] == gold[i] for i in idx) / len(idx), len(idx)


def diff_breakdown(base: list[str], system: list[str], gold: list[str]) -> dict:
    """Token-level comparison of a system against a baseline (both scored against gold)."""
    c = Counter()
    for b, s, g in zip(base, system, gold):
        if b == g:
            c["unchanged_correct" if s == g else "new_error"] += 1
        elif s == g:
            c["correction"] += 1
        else:
            c["changed_error" if s != b else "unchanged_error"] += 1
    n = len(gold)
    out = {k: c[k] for k in ["correction", "new_error", "changed_error", "unchanged_correct", "unchanged_error"]}
    out["n_tokens"] = n
    out["tokens_differing"] = out["correction"] + out["new_error"] + out["changed_error"]
    out["share_differing"] = out["tokens_differing"] / n if n else 0.0
    out["net_gain"] = out["correction"] - out["new_error"]
    d = out["tokens_differing"]
    for k in ("correction", "new_error", "changed_error"):  # Tuggener reports each class as % of diff
        out[f"{k}_pct_of_diff"] = out[k] / d if d else 0.0
    return out


def diff_rate(a: list[str], b: list[str]) -> float:
    """Tuggener (2017) Eq. 1: share of tokens whose labels differ between two outputs."""
    return sum(x != y for x, y in zip(a, b)) / len(a) if a else 0.0


def label_changes(base: list[str], system: list[str], gold: list[str], top: int = 5) -> list[list]:
    """Tuggener (2017) Algorithm 1 / Table 4: most frequent label changes per class.
    Corrections and new errors are written base->system; changed errors gold->base->system."""
    groups: dict[str, Counter] = {"correction": Counter(), "new_error": Counter(), "changed_error": Counter()}
    for b, s, g in zip(base, system, gold):
        if b == s:
            continue
        if s == g:
            groups["correction"][f"{b}→{s}"] += 1
        elif b == g:
            groups["new_error"][f"{b}→{s}"] += 1
        else:
            groups["changed_error"][f"{g}→{b}→{s}"] += 1
    rows = []
    for cls, c in groups.items():
        total = sum(c.values())
        rows += [[cls, pat, n, n / total] for pat, n in c.most_common(top)]
    return rows


def per_tag_upper_bound(table: TokenTable, baseline: str, top: int = 10) -> tuple[list[str], list[list]]:
    """Tuggener (2017) Table 9: accuracy of each tagger on the most frequent gold tags, the
    oracle upper bound, and its gain over the baseline (best single tagger)."""
    gold = table.gold
    oracle = oracle_correct(table)
    tags = ["Overall"] + [t for t, _ in Counter(gold).most_common(top)]
    rows = []
    for tag in tags:
        idx = [i for i, g in enumerate(gold) if tag == "Overall" or g == tag]
        accs = [sum(table.preds[i][t] == gold[i] for i in idx) / len(idx) for t in TAGGER_COLUMNS]
        ub = sum(oracle[i] for i in idx) / len(idx)
        base = accs[TAGGER_COLUMNS.index(baseline)]
        rows.append([tag, len(idx), *[f"{a:.4f}" for a in accs], f"{ub:.4f}", f"{ub - base:+.4f}"])
    return ["tag", "n_tokens", *TAGGER_COLUMNS, "upper_bound", f"gain_vs_{baseline}"], rows


def per_tag_rows(name: str, pred: list[str], gold: list[str]) -> list[list]:
    labels = sorted(set(gold) | set(pred))
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=labels, zero_division=0)
    return [[name, t, f"{p[i]:.4f}", f"{r[i]:.4f}", f"{f[i]:.4f}", int(s[i])] for i, t in enumerate(labels)]


def confusion(pred: list[str], gold: list[str]) -> tuple[list[str], dict[tuple[str, str], int]]:
    labels = sorted(set(gold) | set(pred))
    return labels, Counter(zip(gold, pred))


def cluster_bootstrap(correct: dict[str, np.ndarray], clusters: list[str], pairs: list[tuple[str, str]],
                      n_boot: int = N_BOOT, seed: int = SEED) -> tuple[dict, dict]:
    """Percentile 95% CIs for each system's accuracy and for paired differences (a - b),
    resampling whole clusters with replacement."""
    ids = sorted(set(clusters))
    pos = {c: i for i, c in enumerate(ids)}
    ci = np.array([pos[c] for c in clusters])
    n_c = np.bincount(ci, minlength=len(ids)).astype(float)
    sums = {k: np.bincount(ci, weights=v.astype(float), minlength=len(ids)) for k, v in correct.items()}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    W = np.stack([np.bincount(d, minlength=len(ids)) for d in draws]).astype(float)
    denom = W @ n_c
    boot = {k: (W @ s) / denom for k, s in sums.items()}
    lo_hi = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return ({k: lo_hi(v) for k, v in boot.items()},
            {(a, b): lo_hi(boot[a] - boot[b]) for a, b in pairs})


def mcnemar(a_correct: np.ndarray, b_correct: np.ndarray) -> tuple[int, int, float]:
    """Exact (binomial) McNemar test. Returns (a right & b wrong, a wrong & b right, p)."""
    b = int(np.sum(a_correct & ~b_correct))
    c = int(np.sum(~a_correct & b_correct))
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return b, c, p


def holm(pvals: list[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


# ---------------------------------------------------------------- report

def evaluate(table: TokenTable, systems: dict[str, list[str]], clusters: list[str], unknown: list[bool],
             baseline: str, out: Path, tag: str) -> dict:
    """Write every metric file for one split to out/; returns the summary rows."""
    out.mkdir(parents=True, exist_ok=True)
    gold = table.gold
    n = len(gold)
    correct = {k: np.array([p == g for p, g in zip(v, gold)]) for k, v in systems.items()}
    oracle = np.array(oracle_correct(table))
    correct["ORACLE"] = oracle
    acc = {k: float(v.mean()) for k, v in correct.items()}

    pairs = [(a, b or baseline) for a, b in COMPARISONS if a in systems]
    ci, diff_ci = cluster_bootstrap(correct, clusters, pairs)
    not_to = [t.lower() != "to" for t in table.tokens]
    sevens = [set(p.values()) for p in table.preds]

    summary = []
    for k in [*systems, "ORACLE"]:
        kind = ("tagger" if k in TAGGER_COLUMNS else "oracle" if k == "ORACLE" else "ensemble")
        row = {"system": k, "kind": kind, "accuracy": acc[k], "ci_low": ci[k][0], "ci_high": ci[k][1],
               "n_tokens": n, "errors": int(n - correct[k].sum())}
        if k != "ORACLE":
            pred = systems[k]
            row["acc_known"], row["n_known"] = accuracy_on(pred, gold, [not u for u in unknown])
            row["acc_unknown"], row["n_unknown"] = accuracy_on(pred, gold, unknown)
            row["acc_excl_to"], row["n_excl_to"] = accuracy_on(pred, gold, not_to)
            if kind == "ensemble":
                row["gap_recovered"] = gap_recovered(acc[k], acc[baseline], acc["ORACLE"])
                row["tags_outside_seven"] = sum(p not in s for p, s in zip(pred, sevens))
        summary.append(row)

    fields = ["system", "kind", "accuracy", "ci_low", "ci_high", "n_tokens", "errors", "acc_known", "n_known",
              "acc_unknown", "n_unknown", "acc_excl_to", "n_excl_to", "gap_recovered", "tags_outside_seven"]
    _write_csv(out / f"{tag}_metrics.csv", fields, [[_fmt(r.get(f)) for f in fields] for r in summary])

    # per-tag, confusion
    rows = []
    for k, pred in systems.items():
        rows += per_tag_rows(k, pred, gold)
    _write_csv(out / f"{tag}_per_tag.csv", ["system", "tag", "precision", "recall", "f1", "support"], rows)
    conf_dir = out / "confusion"
    conf_dir.mkdir(exist_ok=True)
    top = []
    for k in [baseline, *[e for e in ENSEMBLES if e in systems]]:
        labels, counts = confusion(systems[k], gold)
        _write_csv(conf_dir / f"{tag}_{k}.csv", ["gold \\ predicted", *labels],
                   [[g, *[counts.get((g, p), 0) for p in labels]] for g in labels])
        errs = sorted(((c, g, p) for (g, p), c in counts.items() if g != p), reverse=True)[:15]
        top += [[k, g, p, c] for c, g, p in errs]
    _write_csv(out / f"{tag}_top_confusions.csv", ["system", "gold", "predicted", "count"], top)

    # diff vs baseline, significance
    diff_rows, sig_rows = [], []
    for e in [e for e in ENSEMBLES if e in systems]:
        d = diff_breakdown(systems[baseline], systems[e], gold)
        diff_rows.append([e, baseline, *[_fmt(d[f]) for f in DIFF_FIELDS]])
    _write_csv(out / f"{tag}_diff_vs_best.csv", ["system", "baseline", *DIFF_FIELDS], diff_rows)
    changes = []
    for e in [e for e in ENSEMBLES if e in systems]:
        changes += [[e, baseline, cls, pat, n, f"{p:.4f}"]
                    for cls, pat, n, p in label_changes(systems[baseline], systems[e], gold)]
    _write_csv(out / f"{tag}_label_changes.csv",
               ["system", "baseline", "class", "change", "count", "share_of_class"], changes)
    names = list(systems)
    pw = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pw.append([a, b, f"{diff_rate(systems[a], systems[b]):.4f}", f"{abs(acc[a] - acc[b]):.4f}"])
    _write_csv(out / f"{tag}_pairwise_diff.csv", ["system_a", "system_b", "diff", "abs_acc_diff"], pw)
    head, ub_rows = per_tag_upper_bound(table, baseline)
    _write_csv(out / f"{tag}_per_tag_upper_bound.csv", head, ub_rows)
    raw = []
    for a, b in pairs:
        b_, c_, p = mcnemar(correct[a], correct[b])
        raw.append((a, b, b_, c_, p))
    adj = holm([r[4] for r in raw])
    for (a, b, b_, c_, p), pa in zip(raw, adj):
        lo, hi = diff_ci[(a, b)]
        sig_rows.append([a, b, _fmt(acc[a] - acc[b]), _fmt(lo), _fmt(hi), b_, c_, f"{p:.4g}", f"{pa:.4g}"])
    _write_csv(out / f"{tag}_significance.csv",
               ["system_a", "system_b", "acc_diff", "diff_ci_low", "diff_ci_high",
                "a_right_b_wrong", "a_wrong_b_right", "mcnemar_p", "mcnemar_p_holm"], sig_rows)
    plot_accuracy(summary, baseline, out / f"{tag}_accuracy.png", tag)
    return {"summary": summary, "significance": sig_rows, "diff": diff_rows, "changes": changes}


DIFF_FIELDS = ["correction", "new_error", "changed_error", "unchanged_correct", "unchanged_error",
               "net_gain", "tokens_differing", "share_differing", "n_tokens",
               "correction_pct_of_diff", "new_error_pct_of_diff", "changed_error_pct_of_diff"]


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return v


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- plots

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834"]
LABELS = {"NLTK": "NLTK", "STANFORD": "Stanford", "SPACY_SM": "spaCy small", "SPACY_TRF": "spaCy transformer",
          "FLAIR": "Flair", "STANZA": "Stanza", "HMM": "HMM (HW3)", "MAJORITY": "Majority vote",
          "WEIGHTED": "Weighted vote", "RANDOM_FOREST": "Random Forest", "ORACLE": "Oracle"}


def _axes(fig_w, fig_h):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return plt, fig, ax


def plot_accuracy(summary: list[dict], baseline: str, path: Path, tag: str) -> None:
    rows = sorted([r for r in summary if r["system"] != "ORACLE"], key=lambda r: r["accuracy"])
    oracle = next(r["accuracy"] for r in summary if r["system"] == "ORACLE")
    plt, fig, ax = _axes(7, 4.2)
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=SERIES[0], linewidth=2, solid_capstyle="round")
        ax.plot(r["accuracy"], i, "o", color=SERIES[0], markersize=7, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.text(r["ci_high"] + 0.0015, i, f"{r['accuracy']:.3f}", va="center", fontsize=8, color=INK)
    ax.axvline(oracle, color=INK2, linestyle="--", linewidth=1)
    ax.text(oracle - 0.001, 0, f"oracle {oracle:.3f}", fontsize=8, color=INK2, va="center", ha="right")
    ax.set_yticks(y, [LABELS.get(r["system"], r["system"]) + (" ★" if r["system"] == baseline else "")
                      for r in rows], color=INK)
    lo = min(r["ci_low"] for r in rows)
    ax.set_xlim(max(0.0, lo - 0.01), min(1.0, oracle + 0.008))
    ax.set_xlabel("Token accuracy (95% case-cluster bootstrap interval)", color=INK2, fontsize=9)
    split = "legal dev, ensembles out-of-fold" if tag == "dev" else "legal test (final)"
    ax.set_title(f"POS tagging accuracy, {split}", color=INK, fontsize=11, loc="left")
    fig.text(0.01, 0.01, "★ frozen best individual tagger", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_wsj_vs_legal(wsj: dict[str, float], legal: dict[str, float], path: Path) -> None:
    order = sorted(TAGGER_COLUMNS, key=lambda t: legal[t])
    plt, fig, ax = _axes(7, 3.6)
    for i, t in enumerate(order):
        ax.plot([legal[t], wsj[t]], [i, i], color=GRID, linewidth=2, zorder=1)
        ax.plot(wsj[t], i, "o", color=SERIES[0], markersize=7, markeredgecolor=SURFACE, markeredgewidth=2,
                zorder=2, label="WSJ section 24" if i == 0 else None)
        ax.plot(legal[t], i, "o", color=SERIES[1], markersize=7, markeredgecolor=SURFACE, markeredgewidth=2,
                zorder=2, label="Legal dev" if i == 0 else None)
        ax.text(max(wsj[t], legal[t]) + 0.002, i, f"{(legal[t] - wsj[t]) * 100:+.1f} pts", va="center",
                fontsize=8, color=INK2)
    ax.set_yticks(range(len(order)), [LABELS[t] for t in order], color=INK)
    ax.set_xlabel("Token accuracy", color=INK2, fontsize=9)
    ax.set_title("Accuracy change from news (WSJ 24) to Supreme Court opinions", color=INK, fontsize=11, loc="left")
    leg = ax.legend(loc="lower right", frameon=False, fontsize=8)
    for txt in leg.get_texts():
        txt.set_color(INK)
    ax.set_xlim(min(legal.values()) - 0.01, max(wsj.values()) + 0.02)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- inputs

def unknown_mask(tokens: list[str]) -> list[bool]:
    from .meta_classifier import wsj_vocabulary
    vocab = wsj_vocabulary()
    return [t not in vocab for t in tokens]


def token_clusters(table: TokenTable) -> list[str]:
    manifest = load_manifest()
    return [group_of(table.sentences[si], manifest) for si in table.sent_index]


def best_tagger(table: TokenTable) -> str:
    acc = {t: sum(p[t] == g for p, g in zip(table.preds, table.gold)) for t in TAGGER_COLUMNS}
    return max(TAGGER_COLUMNS, key=lambda t: (acc[t], -TAGGER_COLUMNS.index(t)))


def dev_systems(table: TokenTable, pred_path: Path) -> dict[str, list[str]]:
    _, sents = read_columns(pred_path)
    if [s.sent_id for s in sents] != [s.sent_id for s in table.sentences]:
        raise SystemExit(f"{pred_path} does not match dev.tsv; rerun ensemble and meta_classifier")
    systems = {t: [p[t] for p in table.preds] for t in TAGGER_COLUMNS}
    for e in ENSEMBLES:
        if e not in sents[0].columns:
            raise SystemExit(f"{pred_path} has no {e} column; run ensemble and meta_classifier first")
        systems[e] = [normalize_tag(x) for s in sents for x in s.columns[e]]
    return systems


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(results: Path) -> dict:
    from .paths import ROOT
    table = load_table(TAGGED_DIR / "dev.tsv")
    weights = json.loads((results / "ensemble_weights.json").read_text())["final"]
    cfg = {
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "baseline": best_tagger(table),
        "baseline_rule": "highest legal-dev token accuracy; ties by column order",
        "vote_weights": weights["weights"], "tie_order": weights["tie_order"],
        "artifacts_sha256": {a: _sha256(results / a) for a in FROZEN_ARTIFACTS},
        "code_sha256": {c: _sha256(ROOT / "scotus_pos" / c) for c in FROZEN_CODE},
    }
    (results / FROZEN.name).write_text(json.dumps(cfg, indent=2) + "\n")
    return cfg


def check_frozen(results: Path) -> dict:
    from .paths import ROOT
    path = results / FROZEN.name
    if not path.exists():
        raise SystemExit("no frozen_config.json; run `python -m scotus_pos.evaluate --freeze` after team sign-off")
    cfg = json.loads(path.read_text())
    changed = [a for a, h in cfg["artifacts_sha256"].items() if _sha256(results / a) != h]
    changed += [c for c, h in cfg["code_sha256"].items() if _sha256(ROOT / "scotus_pos" / c) != h]
    if changed:
        raise SystemExit(f"files changed since freezing: {changed}; refusing to run --final")
    return cfg


def final_systems(table: TokenTable, results: Path, cfg: dict) -> dict[str, list[str]]:
    import joblib
    from .meta_classifier import build_features
    systems = {t: [p[t] for p in table.preds] for t in TAGGER_COLUMNS}
    w, order = cfg["vote_weights"], cfg["tie_order"]
    systems["MAJORITY"] = [majority_vote(p, order) for p in table.preds]
    systems["WEIGHTED"] = [weighted_vote(p, w, order) for p in table.preds]
    model = joblib.load(results / "meta_classifier.joblib")
    systems["RANDOM_FOREST"] = list(model.predict(build_features(table)))
    return systems


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS_DIR)
    ap.add_argument("--freeze", action="store_true", help="record frozen configuration and artifact hashes")
    ap.add_argument("--final", action="store_true",
                    help="score the frozen systems on the legal TEST set (run once, after team approval)")
    args = ap.parse_args(argv)
    results: Path = args.results

    if args.freeze:
        cfg = freeze(results)
        print(f"Frozen: baseline {cfg['baseline']}, tie order {' > '.join(cfg['tie_order'])}")
        print(f"Wrote {results / FROZEN.name}")
        return

    if args.final:
        cfg = check_frozen(results)
        table = load_table(TAGGED_DIR / "test.tsv")
        systems = final_systems(table, results, cfg)
        out = results / "final"
        rep = evaluate(table, systems, token_clusters(table), unknown_mask(table.tokens), cfg["baseline"], out, "test")
        pos = 0
        for s in table.sentences:
            for e in ENSEMBLES:
                s.columns[e] = systems[e][pos:pos + len(s)]
            pos += len(s)
        write_columns(out / "test_predictions.tsv", table.sentences, ["GOLD", *TAGGER_COLUMNS, *ENSEMBLES])
        _print(rep, "Legal TEST (final)", cfg["baseline"])
        return

    table = load_table(TAGGED_DIR / "dev.tsv")
    systems = dev_systems(table, results / "dev_predictions.tsv")
    baseline = best_tagger(table)
    rep = evaluate(table, systems, token_clusters(table), unknown_mask(table.tokens), baseline, results, "dev")

    wsj = load_table(TAGGED_DIR / "wsj24.tsv")
    wsj_acc = {t: sum(p[t] == g for p, g in zip(wsj.preds, wsj.gold)) / len(wsj.gold) for t in TAGGER_COLUMNS}
    legal_acc = {t: r["accuracy"] for r in rep["summary"] for t in [r["system"]] if t in TAGGER_COLUMNS}
    _write_csv(results / "wsj24_vs_legal.csv", ["tagger", "wsj24", "legal_dev", "change_pts", "n_wsj24", "n_legal_dev"],
               [[t, f"{wsj_acc[t]:.4f}", f"{legal_acc[t]:.4f}", f"{(legal_acc[t] - wsj_acc[t]) * 100:+.2f}",
                 len(wsj.gold), len(table.gold)] for t in TAGGER_COLUMNS])
    plot_wsj_vs_legal(wsj_acc, legal_acc, results / "wsj24_vs_legal.png")
    _print(rep, "Legal dev (ensembles out-of-fold)", baseline)


def _print(rep: dict, title: str, baseline: str) -> None:
    print(f"## {title}; baseline = {baseline}\n")
    print("| System | Acc | 95% CI | Known | Unknown (n) | Excl. 'to' | Gap rec. |")
    print("|---|---:|---|---:|---:|---:|---:|")
    for r in rep["summary"]:
        unk = f"{r['acc_unknown']:.3f} ({r['n_unknown']})" if r.get("acc_unknown") is not None else ""
        gr = r.get("gap_recovered")
        print(f"| {r['system']} | {r['accuracy']:.4f} | {r['ci_low']:.3f}–{r['ci_high']:.3f} | "
              f"{_fmt(r.get('acc_known')) if r.get('acc_known') is not None else ''} | {unk} | "
              f"{_fmt(r.get('acc_excl_to'))} | {'' if gr is None else f'{gr:.1%}'} |")
    print("\n| A vs B | Diff | Paired 95% CI | A✓B✗ | A✗B✓ | McNemar p | Holm p |\n|---|---:|---|---:|---:|---:|---:|")
    for a, b, d, lo, hi, bb, cc, p, pa in rep["significance"]:
        print(f"| {a} vs {b} | {d} | {lo} to {hi} | {bb} | {cc} | {p} | {pa} |")
    print(f"\nTuggener (2017) breakdown vs {baseline} (class % = share of differing tokens)")
    print("| System | diff | Corrections | New errors | Changed errors |\n|---|---:|---:|---:|---:|")
    f = {k: i + 2 for i, k in enumerate(DIFF_FIELDS)}
    for r in rep["diff"]:
        pct = lambda k: f"{float(r[f[k + '_pct_of_diff']]):.1%} ({r[f[k]]})"
        print(f"| {r[0]} | {float(r[f['share_differing']]):.2%} ({r[f['tokens_differing']]}/{r[f['n_tokens']]}) | "
              f"{pct('correction')} | {pct('new_error')} | {pct('changed_error')} |")
    print("\nTop label changes (RANDOM_FOREST vs baseline):")
    for row in [r for r in rep["changes"] if r[0] == "RANDOM_FOREST"]:
        print(f"  {row[2]:<14} {row[3]:<22} {row[4]:>4}  ({float(row[5]):.1%})")


if __name__ == "__main__":
    main()
