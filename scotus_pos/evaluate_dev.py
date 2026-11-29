"""Evaluate saved development predictions without loading or fitting any model.

    python -m scotus_pos.evaluate_dev

Inputs are fixed development files, WSJ training vocabulary, saved WSJ 24
base predictions, and sampling metadata. There is no final-legal-test mode.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from .evaluation import (BASELINE, BASE_TAGGERS, ENSEMBLES, SYSTEMS, category_summary,
                         classification_metrics, cluster_bootstrap, compare_predictions,
                         error_rows, oracle_metrics, validate_development)
from .io import read_columns
from .paths import ROOT, TAGGED_DIR, WSJ_DIR
from .tagset import normalize_tag


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case_group_audit(path: Path, dev_sentences) -> dict:
    ids = {s.sent_id: s.group for s in dev_sentences}
    mapping = {}
    seen = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            entry = json.loads(line)
            if entry.get("split") != "dev" or entry.get("sentence_id") not in ids:
                continue
            sid = entry["sentence_id"]
            opinion = ids[sid]
            if entry.get("record_id") != opinion:
                raise ValueError("Development manifest opinion mismatch")
            group = entry.get("case_group_id")
            if opinion in mapping and mapping[opinion] != group:
                raise ValueError("Inconsistent development case-group mapping")
            mapping[opinion] = group
            seen.add(sid)
    if seen != set(ids):
        raise ValueError("Development manifest sentence coverage mismatch")
    inverse = {}
    for opinion, group in mapping.items():
        if group:
            inverse.setdefault(group, []).append(opinion)
    return {"development_opinions": len(mapping),
            "known_mappings": sum(bool(g) for g in mapping.values()),
            "distinct_known_case_groups": len(inverse),
            "mapping": dict(sorted(mapping.items())),
            "shared_case_groups": {g: sorted(v) for g, v in inverse.items() if len(v) > 1},
            "scope": "development sentence metadata only; no final-test labels/predictions inspected",
            "limit": "manifest case_group_id values are grouping aids, not independently verified official case identity; no dev/test case-separation claim"}


def _csv(path: Path, fields: list[str], rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _percent(value) -> str:
    return "undefined" if value is None else f"{100 * value:.2f}%"


def _report(result: dict) -> str:
    lines = ["# Development evaluation — final legal test unrun", "",
             "These results use saved predictions. No models were fitted, tuned, or loaded during evaluation.",
             "Ensemble predictions were made while their development opinion was held out; individual taggers were fixed beforehand.",
             "", f"Baseline: {BASELINE}, selected as the best individual on development data.",
             f"Denominators: {result['tokens']:,} total tokens; {result['systems'][BASELINE]['known']['tokens']:,} known and {result['systems'][BASELINE]['unknown']['tokens']:,} unknown relative to WSJ 02–21.", "",
             "| System | Overall | Known | Unknown | 95% opinion-bootstrap interval |",
             "| --- | ---: | ---: | ---: | --- |"]
    for name, metrics in result["systems"].items():
        lo, hi = result["bootstrap"]["accuracy_intervals"][name]
        lines.append(f"| {name} | {_percent(metrics['overall']['accuracy'])} | {_percent(metrics['known']['accuracy'])} | {_percent(metrics['unknown']['accuracy'])} | {_percent(lo)} to {_percent(hi)} |")
    lines += ["", "Counts and normalized per-tag precision/recall/F1 use the same 45-tag Penn Treebank inventory for every system. Undefined per-tag scores are zero; support and predicted counts make absent tags explicit. They are in `evaluation.json` and `per_tag.csv`. Full confusion tables are in `confusion.csv` (gold rows, predicted columns).", "",
              "| Ensemble versus baseline | Changed | Corrections | New errors | Changed errors | Exact McNemar p | Paired accuracy delta interval |",
              "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for name, comparison in result["comparisons"].items():
        lo, hi = result["bootstrap"]["paired_delta_intervals"][name]
        lines.append(f"| {name} | {comparison['changed']} | {comparison['corrections']} | {comparison['new_errors']} | {comparison['changed_errors']} | {comparison['mcnemar']['pvalue']:.6g} | {100*lo:.2f} to {100*hi:.2f} percentage points |")
    oracle = result["oracle"]
    lines += ["", f"Seven-base any-correct oracle: {_percent(oracle['oracle_accuracy'])}. Gap recovered: " +
              ", ".join(f"{name} {_percent(value)}" for name, value in oracle["recovered_gap"].items()) + ".",
              "The Random Forest can output a tag absent from the base proposals, so this oracle is not its strict upper bound.", "",
              "`errors.csv` contains every residual error, correction, new error and changed error for each ensemble, with source IDs, zero-based token indices, complete sentence context, and compared tags.",
              "Category flags overlap and are explicitly heuristic. They are not human-verified semantic diagnoses. Definitions, marker lists, counts and denominators are in `evaluation.json`.", "",
              "## News-text comparison", "", "| Base system | WSJ 24 | Legal development | Legal minus WSJ (percentage points) |", "| --- | ---: | ---: | ---: |"]
    for name, scores in result["wsj24"]["systems"].items():
        lines.append(f"| {name} | {_percent(scores['accuracy'])} | {_percent(result['systems'][name]['overall']['accuracy'])} | {scores['legal_minus_wsj_percentage_points']:.2f} |")
    audit = result["case_group_audit"]
    lines += ["", "## Interpretation and limits", "",
              f"- Development data: {result['tokens']:,} tokens, {result['sentences']} sentences, {result['opinion_groups']} opinions. Exact-case WSJ training vocabulary defines known/unknown tokens.",
              "- Known/unknown is relative to the shared WSJ 02–21 reference vocabulary; pretrained taggers used different corpora, so unknown here does not mean unseen by every model.",
              f"- Bootstrap: {result['bootstrap']['n_resamples']:,} shared whole-opinion draws, seed {result['bootstrap']['seed']}; accuracy is weighted by token counts. Intervals condition on saved predictions and omit retraining uncertainty. Cross-validation training portions overlap.",
              "- McNemar p values are exploratory: tokens within an opinion are related, and the baseline and comparisons use development data. Paired opinion intervals are the more useful practical comparison. No final-test claim or multiple-comparison correction is made.",
              f"- Metadata audit: {audit['known_mappings']} development opinions have {audit['distinct_known_case_groups']} distinct known case-group IDs. Those IDs were not independently verified; no dev/test case-separation audit is claimed.",
              "- Some pretrained taggers may have seen WSJ 24 during training; their news-text scores are not necessarily independent held-out results.",
              "- Gold-label correctness and human annotation agreement are not established here; separate per-rater labels are absent.",
              "- Source hashes, original-column alignment, opinion fold coverage, training-only weights and saved accuracies passed consistency checks. Original generation metadata lacks an OOF file hash, so these checks do not independently reconstruct the forest's training origin.",
              "- This evaluator did not read final legal test files, load the fitted ensemble bundle, fit models, or change predictions. Full hashes/settings and versions are recorded in `evaluation.json`.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results" / "evaluation")
    ap.add_argument("--seed", type=int, default=18)
    ap.add_argument("--bootstrap", type=int, default=10000, help="whole-opinion bootstrap draws (default: 10000)")
    args = ap.parse_args(argv)
    paths = {"development": TAGGED_DIR / "dev.tsv", "wsj_training": WSJ_DIR / "WSJ_02-21.pos",
             "saved_oof": ROOT / "results" / "ensembles" / "dev_oof.tsv",
             "saved_metrics": ROOT / "results" / "ensembles" / "dev_metrics.json",
             "manifest": ROOT / "data" / "gold" / "manifest.jsonl",
             "wsj24": TAGGED_DIR / "wsj24.tsv"}
    hashes = {key: sha256(path) for key, path in paths.items()}
    _, original = read_columns(paths["development"])
    _, sentences = read_columns(paths["saved_oof"])
    metadata = json.loads(paths["saved_metrics"].read_text(encoding="utf-8"))
    validation = validate_development(original, sentences, metadata, hashes)
    with paths["wsj_training"].open(encoding="utf-8") as fh:
        vocabulary = {line.rstrip("\n").split("\t", 1)[0] for line in fh if line.strip()}
    gold = [normalize_tag(tag) for s in sentences for tag in s.columns["GOLD"]]
    known = [token in vocabulary for s in sentences for token in s.tokens]
    groups = [s.group for s in sentences for _ in s.tokens]
    predictions = {name: [normalize_tag(tag) for s in sentences for tag in s.columns[name]] for name in SYSTEMS}
    systems = {name: classification_metrics(gold, tags, known) for name, tags in predictions.items()}
    comparisons = {name: compare_predictions(gold, predictions[BASELINE], predictions[name]) for name in ENSEMBLES}
    oracle = oracle_metrics(gold, {name: predictions[name] for name in BASE_TAGGERS},
                            predictions[BASELINE], {name: predictions[name] for name in ENSEMBLES})
    bootstrap = cluster_bootstrap(gold, predictions, groups, n_resamples=args.bootstrap, seed=args.seed)
    rows = error_rows(sentences)
    _, news = read_columns(paths["wsj24"])
    news_gold = [normalize_tag(tag) for s in news for tag in s.columns["GOLD"]]
    wsj = {}
    for name in BASE_TAGGERS:
        tags = [normalize_tag(tag) for s in news for tag in s.columns[name]]
        if len(tags) != len(news_gold) or any(tag == "_" for tag in tags):
            raise ValueError("Incomplete saved WSJ 24 predictions")
        correct = sum(p == g for p, g in zip(tags, news_gold))
        accuracy = correct / len(news_gold)
        wsj[name] = {"tokens": len(tags), "correct": correct, "accuracy": accuracy,
                     "legal_minus_wsj_percentage_points": 100 * (systems[name]["overall"]["accuracy"] - accuracy)}
    result = {"evaluation": "saved_out_of_fold_development", "baseline": BASELINE,
              "sentences": len(sentences), "tokens": len(gold), "opinion_groups": len(set(groups)),
              "systems": systems, "comparisons": comparisons, "oracle": oracle, "bootstrap": bootstrap,
              "categories": category_summary(rows), "case_group_audit": case_group_audit(paths["manifest"], sentences),
              "wsj24": {"systems": wsj, "limit": "saved base predictions only; possible pretrained training overlap"},
              "provenance": {"sources": {key: {"path": str(path.relative_to(ROOT)), "sha256": hashes[key]}
                                         for key, path in paths.items()}, "validation": validation,
                             "generation_settings": {key: metadata[key] for key in ("forest", "feature_definition", "n_splits", "seed", "tie_rule", "tagger_order", "sklearn_version")}},
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
              "limitations": ["Development-selected baseline/comparisons; not final-test evidence",
                              "Known/unknown uses a shared exact-case WSJ02-21 reference, not each pretrained model's full training vocabulary",
                              "Opinion bootstrap conditions on saved predictions and omits retraining uncertainty; fold training portions overlap",
                              "Token-level McNemar p values are exploratory given opinion dependence and development selection",
                              "Heuristic category flags overlap and do not establish manually verified linguistic causes",
                              "No independent official-case verification, gold-label validation, or separate-rater agreement evidence"],
              "final_test_evaluated": False, "models_loaded_or_fitted": False,
              "annotation_agreement": {"status": "not_computable", "reason": "separate per-rater gold annotations are absent; no agreement value invented"}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (args.output_dir / "report.md").write_text(_report(result), encoding="utf-8")
    _csv(args.output_dir / "per_tag.csv", ["system", "tag", "precision", "recall", "f1", "support", "predicted"],
         ({"system": name, **row} for name in SYSTEMS for row in systems[name]["per_tag"]))
    _csv(args.output_dir / "confusion.csv", ["system", "gold", "predicted", "count"],
         ({"system": name, "gold": g, "predicted": p, "count": systems[name]["confusion"]["matrix"][i][j]}
          for name in SYSTEMS for i, g in enumerate(systems[name]["confusion"]["labels"])
          for j, p in enumerate(systems[name]["confusion"]["labels"])))
    _csv(args.output_dir / "errors.csv", ["system", "global_token_index", "sentence_token_index", "sentence_id", "opinion_id", "token", "context", "gold", "baseline", "candidate", "event", "categories"], rows)
    print(f"Evaluated {len(gold):,} saved development tokens; reports: {args.output_dir}")
    print("Final legal test unrun; no models loaded, fitted, tuned, or changed.")


if __name__ == "__main__":
    main()
