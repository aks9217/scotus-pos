"""Derive explicit SCDB outcome labels without modifying the source corpus.

Run from the project root:
    python3 -m outcome_prediction.enrich --source SOURCE.jsonl --output-dir data/outcomes

This command is offline. It does not retrieve transcripts or train a model.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


CODEBOOK_URL = "https://scdb.la.psu.edu/online-codebook/winning-party/"
TARGET_NAME = "petitioner_favorable"
DEFENDANT_REASON = (
    "The source does not verify which Supreme Court side was the original trial "
    "defendant; no defendant outcome is inferred."
)


def outcome_label(match_status: str, raw_code: str | None) -> tuple[int | None, str, str]:
    """Require both an existing date-checked join and a binary SCDB code."""
    if match_status == "exact_citation_needs_date_review":
        return None, "needs_date_review", "The citation matches, but the decision date still needs review."
    if match_status == "unmatched":
        return None, "unmatched_case", "No SCDB case was joined to this source document."
    if match_status == "ambiguous_citation":
        return None, "ambiguous_case", "The citation has multiple candidate SCDB cases."
    if match_status != "exact_citation_date":
        raise ValueError(f"Unsupported source match status: {match_status!r}")
    if raw_code == "1":
        return 1, "usable", "SCDB records a favorable petitioner outcome, including partial favor."
    if raw_code == "0":
        return 0, "usable", "SCDB records no apparent favorable petitioner outcome."
    if raw_code == "2":
        return None, "unclear_outcome", "SCDB marks the winning party as unclear."
    return None, "missing_outcome", "No supported binary winning-party code is available."


def enrich_record(record: dict, dataset_path: str, dataset_sha256: str) -> dict:
    """Produce one label/provenance row; ruling text is deliberately not copied."""
    scdb = record["scdb"]
    raw = scdb.get("raw_case") or {}
    match_status = scdb["match_status"]
    target, status, reason = outcome_label(match_status, raw.get("partyWinning"))
    term = raw.get("term")
    return {
        "schema_version": "1.0",
        "record_id": record["record_id"],
        "case_group_id": record["case_group_id"],
        "source_text_sha256": record["text_clean_sha256"],
        "scdb_case_id": raw.get("caseId"),
        "case_name": raw.get("caseName"),
        "us_citation": raw.get("usCite") or record["metadata"]["us_citation"]["value"],
        "docket": raw.get("docket"),
        "term": term,
        "date_argument_raw": raw.get("dateArgument"),
        "date_reargument_raw": raw.get("dateRearg"),
        "date_decision_raw": raw.get("dateDecision"),
        "match_status": match_status,
        "party_winning_raw": raw.get("partyWinning"),
        "vote_unclear_raw": raw.get("voteUnclear"),
        "split_vote_raw": raw.get("splitVote"),
        "target_name": TARGET_NAME,
        "target_value": target,
        "label_status": status,
        "label_reason": reason,
        "oral_argument_era_candidate": status == "usable" and term is not None and int(term) >= 1955,
        "original_trial_defendant_side": None,
        "original_trial_defendant_outcome": None,
        "original_trial_defendant_reason": DEFENDANT_REASON,
        "forecasting_input_allowed": False,
        "source": {
            "dataset_path": dataset_path,
            "dataset_sha256": dataset_sha256,
            "scdb_source": scdb.get("source"),
            "scdb_match_keys": scdb.get("match_keys"),
            "scdb_candidate_case_ids": scdb.get("candidate_case_ids"),
            "codebook_url": CODEBOOK_URL,
            "extraction_method": "Existing SCDB raw_case.partyWinning; date-checked joins only for usable targets",
        },
    }


def coverage(rows: list[dict], dataset_path: str, dataset_sha256: str) -> dict:
    """Count observed labels separately from unverified transcript coverage."""
    usable = [row for row in rows if row["label_status"] == "usable"]
    modern = [row for row in rows if row["oral_argument_era_candidate"]]
    return {
        "schema_version": "1.0",
        "documents": len(rows),
        "label_status_counts": dict(sorted(Counter(row["label_status"] for row in rows).items())),
        "match_status_counts": dict(sorted(Counter(row["match_status"] for row in rows).items())),
        "raw_winning_party_counts": dict(sorted(Counter(
            row["party_winning_raw"] if row["party_winning_raw"] is not None else "missing"
            for row in rows
        ).items())),
        "usable_labels": len(usable),
        "usable_target_counts": {"0": sum(row["target_value"] == 0 for row in usable),
                                 "1": sum(row["target_value"] == 1 for row in usable)},
        "modern_usable_candidates": len(modern),
        "modern_usable_target_counts": {"0": sum(row["target_value"] == 0 for row in modern),
                                        "1": sum(row["target_value"] == 1 for row in modern)},
        "modern_candidate_minimum_term": 1955,
        "modern_candidate_record_ids": [row["record_id"] for row in modern],
        "original_trial_defendant_roles_verified": 0,
        "transcript_availability_checked_by_this_command": False,
        "model_trained_by_this_command": False,
        "target_name": TARGET_NAME,
        "target_definition": {
            "1": "Petitioner received a favorable outcome, including partial favor.",
            "0": "No favorable petitioner outcome is apparent; not proof of complete respondent victory.",
            "null": "No usable label under the documented match and code rules.",
        },
        "source": {"dataset_path": dataset_path, "dataset_sha256": dataset_sha256,
                   "codebook_url": CODEBOOK_URL},
        "limitations": [
            "Labels are inherited from existing SCDB joins, not a new manual review of rulings.",
            "A usable outcome label does not establish available pre-decision transcript text or verified speaker sides.",
            "Modern candidates are era-based lookup candidates, not forecasting-ready cases.",
            "Written rulings may support retrospective classification, not pre-decision forecasting; outcome metadata must remain outside features.",
            "No original-trial defendant identity, side or outcome is established.",
        ],
    }


def build(source: Path, output_dir: Path) -> dict:
    """Write a deterministic JSONL sidecar and summary from one source snapshot."""
    source = source.resolve()
    source_bytes = source.read_bytes()
    digest = hashlib.sha256(source_bytes).hexdigest()
    records = [json.loads(line) for line in source_bytes.decode("utf-8").splitlines() if line.strip()]
    rows = [enrich_record(record, str(source), digest) for record in records]
    summary = coverage(rows, str(source), digest)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ruling_outcomes.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    (output_dir / "coverage.json").write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, type=Path, help="Existing opinions_deduplicated.jsonl; read-only")
    parser.add_argument("--output-dir", type=Path, default=Path("data/outcomes"))
    args = parser.parse_args(argv)
    summary = build(args.source, args.output_dir)
    print(f"Wrote {summary['documents']} outcome rows; {summary['usable_labels']} usable labels.")
    print(f"{summary['modern_usable_candidates']} transcript-era candidates; no transcripts retrieved or model trained.")


if __name__ == "__main__":
    main()
