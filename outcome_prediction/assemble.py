"""Choose verified oral-argument text, with complete written-ruling fallback.

One output row remains one original case/document. All available verified argument
sessions and speakers stay together; no written text is mixed into an oral row.
Mixed-source outcome classification is retrospective, not forecasting evidence.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path
from typing import Callable

from .arguments import (ATTRIBUTION, LICENSE_URL, ArgumentValidationError,
                        CachedOyez, RetrievalError, extract_session, validate_case)


Fetch = Callable[[str], tuple[dict, dict]]


def text_digest(units: list[dict]) -> str:
    return hashlib.sha256("\n".join(unit["text"] for unit in units).encode("utf-8")).hexdigest()


def _base_row(outcome: dict) -> dict:
    return {key: outcome[key] for key in (
        "record_id", "case_group_id", "scdb_case_id", "target_name", "target_value", "label_status"
    )}


def _written_row(record: dict, outcome: dict, reason: str, audit: dict, sources: list[dict]) -> dict:
    units = [{"unit_id": item["sentence_id"], "text": item["text"],
              "speaker_id": None, "session_id": None} for item in record["sentences"]]
    source = {"kind": "original_written_ruling", "dataset_path": outcome["source"]["dataset_path"],
              "dataset_sha256": outcome["source"]["dataset_sha256"],
              "source_text_sha256": record["text_clean_sha256"],
              "source_record_id": record["record_id"]}
    return {**_base_row(outcome), "text_source": "written_ruling", "text_time": "postdecision",
            "source_reason": reason, "text_sha256": text_digest(units), "units": units,
            "sources": [source, *sources], "oral_argument_audit": audit}


def select_case_text(record: dict, outcome: dict, audit_record: dict | None, fetch: Fetch) -> dict:
    """Select text for one case; inject fetch for offline, independently checked fixtures."""
    checks = {"attempted": audit_record is not None, "speaker_scope": "all speakers; no inferred party sides"}
    sources = []
    if audit_record is None:
        return _written_row(record, outcome, "no_audited_oral_argument_candidate", checks, sources)
    checks["prior_audit_date_flags"] = audit_record.get("date_flags", [])
    try:
        case, provenance = fetch(audit_record["oyez_case_url"])
        sources.append({"kind": "oyez_case_metadata", **provenance})
        argument_dates, verified = validate_case(case, outcome)
        checks.update(verified)
        links = case.get("oral_argument_audio") or []
        checks["listed_sessions"] = len(links)
        missing = []
        units = []
        session_dates = set()
        available_sessions = []
        for link in links:
            session_id = f"oyez-{link['id']}"
            try:
                media, provenance = fetch(link["href"])
            except RetrievalError as exc:
                missing.append({"session_id": session_id, "reason": f"retrieval_failed: {exc}"})
                continue
            sources.append({"kind": "oyez_oral_argument_media", **provenance})
            session_units, raw_date = extract_session(media, session_id)
            if date.fromisoformat(raw_date) not in argument_dates:
                raise ArgumentValidationError("session_title_date_mismatch")
            if not session_units:
                missing.append({"session_id": session_id, "reason": "empty_or_missing_transcript"})
                continue
            units.extend(session_units)
            session_dates.add(raw_date)
            available_sessions.append(session_id)
        checks["available_text_sessions"] = available_sessions
        checks["missing_text_sessions"] = missing
        checks["partial_session_coverage"] = bool(missing) or session_dates != {
            value.isoformat() for value in argument_dates
        }
        if not units:
            return _written_row(record, outcome, "no_verified_nonempty_oral_transcript", checks, sources)
        return {**_base_row(outcome), "text_source": "oral_argument", "text_time": "predecision",
                "source_reason": "verified_available_oral_argument_text",
                "text_sha256": text_digest(units), "units": units, "sources": sources,
                "oral_argument_audit": checks}
    except ArgumentValidationError as exc:
        checks["validation_failure"] = str(exc)
        return _written_row(record, outcome, f"oral_argument_validation_failed: {exc}", checks, sources)
    except RetrievalError as exc:
        checks["retrieval_failure"] = str(exc)
        return _written_row(record, outcome, f"oral_argument_retrieval_failed: {exc}", checks, sources)


def _read_jsonl(blob: bytes) -> list[dict]:
    return [json.loads(line) for line in blob.decode("utf-8").splitlines() if line.strip()]


def build(source: Path, outcomes: Path, audit: Path, output_dir: Path,
          offline: bool = False, timeout: float = 20) -> dict:
    """Check source/label alignment, then assemble the bounded audited cases."""
    source = source.resolve()
    source_blob = source.read_bytes()
    source_hash = hashlib.sha256(source_blob).hexdigest()
    outcome_blob = outcomes.read_bytes()
    audit_blob = audit.read_bytes()
    records, labels = _read_jsonl(source_blob), _read_jsonl(outcome_blob)
    if [row["record_id"] for row in records] != [row["record_id"] for row in labels]:
        raise ValueError("Source/outcome record IDs or ordering differ")
    for record, label in zip(records, labels):
        if (label["source"]["dataset_sha256"] != source_hash or
                Path(label["source"]["dataset_path"]).resolve() != source or
                label["source_text_sha256"] != record["text_clean_sha256"] or
                hashlib.sha256(record["text_clean"].encode("utf-8")).hexdigest() != record["text_clean_sha256"] or
                label["case_group_id"] != record["case_group_id"]):
            raise ValueError("Source/outcome hash or grouping mismatch")
    lookup = {row["record_id"]: row for row in json.loads(audit_blob)["records"]}
    if not set(lookup).issubset({row["record_id"] for row in records}):
        raise ValueError("Oral-argument audit contains cases outside the source corpus")
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = CachedOyez(output_dir / "oyez_cache", offline=offline, timeout=timeout)
    rows = []
    for record, label in zip(records, labels):
        row = select_case_text(record, label, lookup.get(record["record_id"]), cache.get)
        rows.append(row)
        if record["record_id"] in lookup:
            print(f"{record['record_id']}: {row['text_source']} ({row['source_reason']})", flush=True)
    usable = [row for row in rows if row["label_status"] == "usable"]
    summary = {
        "documents": len(rows),
        "usable_labels": len(usable),
        "audited_oral_argument_candidates": len(lookup),
        "text_source_counts": dict(sorted(Counter(row["text_source"] for row in rows).items())),
        "usable_labels_by_text_source": {
            kind: {"cases": sum(row["text_source"] == kind for row in usable),
                   "target_0": sum(row["text_source"] == kind and row["target_value"] == 0 for row in usable),
                   "target_1": sum(row["text_source"] == kind and row["target_value"] == 1 for row in usable)}
            for kind in ("oral_argument", "written_ruling")
        },
        "oral_argument_units": sum(len(row["units"]) for row in rows if row["text_source"] == "oral_argument"),
        "partial_oral_argument_case_ids": [row["record_id"] for row in rows
                                          if row["text_source"] == "oral_argument" and
                                          row["oral_argument_audit"]["partial_session_coverage"]],
        "fallback_reasons": dict(sorted(Counter(row["source_reason"] for row in rows
                                                if row["text_source"] == "written_ruling").items())),
        "case_source_decisions": {row["record_id"]: {"text_source": row["text_source"],
                                                       "source_reason": row["source_reason"],
                                                       "oral_argument_audit": row["oral_argument_audit"]}
                                  for row in rows if row["record_id"] in lookup},
        "source_hashes": {"original_dataset": source_hash,
                          "outcomes": hashlib.sha256(outcome_blob).hexdigest(),
                          "oral_argument_audit": hashlib.sha256(audit_blob).hexdigest()},
        "text_hash_definition": "SHA256 of UTF-8 newline-joined unit texts, without a trailing newline",
        "speaker_scope": "All speakers in available verified oral-argument turns; no inferred advocate sides",
        "interpretation": "Mixed-text retrospective outcome classification; not pre-decision forecasting performance",
        "limitations": [
            "Written-ruling fallback occurs after the decision and can explicitly reveal the outcome.",
            "Available oral transcripts may omit sessions or inaudible speech; partial coverage is recorded.",
            "Exact citation/date agreement does not resolve all consolidated-case or speaker-role ambiguity.",
            "Outcomes and metadata are labels/audit information, not POS feature inputs.",
        ],
        "model_trained": False,
        "final_pos_test_evaluated": False,
    }
    manifest = {
        "attribution": ATTRIBUTION,
        "license_url": LICENSE_URL,
        "scope": "Only the existing audited case URLs and linked oral-argument media; no corpus expansion",
        "responses": [cache.entries[url] for url in sorted(cache.entries)],
        "retrieval_failures": [{"record_id": row["record_id"], "reason": row["oral_argument_audit"]["retrieval_failure"]}
                               for row in rows if "retrieval_failure" in row["oral_argument_audit"]],
    }
    (output_dir / "case_texts.jsonl").write_text("".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows
    ), encoding="utf-8")
    for name, payload in (("text_coverage.json", summary), ("retrieval_manifest.json", manifest)):
        (output_dir / name).write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                                 indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--outcomes", type=Path, default=Path("data/outcomes/ruling_outcomes.jsonl"))
    parser.add_argument("--audit", type=Path, default=Path("docs/outcomes/oral-candidates.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/outcomes"))
    parser.add_argument("--offline", action="store_true", help="Use only cached JSON; never contact Oyez")
    parser.add_argument("--timeout", type=float, default=20, help="Seconds per HTTP request")
    args = parser.parse_args(argv)
    result = build(args.source, args.outcomes, args.audit, args.output_dir, args.offline, args.timeout)
    print(f"Assembled {result['documents']} rows, {result['usable_labels']} usable labels: {result['text_source_counts']}")


if __name__ == "__main__":
    main()
