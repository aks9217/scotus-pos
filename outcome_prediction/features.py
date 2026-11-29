"""Build only the specified seven-by-45 POS proportions for each usable case."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import json
from math import isclose

from .runtime import ROOT
from .tag_cases import TAGGERS, PTB_TAGS, content_hash, load_tagged_case, read_jsonl, validate_tagged, write_jsonl

TAGS = sorted(PTB_TAGS)
FEATURE_NAMES = [f"{tagger}:{tag}" for tagger in TAGGERS for tag in TAGS]


def feature_schema() -> dict:
    schema = {"schema_version": "1.0", "feature_names": FEATURE_NAMES,
              "taggers": list(TAGGERS), "tags": TAGS, "dimension": len(FEATURE_NAMES),
              "definition": "per tagger, normalized POS tag count divided by all pooled case tokens",
              "excluded_from_X": "all case/justice/source identities, labels, text timing, dates, outcomes, raw lengths and metadata"}
    return {**schema, "schema_sha256": content_hash(schema)}


def case_features(tokenized: dict, tagged: dict[str, dict]) -> dict:
    if set(tagged) != set(TAGGERS):
        raise ValueError("All seven taggers are required; no substitute or partial feature vector")
    total = sum(len(s["tokens"]) for s in tokenized["sentences"])
    if not total:
        raise ValueError("Cannot compute case POS proportions without tokens")
    counts, x = {}, []
    hashes = {}
    for name in TAGGERS:
        payload = tagged[name]
        validate_tagged(payload, tokenized, name)
        pooled = Counter(tag for sentence in payload["sentences"] for tag in sentence["normalized_tags"])
        if sum(pooled.values()) != total:
            raise ValueError("Tagger token count differs from shared tokenization")
        counts[name] = {tag: pooled[tag] for tag in TAGS}
        block = [pooled[tag] / total for tag in TAGS]
        if not isclose(sum(block), 1.0, abs_tol=1e-12):
            raise ValueError("POS proportion block must sum to one")
        x.extend(block)
        hashes[name] = payload["artifact_sha256"]
    metadata = {key: tokenized[key] for key in (
        "record_id", "case_group_id", "scdb_case_id", "target_name", "target_value", "label_status",
        "text_source", "text_time", "text_sha256", "tokenization_sha256")}
    return {**metadata, "X": x, "tag_counts": counts, "token_count": total,
            "tagged_artifact_sha256": hashes, "feature_schema_sha256": feature_schema()["schema_sha256"]}


def build_features(tokenized_path: str | Path, tagged_dir: str | Path,
                   output_path: str | Path, schema_path: str | Path) -> list[dict]:
    tagged_dir = Path(tagged_dir)
    rows = []
    for case in read_jsonl(tokenized_path):
        tagged = {name: load_tagged_case(tagged_dir / name / f"{case['record_id']}.json", case, name)
                  for name in TAGGERS}
        rows.append(case_features(case, tagged))
    write_jsonl(output_path, rows)
    Path(schema_path).parent.mkdir(parents=True, exist_ok=True)
    Path(schema_path).write_text(json.dumps(feature_schema(), sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return rows


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenized", type=Path, default=ROOT / "data/outcomes/tokenized_cases.jsonl")
    parser.add_argument("--tagged-dir", type=Path, default=ROOT / "data/outcomes/tagged")
    parser.add_argument("--output", type=Path, default=ROOT / "data/outcomes/features.jsonl")
    parser.add_argument("--schema", type=Path, default=ROOT / "data/outcomes/feature_schema.json")
    args = parser.parse_args(argv)
    rows = build_features(args.tokenized, args.tagged_dir, args.output, args.schema)
    print(f"Wrote {len(rows)} complete 315-feature case vectors; no metadata was added to X.")


if __name__ == "__main__":
    main()
