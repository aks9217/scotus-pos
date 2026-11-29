"""Tokenize usable case text and run the seven unchanged POS taggers separately."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from .runtime import ROOT, POS_ROOT, configure_runtime

CLONE = POS_ROOT
if str(CLONE) not in sys.path:
    sys.path.insert(0, str(CLONE))
from scotus_pos.tagset import PTB_TAGS, normalize_tag

TAGGERS = ("NLTK", "STANFORD", "SPACY_SM", "SPACY_TRF", "FLAIR", "STANZA", "HMM")
TAGGER_LIBRARIES = {"NLTK": ("nltk",), "STANFORD": ("jdk4py",),
                    "SPACY_SM": ("spacy", "en-core-web-sm"),
                    "SPACY_TRF": ("spacy", "en-core-web-trf", "spacy-transformers", "spacy-curated-transformers"),
                    "FLAIR": ("flair", "torch", "transformers"),
                    "STANZA": ("stanza", "torch"), "HMM": ()}
TOKENIZER = {"sentence": "NLTK English Punkt", "token": "TreebankWordTokenizer.span_tokenize",
             "unit_boundaries": "never join separate speaking turns/text units",
             "offsets": "Unicode character offsets within the original unit; end-exclusive"}


def content_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def library_versions(tagger_name: str) -> dict:
    versions = {}
    for name in TAGGER_LIBRARIES[tagger_name]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def tagger_code_sha256() -> str:
    paths = [CLONE / "scotus_pos/taggers.py", CLONE / "scotus_pos/tagset.py"]
    return content_hash({str(path.relative_to(CLONE)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
                            for row in rows), encoding="utf-8")


def tokenize_case(case: dict, sentence_tokenizer=None) -> dict:
    """Preserve every text-unit boundary; optional span tokenizer supports fixtures."""
    joined = "\n".join(unit["text"] for unit in case["units"])
    if hashlib.sha256(joined.encode("utf-8")).hexdigest() != case["text_sha256"]:
        raise ValueError(f"{case['record_id']}: selected text hash mismatch")
    if sentence_tokenizer is None:
        configure_runtime()
    from nltk.tokenize import PunktTokenizer, TreebankWordTokenizer

    sentence_tokenizer = sentence_tokenizer or PunktTokenizer("english")
    tokenizer = TreebankWordTokenizer()
    sentences = []
    for unit in case["units"]:
        for number, (start, end) in enumerate(sentence_tokenizer.span_tokenize(unit["text"])):
            text = unit["text"][start:end]
            spans = list(tokenizer.span_tokenize(text))
            if not spans:
                continue
            sentences.append({"sentence_id": f"{case['record_id']}:{unit['unit_id']}:s{number:05d}",
                              "unit_id": unit["unit_id"], "speaker_id": unit.get("speaker_id"),
                              "session_id": unit.get("session_id"), "text": text,
                              "unit_start": start, "unit_end": end,
                              "tokens": [text[a:b] for a, b in spans],
                              "token_spans": [[start + a, start + b] for a, b in spans]})
    if not sentences:
        raise ValueError(f"{case['record_id']}: no tokenizable text")
    metadata = {key: value for key, value in case.items() if key != "units"}
    tokenizer_info = {**TOKENIZER, "nltk_version": importlib.metadata.version("nltk")}
    return {**metadata, "tokenizer": tokenizer_info, "sentences": sentences,
            "tokenization_sha256": content_hash({"tokenizer": tokenizer_info, "sentences": sentences})}


def prepare_cases(input_path: str | Path, output_path: str | Path) -> list[dict]:
    """Exclude unusable labels before any tokenization or model work."""
    cases = [row for row in read_jsonl(input_path)
             if row.get("label_status") == "usable" and row.get("target_value") in (0, 1)]
    if not cases:
        raise ValueError("No usable binary outcome labels")
    rows = [tokenize_case(case) for case in cases]
    write_jsonl(output_path, rows)
    return rows


def validate_tagged(payload: dict, tokenized: dict, tagger_name: str) -> None:
    body = {key: value for key, value in payload.items() if key != "artifact_sha256"}
    if payload.get("artifact_sha256") != content_hash(body):
        raise ValueError("Tagged output content hash mismatch")
    for key in ("record_id", "text_sha256", "tokenization_sha256"):
        if payload.get(key) != tokenized.get(key):
            raise ValueError(f"Tagged output source mismatch: {key}")
    if payload.get("tagger") != tagger_name or tagger_name not in TAGGERS:
        raise ValueError("Tagged output uses an unexpected tagger")
    if payload.get("library_versions") != library_versions(tagger_name) or payload.get("tagger_code_sha256") != tagger_code_sha256():
        raise ValueError("Tagged output runtime/code fingerprint changed")
    saved, original = payload.get("sentences", []), tokenized["sentences"]
    if len(saved) != len(original):
        raise ValueError("Tagged output sentence alignment mismatch")
    for src, tagged in zip(original, saved):
        for key in ("sentence_id", "unit_id", "tokens"):
            if tagged.get(key) != src[key]:
                raise ValueError(f"Tagged output token alignment mismatch: {key}")
        raw, normalized = tagged.get("raw_tags", []), tagged.get("normalized_tags", [])
        if len(raw) != len(src["tokens"]) or len(normalized) != len(src["tokens"]):
            raise ValueError("Incomplete token-aligned tag output")
        if [normalize_tag(tag) for tag in raw] != normalized or any(tag not in PTB_TAGS for tag in normalized):
            raise ValueError("Invalid or inconsistent normalized POS tags")


def tag_case(tokenized: dict, tagger, *, batch_size: int = 32) -> dict:
    if tagger.name not in TAGGERS or batch_size < 1:
        raise ValueError("Known tagger and positive sentence batch size required")
    sentences = tokenized["sentences"]
    outputs = []
    for start in range(0, len(sentences), batch_size):
        batch = sentences[start:start + batch_size]
        predictions = tagger.tag_sents([sentence["tokens"] for sentence in batch])
        if len(predictions) != len(batch):
            raise ValueError("Tagger changed the number of sentences")
        for sentence, raw in zip(batch, predictions):
            normalized = [normalize_tag(tag) for tag in raw]
            if len(raw) != len(sentence["tokens"]) or any(tag not in PTB_TAGS for tag in normalized):
                raise ValueError(f"{tagger.name}: missing, invalid, or misaligned POS tag")
            outputs.append({"sentence_id": sentence["sentence_id"], "unit_id": sentence["unit_id"],
                            "tokens": sentence["tokens"], "raw_tags": list(raw),
                            "normalized_tags": normalized})
    body = {"schema_version": "1.0", "record_id": tokenized["record_id"],
            "text_sha256": tokenized["text_sha256"],
            "tokenization_sha256": tokenized["tokenization_sha256"],
            "tagger": tagger.name, "tagger_model": tagger.model,
            "sentence_batch_size": batch_size,
            "library_versions": library_versions(tagger.name),
            "tagger_code_sha256": tagger_code_sha256(), "sentences": outputs}
    payload = {**body, "artifact_sha256": content_hash(body)}
    validate_tagged(payload, tokenized, tagger.name)
    return payload


def load_tagged_case(path: str | Path, tokenized: dict, tagger_name: str) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_tagged(payload, tokenized, tagger_name)
    return payload


def run_worker(tagger_name: str, tokenized_path: Path, tagged_dir: Path, *, batch_size=32) -> None:
    configure_runtime()
    from scotus_pos.taggers import load_tagger

    tagger = None
    for case in read_jsonl(tokenized_path):
        output = tagged_dir / tagger_name / f"{case['record_id']}.json"
        if output.exists():
            load_tagged_case(output, case, tagger_name)
            print(f"{tagger_name} {case['record_id']}: verified cached output", flush=True)
            continue
        if tagger is None:
            tagger = load_tagger(tagger_name)
        payload = tag_case(case, tagger, batch_size=batch_size)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(output)
        print(f"{tagger_name} {case['record_id']}: wrote complete output", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/outcomes/case_texts.jsonl")
    parser.add_argument("--tokenized", type=Path, default=ROOT / "data/outcomes/tokenized_cases.jsonl")
    parser.add_argument("--tagged-dir", type=Path, default=ROOT / "data/outcomes/tagged")
    parser.add_argument("--taggers", nargs="+", choices=TAGGERS, default=list(TAGGERS))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--tokenize-only", action="store_true")
    parser.add_argument("--worker", choices=TAGGERS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        run_worker(args.worker, args.tokenized, args.tagged_dir, batch_size=args.batch_size)
        return
    rows = prepare_cases(args.input, args.tokenized)
    print(f"Prepared {len(rows)} usable cases; unusable labels were excluded before tagging.", flush=True)
    if not args.tokenize_only:
        for name in args.taggers:
            subprocess.run([sys.executable, "-m", "outcome_prediction.tag_cases", "--worker", name,
                            "--tokenized", str(args.tokenized), "--tagged-dir", str(args.tagged_dir),
                            "--batch-size", str(args.batch_size)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
