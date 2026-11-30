"""Step 0 checks on a tagged file before any ensemble work.

    python -m scotus_pos.validate              # checks data/tagged/dev.tsv

Checks, for every token row:
  * the raw line has exactly one cell per header column (nine for dev.tsv);
  * no gold tag or tagger prediction is missing ("_" or empty);
  * every tag is a Penn Treebank tag after normalize_tag;
and, for the file as a whole:
  * tokens and gold tags match data/gold/{split}.tsv sentence by sentence;
  * sentence IDs, record IDs and token counts match data/gold/manifest.jsonl,
    and every sentence has a case_group_id.

Read-only: nothing is written. Exits with status 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .io import MISSING, read_columns
from .paths import GOLD_DIR, TAGGED_DIR
from .tagset import PTB_TAGS, normalize_tag

MANIFEST = GOLD_DIR / "manifest.jsonl"


def load_manifest(path: Path = MANIFEST) -> dict[str, dict]:
    """sentence_id -> manifest record."""
    records = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                records[r["sentence_id"]] = r
    return records


def check_raw_rows(path: Path) -> list[str]:
    """Every non-comment, non-blank line must have exactly as many cells as the header."""
    problems = []
    ncol = None
    with path.open(encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.rstrip("\n").rstrip("\r")
            if line.startswith("# columns = "):
                ncol = len(line[len("# columns = "):].split("\t"))
                continue
            if not line.strip() or (line.startswith("# ") and "\t" not in line):
                continue
            n = len(line.split("\t"))
            if ncol is not None and n != ncol:
                problems.append(f"line {lineno}: {n} cells, expected {ncol}")
    if ncol is None:
        problems.append("no '# columns =' header")
    return problems


def validate(split: str = "dev") -> list[str]:
    tagged_path = TAGGED_DIR / f"{split}.tsv"
    problems = check_raw_rows(tagged_path)

    columns, sents = read_columns(tagged_path)
    _, gold_sents = read_columns(GOLD_DIR / f"{split}.tsv")
    manifest = load_manifest()

    for s in sents:
        for col in columns:
            for i, tag in enumerate(s.columns[col]):
                if tag == MISSING:
                    problems.append(f"{s.sent_id} token {i} ({s.tokens[i]!r}): missing {col}")
                elif normalize_tag(tag) not in PTB_TAGS:
                    problems.append(f"{s.sent_id} token {i}: {col} tag {tag!r} is not a PTB tag")

    if [s.sent_id for s in sents] != [g.sent_id for g in gold_sents]:
        problems.append("sentence IDs/order differ from the gold file")
    for s, g in zip(sents, gold_sents):
        if s.tokens != g.tokens:
            problems.append(f"{s.sent_id}: tokens differ from gold file")
        if s.columns["GOLD"] != g.columns["GOLD"]:
            problems.append(f"{s.sent_id}: GOLD column differs from gold file")

    expected = {sid for sid, r in manifest.items() if r["split"] == split}
    found = {s.sent_id for s in sents}
    if expected != found:
        problems.append(f"manifest/{split} mismatch: {len(expected - found)} missing, "
                        f"{len(found - expected)} extra sentence IDs")
    for s in sents:
        r = manifest.get(s.sent_id)
        if r is None:
            continue
        if r["n_tokens"] != len(s):
            problems.append(f"{s.sent_id}: {len(s)} tokens, manifest says {r['n_tokens']}")
        if r["record_id"] != s.group:
            problems.append(f"{s.sent_id}: opinion {s.group}, manifest says {r['record_id']}")
        if not r.get("case_group_id"):
            problems.append(f"{s.sent_id}: no case_group_id in manifest")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    args = ap.parse_args()
    columns, sents = read_columns(TAGGED_DIR / f"{args.split}.tsv")
    problems = validate(args.split)
    print(f"{args.split}.tsv: {len(sents)} sentences, {sum(map(len, sents)):,} tokens, "
          f"columns {['TOKEN', *columns]}")
    if problems:
        print(f"{len(problems)} problem(s):")
        for p in problems[:50]:
            print("  " + p)
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
