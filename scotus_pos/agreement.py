"""Inter-annotator agreement on the 50 shared sentences (pairwise Cohen's kappa).

    python -m scotus_pos.agreement                       # report kappa -> results/annotation_agreement.csv
    python -m scotus_pos.agreement --write-adjudication  # also start annotation/adjudicated_agreement.tsv

Input: data/gold/annotation/agreement/<annotator>.tsv, the independent, PRE-
adjudication copies of the 50 agreement sentences written by sample_gold
(one per annotator: A1, A2, A3). These files are not in the repository yet; ask
the annotators for them and place them there unchanged.

Agreement is computed only from those independent files, never from the merged
gold set. For each pair of annotators: tokens both tagged (normalize_tag applied),
raw agreement and Cohen's kappa. The mean pairwise kappa is also reported.

--write-adjudication writes data/gold/annotation/adjudicated_agreement.tsv (the input
build_gold expects): a token's tag where all annotators agree, "?" where they
disagree, for a person to resolve. It never overwrites an existing file.
"""

from __future__ import annotations

import argparse
import csv
import sys
from itertools import combinations
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

from .ensemble import RESULTS_DIR
from .io import MISSING, Sentence, read_columns, write_columns
from .paths import GOLD_DIR
from .tagset import normalize_tag

AGREEMENT_DIR = GOLD_DIR / "annotation" / "agreement"
ADJUDICATED = GOLD_DIR / "annotation" / "adjudicated_agreement.tsv"
UNRESOLVED = "?"


def load_annotations(directory: Path) -> dict[str, list[Sentence]]:
    files = sorted(directory.glob("*.tsv")) if directory.exists() else []
    return {f.stem: read_columns(f)[1] for f in files}


def pairwise_kappa(ann: dict[str, list[Sentence]]) -> list[dict]:
    names = sorted(ann)
    ref = [(s.sent_id, s.tokens) for s in ann[names[0]]]
    for name in names[1:]:
        if [(s.sent_id, s.tokens) for s in ann[name]] != ref:
            raise ValueError(f"{name}: sentences or tokens differ from {names[0]}")
    tags = {n: [normalize_tag(t) for s in ann[n] for t in s.columns["GOLD"]] for n in names}
    rows = []
    for a, b in combinations(names, 2):
        idx = [i for i in range(len(tags[a])) if tags[a][i] not in (MISSING, UNRESOLVED)
               and tags[b][i] not in (MISSING, UNRESOLVED)]
        x, y = [tags[a][i] for i in idx], [tags[b][i] for i in idx]
        rows.append({"annotator_a": a, "annotator_b": b, "n_tokens": len(idx),
                     "raw_agreement": sum(p == q for p, q in zip(x, y)) / len(idx) if idx else None,
                     "cohen_kappa": float(cohen_kappa_score(x, y)) if idx else None})
    return rows


def adjudication_sheet(ann: dict[str, list[Sentence]]) -> list[Sentence]:
    names = sorted(ann)
    out = []
    for k, s in enumerate(ann[names[0]]):
        col = []
        for i in range(len(s)):
            tags = {normalize_tag(ann[n][k].columns["GOLD"][i]) for n in names}
            col.append(tags.pop() if len(tags) == 1 and MISSING not in tags else UNRESOLVED)
        out.append(Sentence(s.sent_id, list(s.tokens), {"GOLD": col}, dict(s.meta)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=AGREEMENT_DIR)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "annotation_agreement.csv")
    ap.add_argument("--write-adjudication", action="store_true")
    args = ap.parse_args()

    ann = load_annotations(args.dir)
    if len(ann) < 2:
        print(f"NOT AVAILABLE: found {len(ann)} independent annotation file(s) in {args.dir}.\n"
              "Inter-annotator agreement cannot be computed from the merged gold set.\n"
              "To compute it: get each annotator's pre-adjudication agreement/<name>.tsv (A1, A2, A3),\n"
              f"place them in {args.dir}, and rerun this command.")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("status\nnot available: independent annotation files missing\n")
        sys.exit(0)

    rows = pairwise_kappa(ann)
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("| Pair | Tokens | Raw agreement | Cohen's kappa |\n|---|---:|---:|---:|")
    for r in rows:
        print(f"| {r['annotator_a']}–{r['annotator_b']} | {r['n_tokens']} | {r['raw_agreement']:.3f} | "
              f"{r['cohen_kappa']:.3f} |")
    ks = [r["cohen_kappa"] for r in rows if r["cohen_kappa"] is not None]
    if ks:
        print(f"\nMean pairwise kappa: {sum(ks) / len(ks):.3f}")

    if args.write_adjudication:
        if ADJUDICATED.exists():
            sys.exit(f"{ADJUDICATED} already exists; not overwriting")
        write_columns(ADJUDICATED, adjudication_sheet(ann), ["GOLD"], meta_keys=("source", "text"))
        print(f"Wrote {ADJUDICATED} ('?' marks disagreements to resolve)")


if __name__ == "__main__":
    main()
