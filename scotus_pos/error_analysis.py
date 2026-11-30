"""Dev-only error analysis by legal token category.

    python -m scotus_pos.error_analysis     # after ensemble, meta_classifier

Reads results/dev_predictions.tsv (out-of-fold ensemble predictions) and never
touches the test set.

Each token gets automatic CANDIDATE flags from transparent rules below. The flags
are heuristics, not verified labels: they over- and under-flag, and a person must
confirm them. Categories:

  case_name     "v." itself, or a capitalized, non-sentence-initial token within
                6 tokens of a "v." in the same sentence, or gold NNP/NNPS
  latin         token (lowercased, edge punctuation stripped) in LATIN_TERMS, or gold FW
  citation      contains a digit, is a reporter/citation symbol in CITATION_TOKENS,
                or looks like an abbreviation ("Wall.", "F.2d") next to a token with a digit
  noun_verb     gold is a noun tag and some tagger/ensemble predicted a verb tag, or
                gold is a verb tag and some prediction is a noun tag
  archaic       token in ARCHAIC_TERMS, a there-/here-/where- compound ("therefrom",
                "hereinafter"), or "said" after "the"/"such"/"said" or directly before a
                token some system tagged as a noun ("said lands", "said Roby");
                the opinion year (pre-1900) is a separate column, not a flag

Outputs (results/):
  error_analysis.csv          one row per token where the baseline or any ensemble is
                              wrong; context, all predictions, outcome vs baseline per
                              ensemble, flags, and EMPTY columns for manual review
                              (confirmed_category, reviewer, notes)
  error_review.csv            the same rows with only the reviewer's columns: token, context,
                              gold, best tagger, Random Forest, suggested_category (the flags
                              in words), ai_draft_category / ai_draft_note (an AI assistant's
                              draft from error_review_ai_draft.csv, NOT verified), and
                              confirmed_category / reviewer / notes for humans to fill in, and
                              assigned_to splitting the rows into three equal parts
  error_analysis_confirmed_summary.csv
                              written when error_review_confirmed.csv (the team's sign-off)
                              exists: errors and Random Forest fixes per CONFIRMED category
  error_analysis_summary.csv  per category: tokens flagged (denominator), errors per
                              system, corrections / new errors per ensemble, and tokens
                              all seven taggers get wrong
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from .ensemble import RESULTS_DIR, TAGGER_COLUMNS, load_table
from .evaluate import ENSEMBLES, best_tagger, dev_systems
from .paths import TAGGED_DIR
from .validate import load_manifest

CATEGORIES = ["case_name", "latin", "citation", "noun_verb", "archaic"]
NOUN = {"NN", "NNS", "NNP", "NNPS"}
VERB = {"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"}
WINDOW = 6

LATIN_TERMS = set("""
certiorari habeas corpus rem res judicata adjudicata facto jure per se amicus amici curiae curiam mandamus
supra infra id. id ibid. ibid e.g. i.e. etc. viz viz. &c. cf. cf et al. seq. ante post quo warranto nisi prius
sub judice sua sponte inter alia bona fide fides pro tanto ex parte rel. relatione quantum meruit nunc tunc lex
loci forum conveniens prima facie dicta dictum obiter stare decisis ultra vires ad hoc mens rea actus reus quasi
versus vs. vs ipso de novo res gestae sine qua non nolle prosequi nolo contendere scienter capias fieri facias
replevin assumpsit indebitatus coram nobis vobis alter ego subpoena duces tecum mutatis mutandis inter vivos
causa mortis pendente lite parens patriae qui tam non obstante veredicto a fortiori pari passu sui generis
""".split())

CITATION_TOKENS = set("""
U.S. U.S.C. S.Ct. S. Ct. L.Ed. L. Ed. Ed. F. F.2d F.3d F.Supp. Supp. Stat. Stat Wall. Wall How. Pet. Cranch
Wheat. Dall. Black Otto Wash. Cl. Cl.Ct. App. D.C. ed. p. pp. n. note §, § §§ art. Art. cl. ch. sec. Sec.
c. supra infra ante post id. Id. ibid. Ibid.
""".split())

ARCHAIC_TERMS = set("""
hath doth saith doeth thereof whereof hereof wherein whereby therein thereto hereto heretofore theretofore
hereinafter hereinbefore aforesaid unto whilst ye thee thou thy thine wherefore henceforth hitherto howsoever
whatsoever whosoever whomsoever thence hence whence albeit ere oft nay aught naught betwixt amongst amidst
""".split())

_COMPOUND = re.compile(r"^(there|here|where)(by|in|of|on|to|under|upon|from|after|for|with|at|unto|tofore|"
                       r"inafter|inbefore|withal)$")
_ABBREV = re.compile(r"^(?:[A-Z][A-Za-z]{0,5}\.)+(?:\d[a-z]{1,2})?$|^[A-Z]\.\d[a-z]{1,2}$")
_EDGE = re.compile(r"^[\W_]+|[\W_]+$")


def _norm(tok: str) -> str:
    low = tok.lower()
    return low if low in LATIN_TERMS or low in ARCHAIC_TERMS else _EDGE.sub("", low)


def flag_sentence(tokens: list[str], gold: list[str], preds: list[set[str]]) -> list[dict[str, bool]]:
    """Candidate category flags for each token of one sentence.

    preds[i] is the set of every tag any system proposed for token i."""
    v_pos = [i for i, t in enumerate(tokens) if t in ("v.", "vs.", "v")]
    flags = []
    for i, tok in enumerate(tokens):
        near_v = any(abs(i - j) <= WINDOW for j in v_pos)
        neighbours = tokens[max(0, i - 1):i] + tokens[i + 1:i + 2]
        prev = tokens[i - 1].lower() if i > 0 else ""
        f = {
            "case_name": tok in ("v.", "vs.") or gold[i] in ("NNP", "NNPS")
                         or (near_v and i > 0 and tok[:1].isupper()),
            "latin": _norm(tok) in LATIN_TERMS or tok.lower() in LATIN_TERMS or gold[i] == "FW",
            "citation": any(c.isdigit() for c in tok) or tok in CITATION_TOKENS
                        or (bool(_ABBREV.match(tok)) and any(any(c.isdigit() for c in n) for n in neighbours)),
            "noun_verb": (gold[i] in NOUN and bool(preds[i] & VERB)) or (gold[i] in VERB and bool(preds[i] & NOUN)),
            "archaic": _norm(tok) in ARCHAIC_TERMS or bool(_COMPOUND.match(_norm(tok)))
                       or (_norm(tok) == "said" and (prev in ("the", "such", "said")
                                                     or (i + 1 < len(tokens) and bool(preds[i + 1] & NOUN)))),
        }
        flags.append(f)
    return flags


def outcome(base: str, system: str, gold: str) -> str:
    if base == gold:
        return "correct" if system == gold else "new_error"
    if system == gold:
        return "correction"
    return "changed_error" if system != base else "same_error"


def _load_keyed(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        return {(d["sent_id"], str(d["token_index"])): d for d in csv.DictReader(fh)}


def write_confirmed_summary(rows: list[dict], confirmed: dict, baseline: str, path: Path) -> list[list]:
    """Per human-confirmed category, over the reviewed error rows: errors per system and the
    Random Forest's corrections / new errors against the baseline. A row with two categories
    ("citation; latin") counts in both."""
    by_cat: dict[str, list[dict]] = {}
    missing = 0
    for r in rows:
        c = confirmed.get((r["sent_id"], str(r["token_index"])), {}).get("confirmed_category", "").strip()
        if not c:
            missing += 1
            continue
        for cat in [x.strip() for x in c.split(";") if x.strip()]:
            by_cat.setdefault(cat, []).append(r)
    order = [c for c in CATEGORIES + ["other"] if c in by_cat] + sorted(set(by_cat) - set(CATEGORIES) - {"other"})
    head = ["confirmed_category", "error_rows", "all_seven_wrong", f"{baseline}_errors", "MAJORITY_errors",
            "WEIGHTED_errors", "RANDOM_FOREST_errors", "RANDOM_FOREST_corrections", "RANDOM_FOREST_new_errors"]
    out = []
    for c in order:
        rs = by_cat[c]
        out.append([c, len(rs), sum(int(r["all_seven_wrong"]) for r in rs),
                    sum(r[baseline] != r["gold"] for r in rs), sum(r["MAJORITY"] != r["gold"] for r in rs),
                    sum(r["WEIGHTED"] != r["gold"] for r in rs), sum(r["RANDOM_FOREST"] != r["gold"] for r in rs),
                    sum(r[f"RANDOM_FOREST_vs_{baseline}"] == "correction" for r in rs),
                    sum(r[f"RANDOM_FOREST_vs_{baseline}"] == "new_error" for r in rs)])
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(out)
    print(f"\nConfirmed categories ({len(rows) - missing} of {len(rows)} rows reviewed):")
    print("| Category | Rows | All 7 wrong | Base err | Maj err | Wtd err | RF err | RF fixes | RF new |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in out:
        print("| " + " | ".join(str(x) for x in r) + " |")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()
    results: Path = args.results

    table = load_table(TAGGED_DIR / "dev.tsv")
    systems = dev_systems(table, results / "dev_predictions.tsv")
    baseline = best_tagger(table)
    manifest = load_manifest()
    gold = table.gold
    n = len(gold)
    all_tags = [{systems[s][i] for s in systems} for i in range(n)]

    flags: list[dict[str, bool]] = []
    starts = []
    pos = 0
    for s in table.sentences:
        starts.append(pos)
        flags += flag_sentence(s.tokens, gold[pos:pos + len(s)], all_tags[pos:pos + len(s)])
        pos += len(s)

    all_seven_wrong = [all(p[t] != g for t in TAGGER_COLUMNS) for p, g in zip(table.preds, gold)]

    rows = []
    for i in range(n):
        wrong = [k for k in [baseline, *ENSEMBLES] if systems[k][i] != gold[i]]
        if not wrong:
            continue
        si = table.sent_index[i]
        sent = table.sentences[si]
        j = i - starts[si]
        ctx = sent.tokens[max(0, j - 8):j] + [f"[[{sent.tokens[j]}]]"] + sent.tokens[j + 1:j + 9]
        rec = manifest.get(sent.sent_id, {})
        rows.append({
            "sent_id": sent.sent_id, "token_index": j, "year": rec.get("year", ""),
            "pre_1900": int(bool(rec.get("year")) and rec["year"] < 1900),
            "token": table.tokens[i], "context": " ".join(ctx), "gold": gold[i],
            **{t: systems[t][i] for t in TAGGER_COLUMNS},
            **{e: systems[e][i] for e in ENSEMBLES},
            **{f"{e}_vs_{baseline}": outcome(systems[baseline][i], systems[e][i], gold[i]) for e in ENSEMBLES},
            "all_seven_wrong": int(all_seven_wrong[i]),
            **{f"flag_{c}": int(flags[i][c]) for c in CATEGORIES},
            "flag_none": int(not any(flags[i].values())),
            "confirmed_category": "", "reviewer": "", "notes": "",
        })
    with (results / "error_analysis.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # simplified sheet for the manual review (same rows, same order, only the columns a reviewer needs)
    third = -(-len(rows) // 3)
    draft_path = results / "error_review_ai_draft.csv"   # AI-drafted labels, matched by sentence + position
    draft = _load_keyed(draft_path)
    confirmed = _load_keyed(results / "error_review_confirmed.csv")   # human sign-off, kept separate
    review_fields = ["row", "assigned_to", "token", "context", "gold", "best_tagger", "random_forest",
                     "suggested_category", "ai_draft_category", "ai_draft_note",
                     "confirmed_category", "reviewer", "notes", "sent_id", "token_index"]
    with (results / "error_review.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=review_fields)
        w.writeheader()
        for k, r in enumerate(rows):
            w.writerow({
                "row": k + 1, "assigned_to": f"Person {k // third + 1}",
                "token": r["token"], "context": r["context"], "gold": r["gold"],
                "best_tagger": r[baseline], "random_forest": r["RANDOM_FOREST"],
                "suggested_category": "; ".join(c for c in CATEGORIES if r[f"flag_{c}"]) or "other",
                "ai_draft_category": draft.get((r["sent_id"], str(r["token_index"])), {}).get("ai_draft_category", ""),
                "ai_draft_note": draft.get((r["sent_id"], str(r["token_index"])), {}).get("ai_draft_note", ""),
                **{k: confirmed.get((r["sent_id"], str(r["token_index"])), {}).get(k, "")
                   for k in ("confirmed_category", "reviewer", "notes")},
                "sent_id": r["sent_id"], "token_index": r["token_index"],
            })
    if confirmed:
        write_confirmed_summary(rows, confirmed, baseline, results / "error_analysis_confirmed_summary.csv")

    # summary per category, over ALL dev tokens with that flag
    head = ["category", "tokens_flagged", "all_seven_wrong", f"{baseline}_errors"]
    for e in ENSEMBLES:
        head += [f"{e}_errors", f"{e}_corrections", f"{e}_new_errors"]
    summary = []
    cats = CATEGORIES + ["none", "ALL"]
    for c in cats:
        idx = [i for i in range(n) if (c == "ALL" or (c == "none" and not any(flags[i].values()))
                                       or (c in flags[i] and flags[i][c]))]
        row = [c, len(idx), sum(all_seven_wrong[i] for i in idx),
               sum(systems[baseline][i] != gold[i] for i in idx)]
        for e in ENSEMBLES:
            oc = [outcome(systems[baseline][i], systems[e][i], gold[i]) for i in idx]
            row += [sum(systems[e][i] != gold[i] for i in idx), oc.count("correction"), oc.count("new_error")]
        summary.append(row)
    with (results / "error_analysis_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(summary)

    print(f"Dev error analysis; baseline {baseline}. Flags are automatic candidates, not verified labels.\n")
    print("| Category | Flagged | All 7 wrong | Base err | Maj err | Wtd err | RF err | RF fixes | RF new |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[7]} | {r[10]} | {r[11]} | {r[12]} |")
    print(f"\n{len(rows)} tokens written to error_analysis.csv for manual review "
          "(a token can carry several flags).")


if __name__ == "__main__":
    main()
