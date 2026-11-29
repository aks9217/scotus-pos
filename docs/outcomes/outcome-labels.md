# What the case-outcome labels mean

The new table adds a clearly defined outcome to each of our 153 source documents. It is a separate JSONL file linked by `record_id` and the original text hash. It does not replace, edit, or copy the original ruling text.

At the Supreme Court, the petitioner requests review and the respondent is the opposing side. Either could have been the defendant in the original trial. Our data do not verify that original role, so both defendant-side and defendant-outcome fields remain `null` with an explanation.

## The answer available from SCDB

The Supreme Court Database's [winning-party codebook](https://scdb.la.psu.edu/online-codebook/winning-party/) defines `partyWinning`. We retain that raw code and derive a target named `petitioner_favorable`:

| Raw code | Meaning | Usable target after a date-checked match |
| --- | --- | --- |
| `1` | Petitioner received a favorable outcome, possibly only in part | `1` |
| `0` | No favorable petitioner outcome is apparent | `0` |
| `2` | Winning party unclear | `null` |

These labels do not mean that one side won every issue or obtained every requested remedy. In particular, target `0` is not proof of a complete respondent victory. We do not guess an outcome from phrases in the ruling, the case disposition, name order, or an assumed defendant.

## Which matches can supply a target

Only the existing `exact_citation_date` joins can supply usable labels: the leading U.S. citation and explicit decision date agree with SCDB. A citation-only join still awaiting date review keeps its raw code but receives a null target. Ambiguous and unmatched records also remain null.

| Label status | Target rule |
| --- | --- |
| `usable` | Date-checked join and raw code `0` or `1` |
| `needs_date_review` | Citation matched, but date verification remains unfinished |
| `unclear_outcome` | Date-checked join with raw code `2` |
| `unmatched_case` | No joined SCDB case |
| `ambiguous_case` | Multiple citation candidates |
| `missing_outcome` | Date-checked join without a supported winning-party code |

`vote_unclear_raw` and `split_vote_raw` are retained unchanged as separate audit fields. They are not reinterpreted as missing winning-party labels or a tied Court vote. A usable label inherits the existing match evidence; it is not a new manual legal review.

## Files and source evidence

`data/outcomes/ruling_outcomes.jsonl` contains one row for every original document, in its original order. Rows preserve the original record/group IDs, clean-text SHA-256, SCDB case identifier/name/citation/docket/term, argument/reargument/decision date strings, match status, raw outcome/audit codes, nullable target and reasons. Each row records the absolute input path and full input-file SHA-256, the original SCDB source description and matching evidence, and the codebook URL. Absolute input paths describe the local build, not a requirement for another user's checkout.

`data/outcomes/coverage.json` recomputes counts from those rows. The current source yields **62 usable outcome labels: 28 positive and 34 negative**. Another 33 rows need date review, 3 date-checked rows have unclear outcomes, 52 are unmatched and 3 are ambiguous. The source has 153 documents in total.

Of the usable labels, **21 are from terms 1955 onward**: 11 positive and 10 negative. This is an era-based transcript-lookup count, not a count of usable speech examples. This offline builder does not check whether an oral-argument transcript exists, whether its date is verified, or whether each speaker's side is known.

## How this connects to the separate forest

The separate model uses **one case as one example**, with counts/proportions of POS tags produced by each of the seven taggers. It may use oral-argument text where available and written-ruling text as a fallback. The text source must remain identifiable: a written ruling was produced after the decision and may state the result explicitly. A classifier using those rulings is **retrospective outcome classification**, not a pre-decision forecasting result. Mixed-text results must not be presented as forecasting performance.

Outcome labels provide the answer to learn. SCDB winning-party labels and other outcome metadata must stay outside the model's input features. The sidecar's `forecasting_input_allowed: false` describes this label/metadata table; it does not prohibit the separately authorized use of ruling text for retrospective classification. All argument sessions and documents from a case must stay together when evaluating predictions.

The enrichment command creates only the label table and coverage report. The later assembly, tagging, feature and training commands are described in [the process guide](process.md). The original POS final test remains reserved.
