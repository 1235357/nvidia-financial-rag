# Retaining period words did not repair financial retrieval

On 2026-10-21, two installed lexical configurations missed all three supplied
primary evidence pages in an exposed development comparison. Keeping `three`
and `six` changed the quarter-query vectors and candidates, but did not improve
this page-hit result. All three score gates still returned evidence in each run.
A returned passage and a supporting financial source are different outcomes.

## What stayed fixed

Both runs used the same installed wheel from implementation commit
`972e151a5fbfb7e5c1462750fa5173095bf9750e`, the same ten reports and 3,240 raw
chunks, the same three unedited questions, all documents, Top K 5 and threshold
0.01. Routing was `none`; no model encoded a query or generated an answer.
Only the explicit backend selection changed: `lexical` removes scikit-learn
English stop words, while `lexical-no-stopwords` retains them. The legacy run
also reproduced the preceding control's candidate IDs, order and scores.

| Development question | Supplied primary physical page | Legacy Top5 hits that page | No-stopword Top5 hits that page |
| --- | --- | --- | --- |
| FY2025 annual Revenue | FY2025 annual report, 144 | No | No |
| Q2 Net income, three months ended July 28, 2024 | FY2025 Q2 report, 3 | No | No |
| Q2 Net income, six months ended July 28, 2024 | FY2025 Q2 report, 3 | No | No |

These pages came from assistant source review and are nonexhaustive development
labels. A missed supplied page does not prove that every other page is
irrelevant. The run gate checks similarity, not the requested metric, period,
column, amount or unit. The setting 0.01 is an inspection threshold, not a
financial acceptance threshold.

## Inspect what the words actually match

In the legacy configuration, `three` and `six` are removed. The two quarter
questions consequently produce identical query vectors and ranked candidates.
Retaining the words fixes that representation collapse and adds duration-term
overlap with a table of contents that names both durations. That page ranks
first for both no-stopword queries; its total score falls slightly for the
three-month query and rises for the six-month query. The Net income table
still stays outside Top5.

A later read-only diagnostic reconstructed the same TF-IDF vectors and inspected
only the already returned candidates and chunks on the supplied primary pages.
Every saved candidate score and sum of term contributions matched within
`1e-12`. It did not rerun retrieval or create a new ordering of the whole corpus.

| Selected comparison | Legacy cosine | No-stopword cosine | Observed matching terms |
| --- | ---: | ---: | --- |
| Annual question → highest returned FY2024 cover | 0.400414 | 0.249543 | `annual`, `nvidia`; no `revenue` |
| Annual question → supplied FY2025 page 144 chunk | 0.057727 | 0.040517 | `revenue`, `nvidia`; no `annual` |
| Three-month question → supplied Q2 page 3 table chunk | 0.169074 | 0.165184 | `net`, `income` and date fragments; alternative also retains `three` |
| Six-month question → same Q2 table chunk | 0.169074 | 0.169425 | Same legacy terms; alternative also retains `six` |

`fy2025` was absent from the fitted vocabulary in both configurations. The raw
question used `July` and `month`, while the statement used `Jul` and `Months`.
The unchanged tokenizer does not normalize these forms. These observations
identify representation mismatches in these cases; they do not establish a
generally superior normalization or routing policy. Fiscal identity, table
relationships and metric selection need explicit treatment in a new comparison.

## Retained evidence and limits

The [dated evidence excerpt](acceptance/lexical-control-comparison-20261021.json)
contains the exact questions/configuration, all 30 returned candidate IDs,
scores and text hashes, both run receipt hashes and the selected diagnostic
arithmetic. Its SHA-256 is
`5dbf1519e2e42fe0f0ee3fc4b64bd8c31288423ceb7dafa58eb336153e41c041`.
It is a partial unsigned export: it omits the original PDFs, complete corpus/run
bodies and installed dependency closure, so it cannot independently replay or
authenticate the private full archives. Both completed run trees remained
unchanged during export.

The source judgments, questions and diagnostic are development-exposed. There
is no independent human gold, held-out question set, generation assessment or
financial accuracy claim. The original summary wrapper failed on a `page`
versus `page_number` field mismatch after both runs completed; read-only recovery
preserved that failure and did not rerun either backend. The no-stopword option
remains explicit; this failed comparison supplies no reason to replace the
legacy default.

Use the [installed runner guide](retrieval-evaluation-runner.md) to prepare a new,
separately recorded comparison. Preserve these results rather than changing
their questions, scope or threshold after seeing the outcome.
