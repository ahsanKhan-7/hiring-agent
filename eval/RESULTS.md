# Evaluation results

Measured on 2026-12-16 with `python eval/run_eval.py`, commit on branch
`engineering/production-hardening`, Python 3.13, fixed scoring date 2026-01-01.
The run is deterministic, so the same commit gives the same numbers.

| System | NDCG@3 | Precision@3 | MRR | Stuffer rank (of 8) |
|---|---:|---:|---:|---:|
| scorecard, before the redaction fix | 0.813 | 0.667 | 1.000 | 2.00 |
| **scorecard, current** | **1.000** | **1.000** | **1.000** | **5.00** |
| tfidf_only | 0.761 | 0.667 | 1.000 | 2.00 |
| keyword_overlap | 0.813 | 0.667 | 1.000 | 2.00 |

## What the first run found

The first run ranked every keyword-stuffed resume second, no better than plain keyword
matching. The cause was a bug in `redact_pii`: blind mode drops the first line of a resume
because it is usually the candidate's name, but when a resume starts with a `Skills` header,
the header itself was dropped. The skills list then counted as evidence instead of getting
the 0.5 listed-only credit. The fix keeps a first line that is a section header. A regression
test is in `tests/test_eval_and_fairness.py`.

## How to read these numbers

- The set is 24 resumes written by the developer, labelled before the scorer was run on them.
  The fix above was found by this same set, so the current row is partly tuned to it.
  It shows the scorer behaves as designed. It does not show real-world accuracy.
- Stuffed resumes still land in the middle (5 of 8), not last: the 0.5 listed-only credit
  and TF-IDF similarity keep them above unrelated resumes. That is a deliberate choice, since
  a real candidate can have a short skills list, and the recruiter sees the `listed_only`
  flag in the breakdown.
- Not measured: agreement with real recruiters, behaviour on PDFs with broken layout,
  non-English resumes, and any fairness metric on real demographic data. The counterfactual
  tests check that names, contact details and gendered pronouns do not change a score.

## Next steps that would make this stronger

1. A held-out set written by someone other than the scorer's author.
2. Real anonymised resumes with two independent human labels, reporting inter-rater agreement.
3. Bootstrap confidence intervals once the set has more than a few dozen JDs.
