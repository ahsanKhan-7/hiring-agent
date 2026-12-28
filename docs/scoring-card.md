# Scoring card

The equivalent of a model card for the screening scorer. There is no trained model; this
documents a fixed formula.

| | |
|---|---|
| Purpose | Order resumes for a recruiter to read, and flag the ones a person must check |
| Not for | Rejecting candidates automatically, or any decision without a human |
| Inputs | Job description text, plain-text resumes (max 50 per call, 20,000 characters each) |
| Output | Score 0 to 100 with the contribution of each signal, matched, missing and listed-only skills, years of experience |
| Formula | 25% TF-IDF cosine, 55% skill coverage (skills with evidence count 1, skills only listed count 0.5), 20% experience years capped at 10 |
| Skill vocabulary | 90 skills in `hiring_agent/skills_list.json`, plus aliases such as k8s and sklearn |
| Blind mode | Removes the name line, emails, phones and URLs before scoring |

## Evaluation

On a 24-resume synthetic set with graded labels: NDCG@3 1.000 against 0.761 for TF-IDF only
and 0.813 for keyword overlap. Full table and caveats in `eval/RESULTS.md`. The set is small
and written by the developer, so this is a design check, not proof of real-world accuracy.

## Fairness checks

Tests confirm that changing the candidate's name (five names from different regions),
contact details, or gendered pronouns leaves every score unchanged. Not checked: proxies such
as university names, gaps in employment, or non-English resumes.

## Known failure modes

- Skills outside the vocabulary score zero, however relevant.
- Experience is read only from date ranges inside an Experience section; unusual layouts
  read as zero years.
- Years of experience favour longer careers by design (20% weight). Adjust the weight for
  junior roles.

## Legal note

Automated hiring tools are regulated in some places, for example NYC Local Law 144 and the
EU AI Act (high-risk category). Anyone using this for real hiring needs a bias audit on their
own data first.
