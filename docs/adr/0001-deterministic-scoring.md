# ADR 0001: Rank with a deterministic scorecard, use the LLM only for interview questions

Status: accepted

## Context

A screening tool decides who a recruiter reads first. If an LLM ranks candidates, the same
input can give a different order on each call, the reason for a rank is hard to show, and a
prompt injection in a JD or resume can move a candidate.

## Decision

Ranking is a weighted scorecard: TF-IDF similarity 25%, evidence-weighted skill coverage
55%, years of experience 20%. Every candidate gets the exact contribution of each signal.
The LLM writes interview questions only, after the shortlist is fixed, and has a template
fallback.

## Consequences

- Same input, same ranking; results can be tested and audited (`eval/`, counterfactual tests).
- The scorer understands no synonyms beyond a small alias list, so semantic matches are
  missed. Embeddings were left out to keep it explainable and offline; a hybrid scorer is a
  possible next step if an eval shows it helps.
