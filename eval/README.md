# Ranking evaluation

`dataset.json` is a small synthetic set: 3 job descriptions, 8 resumes each, 24 in total.
Every resume has a graded label:

| Grade | Meaning |
|---|---|
| 3 | Strong fit: all required skills, with evidence in the experience section |
| 2 | Partial fit: most required skills, or strong in the core but missing part of the stack |
| 1 | Weak fit: adjacent role or one or two skills |
| 0 | No fit: unrelated role, or skills only listed with nothing behind them (keyword stuffing) |

Each JD includes one keyword-stuffed resume on purpose: a skills list that matches the JD
word for word, sitting on top of an unrelated job history.

Run it:

```bash
pip install -e ".[dev]"
python eval/run_eval.py          # table
python eval/run_eval.py --json   # numbers for CI or notebooks
```

Metrics, all at K = 3 (a recruiter reads the top three):

- **NDCG@3** with gain `2^grade - 1`
- **Precision@3**: share of the top three with grade 2 or more
- **MRR**: reciprocal rank of the first resume with grade 2 or more
- **stuffer rank**: average position of the keyword-stuffed resume (higher is better, 8 is last)

Baselines: `tfidf_only` (cosine similarity of the raw text) and `keyword_overlap`
(count of JD skills found anywhere, which is what a naive ATS filter does).

Limits: this set is tiny, synthetic and written by the same person who wrote the scorer, so it
is a regression test and a sanity check, not evidence of real-world accuracy. See `RESULTS.md`.
