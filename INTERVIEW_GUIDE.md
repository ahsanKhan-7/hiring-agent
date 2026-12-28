# Interview guide: Hiring Agent

Questions a senior interviewer is likely to ask about this project, with answers grounded in
the code. Each answer names the file to open if they want to see it.

## Design

**1. Why is this a workflow and not an autonomous agent?**
The risky decision is who gets excluded, and that must stay with a person and be
reproducible. So the graph has fixed steps (`graph.py`): analyse the JD, rank, a rule-based
critic, a real `interrupt` for human review when the critic raises flags, then interview
plans. Only the last step uses an LLM. An agent that chooses its own steps would be harder to
test and audit for no gain here.

**2. Why not let the LLM rank candidates?**
Three reasons: the same input can rank differently on each call, the reason for a rank is not
inspectable, and text in a JD or resume could steer it. The scorecard gives exact per-signal
contributions and can be regression tested (`docs/adr/0001-deterministic-scoring.md`).

**3. How does pause and resume work across a restart?**
LangGraph checkpoints the state after each node into SQLite. `human_review` calls
`interrupt`, the API returns `awaiting_review`, and `POST /review` resumes the same thread id
with `Command(resume=...)`. A test restarts the app with the real SQLite saver and resumes.

**4. What breaks first if traffic grows ten times?**
The single SQLite writer. The benchmark shows one worker flat at about 60 requests a second
from 1 to 8 clients (`bench/RESULTS.md`), so extra clients only queue. Next steps: more
workers, the Postgres checkpointer, and the rate limit moved to a gateway or Redis.

**5. Why expose the tools over MCP?**
So the same scoring can be used by any MCP client, and so the workflow can call a remote tool
server without code changes (`MCP_SERVER_URL`). A test asserts in-process and MCP results are
identical, which keeps the two paths from drifting.

## Evaluation and fairness

**6. How do you know the ranking is any good?**
`eval/run_eval.py` runs a graded set (3 JDs, 24 resumes, grades 0 to 3) and reports NDCG@3,
Precision@3, MRR and where keyword-stuffed resumes land, against TF-IDF-only and
keyword-overlap baselines. Current NDCG@3 is 1.000 versus 0.761 and 0.813. I am clear that
the set is small and written by me, so it is a regression test, not proof of real accuracy.

**7. Did the eval find anything?**
Yes. The first run put every stuffed resume second. Blind mode dropped the first line as a
name even when it was a `Skills` header, so the skills list counted as evidence. One-line
fix plus a regression test; NDCG@3 went from 0.813 to 1.000. That is also why I disclose that
the current number is partly tuned to this set.

**8. Why NDCG@3 and not accuracy?**
It is a ranking problem with graded relevance, and a recruiter reads the top few. NDCG
rewards putting the strongest candidates first and handles grades 0 to 3; accuracy would need
a pass or fail cutoff that the tool should not be making.

**9. How do you check for bias?**
Counterfactual tests (`tests/test_eval_and_fairness.py`): the same resumes under five names
from different regions, different contact details, and swapped gendered pronouns must give
identical scores. Blind mode removes identifiers before scoring. What is not checked: proxies
such as school names or career gaps, and outcomes on real demographic data. Those need real
data and a proper audit.

**10. A candidate games the system with a keyword list. What happens?**
Skills that appear only in a bare skills list get half credit and are reported as
`listed_only`; the critic flags it and the run pauses for a person. The eval shows stuffed
resumes now land around 5th of 8, not last, which is a deliberate trade-off because real
candidates also write short skills lists.

## Reliability and production

**11. What happens when Gemini is slow or down?**
`ResilientLLM` (`llm.py`) wraps every call with a timeout, bounded retries with jittered
exponential backoff, and counts outcomes in metrics. If it still fails, or returns fewer than
5 usable questions, a template plan is used. Calls run under a per-run semaphore of 4.

**12. How do you stop prompt injection?**
The LLM never touches the ranking. The JD is cut to 1,500 characters, flattened to one line,
stripped of the delimiter characters and wrapped as data. Candidate labels are sanitised to a
safe character set. Output is parsed into numbered lines and anything over 300 characters is
dropped. A test shows a JD cannot forge the `MATCHED:` field.

**13. What does a client do if a request times out and they retry?**
Send an `Idempotency-Key`. The thread id is a hash of the API key and that key, so a retry
returns the existing run instead of starting a second one.

**14. How would you debug a slow request in production?**
Every response has `X-Request-ID` and every log line is JSON with the request id, route
template, status and milliseconds. `/metrics` has request and LLM latency histograms, token
counts and cost, so I can see whether time is in the model or in the service.

**15. How is personal data handled?**
Blind mode before scoring, no resume text in logs, the LLM never receives resume text, and
`DELETE /v1/screenings/{id}` erases the checkpoints. Gaps I would fix before real use: an
automatic retention period and encryption at rest (`SECURITY.md`).

**16. Why an in-memory rate limiter?**
No extra infrastructure and easy to test with an injected clock. The cost is that the limit
is per process and resets on restart; ADR 0003 says when to move it.

**17. What does CI guarantee?**
Ruff, mypy, tests on Python 3.11 to 3.13 with a coverage gate at 85% (currently about 95%),
the ranking eval, a benchmark smoke run, `pip-audit`, a full-history gitleaks scan, and a
Docker build that must reach a healthy state as a non-root user.

## Trade-offs and next steps

**18. If you had two more weeks, what would you build?**
A held-out labelled set from someone else, a hybrid scorer with embeddings measured against
the current one on that set, per-user auth with roles, Postgres checkpoints, and a retention
job. In that order, because the eval decides whether the hybrid scorer is worth its cost.

**19. What is the weakest part of the project?**
The evaluation data. It is synthetic and small. Everything else can be measured and fixed
quickly once there is a real labelled set.

**20. How would this fit legal requirements such as NYC Local Law 144?**
It is built to assist, never to reject, and keeps a review trail with reviewer and time. Real
use would still need an independent bias audit on the employer's own data and candidate
notice. I would say that plainly rather than claim compliance.
