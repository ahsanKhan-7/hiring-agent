"""Offline ranking evaluation for the screening scorecard.

Runs the scorecard and two baselines over eval/dataset.json and prints NDCG@3, Precision@3, MRR
and the average rank of keyword-stuffed resumes. Fully deterministic: no network, fixed date.

    python eval/run_eval.py            # table to stdout
    python eval/run_eval.py --json     # machine-readable
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from hiring_agent.scoring import extract_skills, score_resumes

TODAY = date(2026, 1, 1)
K = 3
RELEVANT = 2  # grade at or above this counts as relevant for P@K and MRR


def rank_scorecard(jd: str, resumes: list) -> list[str]:
    return [c["name"] for c in score_resumes(jd, resumes, today=TODAY)]


def rank_tfidf(jd: str, resumes: list) -> list[str]:
    m = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform([jd] + [r["text"] for r in resumes])
    sims = cosine_similarity(m[0], m[1:])[0]
    order = sorted(range(len(resumes)), key=lambda i: (-sims[i], i))
    return [resumes[i]["name"] for i in order]


def rank_keywords(jd: str, resumes: list) -> list[str]:
    """Plain keyword overlap: what a naive ATS filter does."""
    jd_skills = set(extract_skills(jd))
    hits = [len(jd_skills & set(extract_skills(r["text"]))) for r in resumes]
    order = sorted(range(len(resumes)), key=lambda i: (-hits[i], i))
    return [resumes[i]["name"] for i in order]


def dcg(grades: list[int]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def metrics(order: list[str], grades: dict[str, int], stuffers: set[str]) -> dict[str, float]:
    got = [grades[n] for n in order]
    ideal = sorted(grades.values(), reverse=True)
    ndcg = dcg(got[:K]) / dcg(ideal[:K]) if dcg(ideal[:K]) else 0.0
    p_at_k = sum(g >= RELEVANT for g in got[:K]) / K
    rr = next((1 / (i + 1) for i, g in enumerate(got) if g >= RELEVANT), 0.0)
    stuffer_rank = [order.index(n) + 1 for n in stuffers]
    return {"ndcg@3": ndcg, "precision@3": p_at_k, "mrr": rr,
            "stuffer_rank": sum(stuffer_rank) / len(stuffer_rank) if stuffer_rank else float("nan")}


SYSTEMS = {"scorecard": rank_scorecard, "tfidf_only": rank_tfidf, "keyword_overlap": rank_keywords}


def run(path: Path) -> dict:
    data = json.loads(path.read_text())
    out: dict = {"n_jds": len(data["jds"]), "n_resumes": sum(len(j["resumes"]) for j in data["jds"]), "systems": {}}
    for sys_name, fn in SYSTEMS.items():
        rows = []
        for jd in data["jds"]:
            grades = {r["name"]: r["grade"] for r in jd["resumes"]}
            stuffers = {r["name"] for r in jd["resumes"] if "stuffing" in r["note"]}
            rows.append(metrics(fn(jd["text"], jd["resumes"]), grades, stuffers))
        out["systems"][sys_name] = {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in rows[0]}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path(__file__).with_name("dataset.json"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    res = run(args.data)
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    print(f"{res['n_jds']} job descriptions, {res['n_resumes']} resumes, K={K}")
    print(f"{'system':<16}{'NDCG@3':>8}{'P@3':>8}{'MRR':>8}{'stuffer rank':>14}")
    for name, m in res["systems"].items():
        print(f"{name:<16}{m['ndcg@3']:>8.3f}{m['precision@3']:>8.3f}{m['mrr']:>8.3f}{m['stuffer_rank']:>14.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
