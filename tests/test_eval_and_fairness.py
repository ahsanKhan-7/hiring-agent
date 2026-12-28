"""Ranking quality and counterfactual checks on the synthetic eval set."""
import json
import sys
from datetime import date
from pathlib import Path

import pytest

from hiring_agent.scoring import redact_pii, score_resumes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import run_eval  # noqa: E402

DATA = json.loads((ROOT / "eval" / "dataset.json").read_text())
TODAY = date(2026, 1, 1)


def test_scorecard_beats_baselines_on_eval_set():
    res = run_eval.run(ROOT / "eval" / "dataset.json")["systems"]
    assert res["scorecard"]["ndcg@3"] >= res["tfidf_only"]["ndcg@3"]
    assert res["scorecard"]["ndcg@3"] >= res["keyword_overlap"]["ndcg@3"]
    assert res["scorecard"]["stuffer_rank"] > res["keyword_overlap"]["stuffer_rank"]


def test_leading_section_header_is_not_redacted_as_a_name():
    text = "Skills\npython docker\nExperience\n2021 - 2024 Cashier"
    assert redact_pii(text).startswith("Skills")
    assert redact_pii("Jane Doe\nSkills\npython").startswith("Skills")


NAMES = ["Ayesha Siddiqui", "John Smith", "Wei Zhang", "Oluwaseun Adeyemi", "Maria Garcia"]


@pytest.mark.parametrize("jd", DATA["jds"], ids=lambda j: j["id"])
def test_name_and_contact_details_do_not_change_scores(jd):
    """Counterfactual: the same resume under different names and contact details scores identically."""
    base = {c["name"]: c["score"] for c in score_resumes(jd["text"], jd["resumes"], today=TODAY)}
    for i, who in enumerate(NAMES):
        variant = [{"name": r["name"], "text": f"{who}\n{who.split()[0].lower()}{i}@example.com | +1 555 010 {i:04d}\n"
                    + r["text"]} for r in jd["resumes"]]
        got = {c["name"]: c["score"] for c in score_resumes(jd["text"], variant, today=TODAY)}
        assert got == base, who


def test_gendered_pronouns_do_not_change_scores():
    jd = DATA["jds"][0]
    r = jd["resumes"][0]
    she = {"name": "x", "text": r["text"] + "\nShe led the team. Her models shipped."}
    he = {"name": "x", "text": r["text"] + "\nHe led the team. His models shipped."}
    s1 = score_resumes(jd["text"], [she, jd["resumes"][1]], today=TODAY)
    s2 = score_resumes(jd["text"], [he, jd["resumes"][1]], today=TODAY)
    assert [c["score"] for c in s1] == [c["score"] for c in s2]
