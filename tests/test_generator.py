import json
import os

import pytest

from src import generator as g

DOC = (
    "Emotions while planning:\n"
    "• Excited about planning a trip\n"
    "• Confused by too many options\n"
    "• Worried about scams\n"
    "• Overwhelmed by information\n"
)
CHUNKS = [{"page": 9, "text": DOC}]
RESULTS = [{"index": 0, "text": DOC}]
LIVE = os.getenv("TRUSTRAG_LIVE") == "1"


def fake_llm(monkeypatch, quote="", verdict="UNSUPPORTED"):
    reply = json.dumps({"quote": quote, "verdict": verdict})
    monkeypatch.setattr(
        g.ollama, "chat",
        lambda **kw: {"message": {"content": reply}}
    )


def verify(bullets, query="", missing=""):
    answer = "Supported information:\n" + bullets
    if missing:
        answer += "\nMissing information:\n" + missing
    return g.verify_claim_level_answer(answer, RESULTS, CHUNKS, query)


def test_direct(monkeypatch):
    fake_llm(monkeypatch)   # would reject: must not be needed
    text, sources, _ = verify("- Worried about scams.")
    assert "Worried about scams" in text
    assert sources[0]["page"] == 9


def test_paraphrase(monkeypatch):
    fake_llm(monkeypatch, "Worried about scams", "SUPPORTED")
    _, sources, _ = verify("- The customer fears being scammed")
    assert sources[0]["quote"] == "Worried about scams"


def test_unsupported(monkeypatch):
    fake_llm(monkeypatch)
    text, sources, _ = verify("- Prefers Italian food")
    assert text == g.NO_ANSWER and sources == []


def test_partial(monkeypatch):
    fake_llm(monkeypatch, "Worried about scams", "PARTIAL")
    text, _, _ = verify(
        "- Worried about scams\n- Worried about scams and lonely"
    )
    assert "Could not be verified: Worried about scams and lonely" in text


def test_leading_premise(monkeypatch):
    fake_llm(monkeypatch, "Confused by too many options", "SUPPORTED")
    text, _, logs = verify(
        "- Confused by too many options\n"
        "- Lonely because of too many options",
        query="Does the customer feel lonely because of too many options?",
    )
    assert logs[1]["status"] == "UNSUPPORTED"
    assert "cause asked about was not verified" in text


def test_mixed_claims_and_invented_quote(monkeypatch):
    fake_llm(monkeypatch, "Customers love pizza", "SUPPORTED")
    text, sources, logs = verify("- Worried about scams\n- Loves pizza")
    assert len(sources) == 1
    assert logs[1]["status"] == "UNSUPPORTED"


def test_negation_is_not_an_exact_match():
    results = [{"index": 0, "text": "Users are not\nworried about scams."}]
    assert g.find_exact_unit("Worried about scams", results) is None


def test_bullets_without_heading():
    assert g.extract_claim_sections("- Anxiety")[0] == ["Anxiety"]


def test_mixed_question_generation(monkeypatch):
    def reply(**kw):
        food = "food" in kw["messages"][1]["content"].split("QUESTION:")[1]
        text = g.NO_ANSWER if food else "- Worried about scams"
        return {"message": {"content": text}}
    monkeypatch.setattr(g.ollama, "chat", reply)
    answer = g.generate_claim_level_answer(
        "What emotions occur, and what is the favourite food?",
        RESULTS, CHUNKS)
    assert "- Worried about scams" in answer
    assert "favourite food" in answer.split("Missing information:")[1]


@pytest.mark.skipif(not LIVE, reason="set TRUSTRAG_LIVE=1")
def test_live_generation():
    answer = g.generate_claim_level_answer(
        "What emotions might a customer experience when planning a trip?",
        RESULTS, CHUNKS)
    assert "scams" in answer.lower()


# Real model. These can fail: that tells you about qwen, not the Python.
@pytest.mark.skipif(not LIVE, reason="set TRUSTRAG_LIVE=1")
@pytest.mark.parametrize("claim, expected", [
    ("Worried about scams", True),
    ("The customer fears being cheated by fraudsters", True),
    ("The customer's favourite food is pasta", False),
    ("The customer is confused and lonely", False),
    ("The customer is lonely because there are too many options", False),
    ("The customer is relaxed about scams", False),
])
def test_live_verifier(claim, expected):
    status = g.judge_claim(claim, RESULTS)["status"]
    assert (status == "SUPPORTED") is expected


def test_split_leading_question():
    parts = g.split_question_parts(
        "Does the customer feel lonely because there are too many options?")
    assert parts == [
        "Does the customer feel lonely",
        "What does the document say about this: there are too many options"]


@pytest.mark.skipif(not LIVE, reason="set TRUSTRAG_LIVE=1")
def test_live_leading_question():
    query = "Does the customer feel lonely because there are too many options?"
    answer = g.generate_claim_level_answer(query, RESULTS, CHUNKS)
    final, _, _ = g.verify_claim_level_answer(answer, RESULTS, CHUNKS, query)
    supported, _, missing = final.partition("Missing information:")
    assert "too many options" in supported
    assert "lonely" not in supported and "lonely" in missing