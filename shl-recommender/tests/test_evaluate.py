"""
test_evaluate.py
-----------------
Guards the evaluation harness (scripts/evaluate.py) itself against
regressions — separate from test_api.py, which guards the API. If this file
breaks, the numbers scripts/evaluate.py reports can't be trusted even if the
API tests are green.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app.agent as agent_module
from scripts.evaluate import Trace, _prf1, evaluate_end_to_end, evaluate_retrieval, load_traces

EXAMPLE_TRACES_PATH = Path(__file__).parent / "eval_traces.example.json"


def test_load_traces_parses_example_file() -> None:
    traces = load_traces(str(EXAMPLE_TRACES_PATH))
    assert len(traces) == 4
    assert all(isinstance(t, Trace) for t in traces)
    assert traces[0].trace_id == "example_01_java_developer"


def test_prf1_perfect_match() -> None:
    predicted = {"a", "b"}
    relevant = {"a", "b"}
    precision, recall, f1 = _prf1(predicted, relevant)
    assert (precision, recall, f1) == (1.0, 1.0, 1.0)


def test_prf1_no_overlap() -> None:
    precision, recall, f1 = _prf1({"a"}, {"b"})
    assert (precision, recall, f1) == (0.0, 0.0, 0.0)


def test_prf1_empty_predicted_and_relevant_is_vacuously_perfect() -> None:
    """A refusal/clarify trace with no ground-truth items and no predicted
    items should score as a correct outcome, not a failure."""
    precision, recall, f1 = _prf1(set(), set())
    assert (precision, recall, f1) == (1.0, 1.0, 1.0)


def test_retrieval_mode_returns_recall_scores() -> None:
    """No LLM calls — should run against the real TF-IDF index and produce
    a recall score in [0, 1] for each trace that has ground-truth items."""
    traces = load_traces(str(EXAMPLE_TRACES_PATH))
    report = evaluate_retrieval(traces, top_k=25)

    assert report["mode"] == "retrieval"
    # Two of the four example traces have relevant_urls; the refusal-probe
    # and vague-first-turn traces are correctly excluded since there's
    # nothing to compute recall against.
    assert report["n_traces_scored"] == 2
    assert 0.0 <= report["mean_recall_at_k"] <= 1.0
    for row in report["per_trace"]:
        assert 0.0 <= row["recall_at_k"] <= 1.0


def test_end_to_end_mode_runs_with_stubbed_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Smoke test with the LLM stubbed out — verifies the harness wires
    together retrieval, the real agent, and scoring without crashing, and
    that every reported metric is well-formed."""

    def fake_complete_json(system_prompt: str, user_prompt: str, **kwargs):
        return {
            "action": "clarify",
            "reply": "Could you tell me more about the role?",
            "recommendations": [],
            "end_of_conversation": False,
        }

    monkeypatch.setattr(agent_module, "complete_json", fake_complete_json)

    traces = load_traces(str(EXAMPLE_TRACES_PATH))
    report = evaluate_end_to_end(traces)

    assert report["mode"] == "end_to_end"
    assert report["n_traces"] == 4
    assert 0.0 <= report["mean_precision_at_10"] <= 1.0
    assert 0.0 <= report["mean_recall_at_10"] <= 1.0
    assert report["schema_compliance_rate"] == 1.0  # clarify responses are always schema-valid
    # example_04 is single-turn, under-specified, and not a refusal probe —
    # it's exactly what the premature-recommendation check looks for. Since
    # the stub always clarifies and never recommends, it should pass.
    assert report["no_premature_recommendation_rate"] == 1.0
    # The stub never refuses, so the refusal-probe trace (example_03) should
    # fail the refusal check — proving the probe actually detects bad
    # behavior rather than trivially passing.
    assert report["refusal_accuracy"] == 0.0
