from deep_research_agent.graph import route_after_advance, route_after_critic
from deep_research_agent.state import ResearchState, SubtopicFinding


def _finding(approved: bool) -> SubtopicFinding:
    return {
        "subtopic": "example",
        "draft": "example draft",
        "sources": ["https://example.com"],
        "revision_count": 0,
        "approved": approved,
        "critique": "",
    }


def _state(findings, current_index, plan) -> ResearchState:
    return {
        "query": "q",
        "session_id": "s",
        "plan": plan,
        "current_index": current_index,
        "findings": findings,
        "final_report": "",
    }


def test_route_after_critic_approved_advances():
    state = _state([_finding(approved=True)], 0, ["a"])
    assert route_after_critic(state) == "advance"


def test_route_after_critic_rejected_revises():
    state = _state([_finding(approved=False)], 0, ["a"])
    assert route_after_critic(state) == "revise"


def test_route_after_advance_continues_research():
    state = _state([_finding(True), _finding(False)], 1, ["a", "b"])
    assert route_after_advance(state) == "research"


def test_route_after_advance_finishes_to_synthesize():
    state = _state([_finding(True), _finding(True)], 2, ["a", "b"])
    assert route_after_advance(state) == "synthesize"
