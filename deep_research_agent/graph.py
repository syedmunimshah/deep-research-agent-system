from __future__ import annotations

import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from deep_research_agent.agents.critic import critique_draft
from deep_research_agent.agents.planner import plan_research
from deep_research_agent.agents.researcher import research_subtopic
from deep_research_agent.agents.synthesizer import synthesize_report
from deep_research_agent.config import settings
from deep_research_agent.memory import LongHorizonMemory
from deep_research_agent.state import ResearchState, SubtopicFinding

_memory = LongHorizonMemory()


def plan_node(state: ResearchState) -> dict:
    subtopics = plan_research(state["query"])
    _memory.start_session(state["session_id"], state["query"], subtopics)
    findings: list[SubtopicFinding] = [
        {
            "subtopic": s,
            "draft": "",
            "sources": [],
            "revision_count": 0,
            "approved": False,
            "critique": "",
        }
        for s in subtopics
    ]
    return {"plan": subtopics, "findings": findings, "current_index": 0}


def research_node(state: ResearchState) -> dict:
    idx = state["current_index"]
    finding = dict(state["findings"][idx])
    draft, sources = research_subtopic(finding["subtopic"], finding["critique"])
    finding["draft"] = draft
    finding["sources"] = sources
    findings = list(state["findings"])
    findings[idx] = finding
    return {"findings": findings}


def critic_node(state: ResearchState) -> dict:
    idx = state["current_index"]
    finding = dict(state["findings"][idx])
    approved, feedback = critique_draft(finding["subtopic"], finding["draft"])

    if not approved and finding["revision_count"] >= settings.max_revision_cycles:
        # Cap self-correction so a stubborn subtopic can't loop forever.
        approved = True

    finding["approved"] = approved
    finding["critique"] = feedback
    finding["revision_count"] += 1

    findings = list(state["findings"])
    findings[idx] = finding
    return {"findings": findings}


def advance_node(state: ResearchState) -> dict:
    return {"current_index": state["current_index"] + 1}


def synthesize_node(state: ResearchState) -> dict:
    report = synthesize_report(state["query"], state["findings"])
    _memory.save_report(state["session_id"], report)
    return {"final_report": report}


def route_after_critic(state: ResearchState) -> str:
    idx = state["current_index"]
    if state["findings"][idx]["approved"]:
        return "advance"
    return "revise"


def route_after_advance(state: ResearchState) -> str:
    if state["current_index"] >= len(state["plan"]):
        return "synthesize"
    return "research"


def build_graph():
    graph = StateGraph(ResearchState)
    graph.add_node("plan", plan_node)
    graph.add_node("research", research_node)
    graph.add_node("critic", critic_node)
    graph.add_node("advance", advance_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "research")
    graph.add_edge("research", "critic")
    graph.add_conditional_edges(
        "critic", route_after_critic, {"advance": "advance", "revise": "research"}
    )
    graph.add_conditional_edges(
        "advance",
        route_after_advance,
        {"research": "research", "synthesize": "synthesize"},
    )
    graph.add_edge("synthesize", END)

    return graph.compile(checkpointer=MemorySaver())


def run_research(query: str, session_id: str | None = None) -> ResearchState:
    session_id = session_id or str(uuid.uuid4())
    app = build_graph()
    config = {"configurable": {"thread_id": session_id}}
    initial_state: ResearchState = {
        "query": query,
        "session_id": session_id,
        "plan": [],
        "current_index": 0,
        "findings": [],
        "final_report": "",
    }
    return app.invoke(initial_state, config)
