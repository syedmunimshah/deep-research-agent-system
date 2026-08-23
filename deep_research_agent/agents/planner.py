from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from deep_research_agent.config import get_llm

PLANNER_SYSTEM_PROMPT = """You are a research planning agent. Given a research \
question, break it down into 3 to 5 focused, non-overlapping subtopics that \
together fully cover the question. Respond with ONLY a numbered list, one \
subtopic per line, no preamble or explanation."""


def plan_research(query: str) -> list[str]:
    """Decompose a research query into an ordered list of subtopics."""
    llm = get_llm(temperature=0.1)
    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=query),
    ]
    response = llm.invoke(messages)
    return _parse_numbered_list(response.content)


def _parse_numbered_list(text: str) -> list[str]:
    subtopics = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        cleaned = line.lstrip("0123456789.-) ").strip()
        if cleaned:
            subtopics.append(cleaned)
    return subtopics
