from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from deep_research_agent.config import get_llm

CRITIC_SYSTEM_PROMPT = """You are a strict research critic. Review a draft \
answer for a subtopic and judge whether it is accurate, well-sourced, and \
directly answers the subtopic. Respond in exactly this format:

VERDICT: APPROVE or REVISE
FEEDBACK: <one or two sentences of specific, actionable feedback; empty if approved>

Only APPROVE if the draft cites at least one source and is not vague or \
generic."""


def critique_draft(subtopic: str, draft: str) -> tuple[bool, str]:
    """Evaluate a subtopic draft. Returns (approved, feedback)."""
    llm = get_llm(temperature=0.0)
    messages = [
        SystemMessage(content=CRITIC_SYSTEM_PROMPT),
        HumanMessage(content=f"Subtopic: {subtopic}\n\nDraft:\n{draft}"),
    ]
    response = llm.invoke(messages)
    text = response.content.strip()

    approved = "VERDICT: APPROVE" in text.upper()
    feedback = ""
    for line in text.splitlines():
        if line.upper().startswith("FEEDBACK:"):
            feedback = line.split(":", 1)[1].strip()
    return approved, feedback
