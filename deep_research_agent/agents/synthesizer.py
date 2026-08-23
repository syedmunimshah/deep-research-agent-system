from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from deep_research_agent.config import get_llm
from deep_research_agent.state import SubtopicFinding

SYNTHESIZER_SYSTEM_PROMPT = """You are a synthesis agent. Combine the approved \
subtopic drafts below into a single, coherent, well-structured research \
report in Markdown. Include a short introduction, one section per subtopic \
(reusing its heading), and a "Sources" section at the end listing every \
unique URL cited. Do not invent facts or sources beyond what is given."""


def synthesize_report(query: str, findings: list[SubtopicFinding]) -> str:
    sections = []
    all_sources: list[str] = []
    for f in findings:
        sections.append(f"## {f['subtopic']}\n{f['draft']}")
        all_sources.extend(f.get("sources", []))

    unique_sources = list(dict.fromkeys(s for s in all_sources if s))

    llm = get_llm(temperature=0.2)
    messages = [
        SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Research question: {query}\n\n"
                + "\n\n".join(sections)
                + "\n\nAll cited sources:\n"
                + "\n".join(unique_sources)
            )
        ),
    ]
    response = llm.invoke(messages)
    return response.content
