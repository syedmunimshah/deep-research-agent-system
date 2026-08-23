from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from deep_research_agent.config import get_llm
from deep_research_agent.tools.rag import retrieve
from deep_research_agent.tools.search import web_search

RESEARCHER_SYSTEM_PROMPT = """You are a research sub-agent focused on a single \
subtopic. You are given web search results and, when available, excerpts from \
a local knowledge base. Write a concise, well-organized draft (3-6 sentences \
or bullet points) that answers the subtopic using ONLY the provided evidence. \
After the draft, on a new line, cite the source URLs you actually used as \
"Sources: <url1>, <url2>". If you incorporate a critique from a previous \
attempt, address every point raised."""


def research_subtopic(subtopic: str, critique: str = "") -> tuple[str, list[str]]:
    """Gather evidence for a subtopic via web search + local RAG, then draft
    a cited summary. Returns (draft_text, source_urls)."""
    search_results = web_search.invoke(subtopic)
    rag_docs = retrieve(subtopic)

    evidence_lines = ["Web search results:"]
    for r in search_results:
        evidence_lines.append(f"- {r['title']} ({r['url']}): {r['snippet']}")

    if rag_docs:
        evidence_lines.append("\nLocal knowledge base excerpts:")
        for doc in rag_docs:
            source = doc.metadata.get("source", "local-kb")
            evidence_lines.append(f"- ({source}): {doc.page_content[:400]}")

    prompt_parts = [f"Subtopic: {subtopic}", "\n".join(evidence_lines)]
    if critique:
        prompt_parts.append(f"\nPrevious critique to address:\n{critique}")

    llm = get_llm(temperature=0.3)
    messages = [
        SystemMessage(content=RESEARCHER_SYSTEM_PROMPT),
        HumanMessage(content="\n\n".join(prompt_parts)),
    ]
    response = llm.invoke(messages)
    content = response.content

    sources = [r["url"] for r in search_results if r.get("url")]
    return content, sources
