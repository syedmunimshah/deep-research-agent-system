from __future__ import annotations

from langchain_core.tools import tool

from deep_research_agent.config import settings


@tool("web_search", return_direct=False)
def web_search(query: str) -> list[dict]:
    """Search the web for a query and return a list of {title, url, snippet} results."""
    from duckduckgo_search import DDGS

    results = []
    with DDGS() as ddgs:
        for hit in ddgs.text(query, max_results=settings.max_search_results):
            results.append(
                {
                    "title": hit.get("title", ""),
                    "url": hit.get("href", ""),
                    "snippet": hit.get("body", ""),
                }
            )
    return results
