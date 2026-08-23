from __future__ import annotations

from typing import TypedDict


class SubtopicFinding(TypedDict):
    subtopic: str
    draft: str
    sources: list[str]
    revision_count: int
    approved: bool
    critique: str


class ResearchState(TypedDict):
    """Shared state threaded through every node in the graph.

    `findings` is replaced wholesale by each node (planner seeds it,
    researcher/critic update the entry at `current_index` in place) rather
    than using an additive reducer, since the self-correction loop revises
    an existing entry instead of appending a new one each pass.
    """

    query: str
    session_id: str
    plan: list[str]
    current_index: int
    findings: list[SubtopicFinding]
    final_report: str
