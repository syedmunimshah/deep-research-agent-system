# Deep Research Agent System

An autonomous "deep agents" research system built with **LangGraph**. Given a
research question, it plans subtopics, dispatches specialized sub-agents to
investigate each one with live web search and local RAG retrieval, critiques
and self-corrects its own drafts, and synthesizes a single sourced,
structured Markdown report — while persisting long-horizon memory across
sessions so related past research can be recalled instead of redone.

## How it works

```
plan → research → critic ──approve──▶ advance ──more subtopics──▶ research
                     │                    │
                  revise               synthesize → report
                     │
                     └──────────────▶ research (with feedback)
```

1. **Planner** decomposes the query into 3-5 focused subtopics.
2. **Researcher** (one pass per subtopic) runs a live web search and queries
   a local FAISS-backed knowledge base, then drafts a cited summary.
3. **Critic** reviews each draft for grounding and specificity. If it's not
   good enough, feedback is routed back into another research pass — a
   self-correcting loop capped at `MAX_REVISION_CYCLES` per subtopic.
4. **Synthesizer** merges every approved subtopic into one structured report
   with a consolidated source list.
5. **Long-horizon memory** (SQLite) records every session's query, plan, and
   final report, and the CLI surfaces related past sessions before a new run
   starts. Graph-level state is also checkpointed via LangGraph's
   `MemorySaver`, so a run's progress isn't lost mid-flight.

## Stack

Python, LangGraph, LangChain, Groq LLM (`llama-3.3-70b-versatile` by default),
FAISS + sentence-transformers for RAG, DuckDuckGo for web search.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env  # then add your GROQ_API_KEY (free at console.groq.com)
```

Optionally drop `.txt` / `.md` files into `data/corpus/` to give the
researcher agent a local knowledge base to retrieve from in addition to web
search.

## Usage

```bash
python main.py "What are the tradeoffs between RAG and long-context LLMs?"
```

Pass `--session-id` to resume a specific prior session's checkpointed state.

## Project layout

```
deep_research_agent/
  agents/        planner, researcher, critic, synthesizer
  tools/         web_search (DuckDuckGo), rag (FAISS retrieval)
  graph.py       LangGraph StateGraph wiring the self-correction loop
  memory.py      SQLite-backed long-horizon memory across sessions
  state.py       shared graph state schema
  config.py      Groq LLM + settings
main.py          CLI entrypoint
tests/           unit tests for the graph's routing logic
```

## Tests

```bash
pytest
```
