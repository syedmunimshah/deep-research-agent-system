from __future__ import annotations

import argparse
import sys

from deep_research_agent.graph import run_research
from deep_research_agent.memory import LongHorizonMemory


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Autonomous deep research agent (LangGraph + Groq)."
    )
    parser.add_argument("query", help="The research question to investigate.")
    parser.add_argument(
        "--session-id",
        default=None,
        help="Reuse a session id to resume/checkpoint a prior run.",
    )
    args = parser.parse_args()

    memory = LongHorizonMemory()
    related = memory.find_related(args.query)
    if related:
        print(f"Found {len(related)} related prior session(s) in long-horizon memory:")
        for r in related:
            print(f"  - [{r['session_id'][:8]}] {r['query']}")
        print()

    result = run_research(args.query, session_id=args.session_id)

    print("\n" + "=" * 80)
    print(result["final_report"])
    print("=" * 80)


if __name__ == "__main__":
    sys.exit(main())
