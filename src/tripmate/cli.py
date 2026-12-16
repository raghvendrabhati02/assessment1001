"""Command-line interface for TripMate."""

from __future__ import annotations

import argparse
import json
import sys

from tripmate.agent.orchestrator import create_agent
from tripmate.config import Settings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tripmate",
        description="TripMate - Agentic AI travel planning assistant",
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Single travel query to run. Omit to launch interactive chat mode.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Display the full reasoning and tool-call trace for each query.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output the full AgentResponse as formatted JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for single-query and interactive REPL execution."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        settings = Settings.from_env()
        agent = create_agent(settings=settings)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    if args.query:
        response = agent.run(args.query)
        if args.json:
            print(json.dumps(response.model_dump(), indent=2, ensure_ascii=False))
        else:
            print(f"\nTripMate:\n{response.answer}\n")
            if args.verbose:
                print("-" * 60)
                print(response.format_trace())
                print("-" * 60)
        return 0

    print("TripMate Interactive CLI (type 'exit' or 'quit' to stop)")
    supported = getattr(
        agent,
        "supported_destinations",
        ["Bangkok, Thailand", "Barcelona, Spain", "Reykjavik, Iceland", "Tokyo, Japan"],
    )
    print(f"Supported destination guides: {', '.join(supported)}\n")

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        response = agent.run(user_input)
        if args.json:
            print(json.dumps(response.model_dump(), indent=2, ensure_ascii=False))
        else:
            print(f"\nTripMate> {response.answer}\n")
            if args.verbose:
                print("-" * 60)
                print(response.format_trace())
                print("-" * 60)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
