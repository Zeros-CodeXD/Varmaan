"""CLI runner for Varmaan Phase 1 coding agent."""

from __future__ import annotations

import argparse
import sys

from .agent import OpenAICompatClient, VarmaanAgent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Varmaan Agentic Coding CLI")
    parser.add_argument("--repo", default=".", help="Workspace repository path")
    parser.add_argument("--task", required=True, help="Coding or debugging instruction")
    parser.add_argument("--verify", default=None, help="Optional test/check command to verify completion")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint (default: Ollama localhost)")
    parser.add_argument("--model", default=None, help="Model name (e.g. gpt-oss:20b, qwen3:4b, qwen2.5-coder:7b)")
    parser.add_argument("--api-key", default=None, help="API key if using remote server")
    parser.add_argument("--max-steps", type=int, default=16, help="Maximum agent turns")
    parser.add_argument("--review-passes", type=int, default=0, help="Optional extra review passes after verified completion")
    parser.add_argument("--web", action="store_true", help="Enable SSRF-hardened live web_search and web_fetch tools")
    parser.add_argument(
        "--save-trajectory",
        default="trajectories/verified_runs.jsonl",
        help="Path to append JSONL trajectory logs",
    )
    args = parser.parse_args(argv)

    client = OpenAICompatClient(base_url=args.base_url, model=args.model, api_key=args.api_key)
    agent = VarmaanAgent(
        workspace=args.repo,
        chat_fn=lambda msgs, tools: client.chat(msgs, tools=tools),
        max_steps=args.max_steps,
        trajectory_path=args.save_trajectory,
        review_passes=args.review_passes,
        allow_web=args.web,
    )
    res = agent.run(args.task, verify_command=args.verify)
    print(f"SUCCESS={res.success} STEPS={res.steps_used} TOOL_CALLS={res.tool_calls_made}")
    if res.final_message:
        print("\n" + res.final_message)
    return 0 if res.success else 1


if __name__ == "__main__":
    sys.exit(main())
