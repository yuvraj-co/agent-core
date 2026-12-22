#!/usr/bin/env python3
"""CLI for inspecting registered tools and running ReAct agent traces."""

from __future__ import annotations

import argparse
import json

from agent_core import AgentRuntime, build_default_registry
from agent_core.demo import demo_planner


def cmd_tools(_args: argparse.Namespace) -> None:
    registry = build_default_registry()
    print(json.dumps(registry.schemas(), indent=2))


def cmd_run(args: argparse.Namespace) -> None:
    registry = build_default_registry()
    runtime = AgentRuntime(registry=registry, model=demo_planner, max_steps=args.max_steps)
    result = runtime.run(args.task)
    if args.trace:
        result.save_trace(args.trace)
        print(f"[agent-core] saved trace -> {args.trace}")

    print(f"Status : {result.status} ({len(result.steps)} steps, {result.total_latency_ms:.2f}ms)")
    for step in result.steps:
        print(f"  step {step.step}: {step.thought}")
        if step.action:
            print(f"    -> call {step.action}({json.dumps(step.arguments)}) => {step.observation}")
    print(f"Answer : {result.final_answer}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent-core", description="Zero-dep ReAct agent runtime CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tools = sub.add_parser("tools", help="Print JSON schemas of registered tools")
    p_tools.set_defaults(func=cmd_tools)

    p_run = sub.add_parser("run", help="Run the demo multi-step agent on a task")
    p_run.add_argument("task")
    p_run.add_argument("--max-steps", type=int, default=6)
    p_run.add_argument("--trace", default="runs/agent_trace.json")
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
