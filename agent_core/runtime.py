"""Bounded ReAct / JSON tool-calling agent runtime with structured trace logging."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List

from .tools import ToolRegistry

# Model callable contract:
#   fn(messages: List[Dict[str, Any]], tool_schemas: List[Dict[str, Any]]) -> Dict[str, Any]
# Returning either:
#   {"thought": "...", "tool_call": {"name": "...", "arguments": {...}}}
# or:
#   {"thought": "...", "final_answer": "..."}
ModelCallable = Callable[[List[Dict[str, Any]], List[Dict[str, Any]]], Dict[str, Any]]


@dataclass(frozen=True)
class AgentStep:
    """Single recorded step in an agent execution trace."""

    step: int
    thought: str
    action: str | None
    arguments: Dict[str, Any] | None
    observation: Any | None
    latency_ms: float


@dataclass(frozen=True)
class AgentResult:
    """Final outcome and full execution trace for a completed agent run."""

    task: str
    status: str
    final_answer: str
    steps: List[AgentStep]
    total_latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "status": self.status,
            "final_answer": self.final_answer,
            "total_latency_ms": self.total_latency_ms,
            "steps": [asdict(s) for s in self.steps],
        }

    def save_trace(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


class AgentRuntime:
    """Executes a step-bounded Thought -> Action -> Observation loop."""

    def __init__(
        self,
        registry: ToolRegistry,
        model: ModelCallable,
        max_steps: int = 6,
    ) -> None:
        self.registry = registry
        self.model = model
        self.max_steps = max_steps

    def run(self, task: str) -> AgentResult:
        messages: List[Dict[str, Any]] = [{"role": "user", "content": task}]
        schemas = self.registry.schemas()
        trace: List[AgentStep] = []
        run_start = time.perf_counter()

        for step_idx in range(1, self.max_steps + 1):
            t0 = time.perf_counter()
            response = self.model(messages, schemas)
            thought = str(response.get("thought", "")).strip()

            if "final_answer" in response:
                elapsed = (time.perf_counter() - t0) * 1000.0
                trace.append(
                    AgentStep(
                        step=step_idx,
                        thought=thought,
                        action=None,
                        arguments=None,
                        observation=None,
                        latency_ms=round(elapsed, 3),
                    )
                )
                total = (time.perf_counter() - run_start) * 1000.0
                return AgentResult(
                    task=task,
                    status="completed",
                    final_answer=str(response["final_answer"]),
                    steps=trace,
                    total_latency_ms=round(total, 3),
                )

            tool_call = response.get("tool_call") or {}
            t_name = str(tool_call.get("name", ""))
            t_args = tool_call.get("arguments", {})

            try:
                observation: Any = self.registry.call(t_name, t_args)
            except Exception as exc:
                observation = {"error": f"{type(exc).__name__}: {exc}"}

            elapsed = (time.perf_counter() - t0) * 1000.0
            trace.append(
                AgentStep(
                    step=step_idx,
                    thought=thought,
                    action=t_name,
                    arguments=t_args if isinstance(t_args, dict) else {"raw": str(t_args)},
                    observation=observation,
                    latency_ms=round(elapsed, 3),
                )
            )
            messages.append(
                {
                    "role": "assistant",
                    "thought": thought,
                    "tool_call": {"name": t_name, "arguments": t_args},
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "name": t_name,
                    "content": json.dumps(observation),
                }
            )

        total = (time.perf_counter() - run_start) * 1000.0
        return AgentResult(
            task=task,
            status="max_steps_reached",
            final_answer="Unable to complete task within step budget.",
            steps=trace,
            total_latency_ms=round(total, 3),
        )
