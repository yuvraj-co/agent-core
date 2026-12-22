"""Unit tests for agent-core tool registry, safe math eval, and ReAct runtime."""

from __future__ import annotations

import unittest

from agent_core import AgentRuntime, build_default_registry, safe_eval_math
from agent_core.demo import demo_planner


class TestAgentCore(unittest.TestCase):
    def test_safe_eval_math(self) -> None:
        self.assertEqual(safe_eval_math("(10 + 20 + 30) / 3"), 20.0)
        self.assertEqual(safe_eval_math("2 ** 5 - 4"), 28.0)
        with self.assertRaises(ValueError):
            safe_eval_math("__import__('os').system('echo nope')")

    def test_schema_generation(self) -> None:
        registry = build_default_registry()
        schemas = {s["name"]: s for s in registry.schemas()}
        self.assertIn("calc", schemas)
        self.assertEqual(schemas["calc"]["parameters"]["required"], ["expression"])
        self.assertEqual(schemas["calc"]["parameters"]["properties"]["expression"]["type"], "string")

    def test_multi_step_react_loop(self) -> None:
        registry = build_default_registry()
        runtime = AgentRuntime(registry=registry, model=demo_planner, max_steps=5)
        result = runtime.run("Find the average of latencies 120, 180, and 300 ms.")
        self.assertEqual(result.status, "completed")
        self.assertEqual(len(result.steps), 3)
        self.assertIn("200.0", result.final_answer)

    def test_tool_error_recovery_and_max_steps(self) -> None:
        registry = build_default_registry()

        def bad_model(_msgs, _schemas):
            return {"thought": "try missing tool", "tool_call": {"name": "nonexistent", "arguments": {}}}

        runtime = AgentRuntime(registry=registry, model=bad_model, max_steps=2)
        result = runtime.run("loop forever")
        self.assertEqual(result.status, "max_steps_reached")
        self.assertEqual(len(result.steps), 2)
        self.assertIn("error", result.steps[0].observation)


if __name__ == "__main__":
    unittest.main()
