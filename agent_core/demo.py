"""Deterministic demo planner demonstrating multi-step tool-calling without API keys."""

from __future__ import annotations

import json
from typing import Any, Dict, List


def demo_planner(messages: List[Dict[str, Any]], tool_schemas: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Simple rule-based planner that extracts numbers, computes average, and answers."""
    tool_names = {t["name"] for t in tool_schemas}
    task = messages[0]["content"]
    tool_msgs = [m for m in messages if m.get("role") == "tool"]

    if not tool_msgs and "extract_numbers" in tool_names:
        return {
            "thought": "Extract all numeric values mentioned in the user task first.",
            "tool_call": {"name": "extract_numbers", "arguments": {"text": task}},
        }

    if len(tool_msgs) == 1 and "calc" in tool_names:
        nums = json.loads(tool_msgs[0]["content"])
        if nums:
            expr = f"({' + '.join(str(n) for n in nums)}) / {len(nums)}"
            return {
                "thought": f"Compute the arithmetic mean of {nums} using calc.",
                "tool_call": {"name": "calc", "arguments": {"expression": expr}},
            }
        return {"thought": "No numbers found to aggregate.", "final_answer": "No numeric values detected."}

    avg = json.loads(tool_msgs[-1]["content"])
    return {
        "thought": "Combine extracted values and calculated mean into a concise final answer.",
        "final_answer": f"The mean of the values in your task is {avg}.",
    }
