"""Typed tool registry with automatic JSON schema generation and safe built-in tools."""

from __future__ import annotations

import ast
import inspect
import operator
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, get_type_hints

_TYPE_MAP = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval_math(expression: str) -> float:
    """Safely evaluates an arithmetic expression using AST parsing (no eval)."""

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large")
            return float(_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")

    tree = ast.parse(expression.strip(), mode="eval")
    return round(_eval(tree), 8)


def _schema_from_callable(fn: Callable[..., Any]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}

    properties: Dict[str, Any] = {}
    required: List[str] = []
    for name, param in sig.parameters.items():
        py_type = hints.get(name, str)
        json_type = _TYPE_MAP.get(py_type, "string")
        properties[name] = {"type": json_type}
        if param.default is inspect.Parameter.empty:
            required.append(name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


@dataclass(frozen=True)
class Tool:
    """Registered callable tool with JSON-schema metadata."""

    name: str
    description: str
    parameters: Dict[str, Any]
    fn: Callable[..., Any]

    def to_schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """Manages callable tools and dispatches validated invocations."""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> Callable[..., Any]:
        def _wrap(func: Callable[..., Any]) -> Callable[..., Any]:
            t_name = name or func.__name__
            t_desc = (description or inspect.getdoc(func) or "").strip()
            schema = _schema_from_callable(func)
            self._tools[t_name] = Tool(name=t_name, description=t_desc, parameters=schema, fn=func)
            return func

        return _wrap(fn) if fn is not None else _wrap

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> List[Dict[str, Any]]:
        return [t.to_schema() for t in self._tools.values()]

    def call(self, name: str, arguments: Dict[str, Any]) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"Unknown tool: {name!r}")
        if not isinstance(arguments, dict):
            raise TypeError("Tool arguments must be a JSON object")
        return tool.fn(**arguments)


def build_default_registry() -> ToolRegistry:
    """Returns a registry populated with safe built-in utility tools."""
    registry = ToolRegistry()

    @registry.register(name="calc", description="Safely evaluate an arithmetic expression.")
    def calc(expression: str) -> float:
        return safe_eval_math(expression)

    @registry.register(name="word_count", description="Count words and characters in a text snippet.")
    def word_count(text: str) -> Dict[str, int]:
        return {"words": len(text.split()), "chars": len(text)}

    @registry.register(name="extract_numbers", description="Extract all numeric values from text.")
    def extract_numbers(text: str) -> List[float]:
        return [float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", text)]

    return registry
