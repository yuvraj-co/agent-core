# agent-core

A zero-dependency **ReAct & Tool-Calling AI Agent Runtime** in pure Python.

Provides a typed `@register` tool registry with automatic **JSON Schema generation**, a safe AST arithmetic evaluator (no `eval()`), a step-bounded **Thought → Action → Observation** execution loop with error recovery, and structured JSON trace logging.

## Quickstart

```bash
# Run unit tests
python3 -m unittest discover -s tests -v

# Inspect auto-generated tool schemas
python3 cli.py tools

# Run a multi-step tool-calling agent trace
python3 cli.py run "Find the average of latencies 120, 180, and 300 ms."
```
