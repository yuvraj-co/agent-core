"""agent-core: Zero-dependency ReAct & tool-calling AI agent runtime in pure Python."""

from .runtime import AgentResult, AgentRuntime, AgentStep
from .tools import Tool, ToolRegistry, build_default_registry, safe_eval_math

__all__ = [
    "Tool",
    "ToolRegistry",
    "build_default_registry",
    "safe_eval_math",
    "AgentStep",
    "AgentResult",
    "AgentRuntime",
]
__version__ = "0.1.0"
