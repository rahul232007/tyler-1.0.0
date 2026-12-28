"""TYLER / JARVIS Tool Registry — stateless global registry + isolated per-request registries."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.core.config import get_settings
from app.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)
settings = get_settings()

_registry: dict[str, BaseTool] = {}


class ToolRegistry:
    """Isolated tool registry (safe for per-request DB/user-bound tools)."""

    def __init__(self, initial_tools: dict[str, BaseTool] | None = None) -> None:
        self._tools: dict[str, BaseTool] = dict(initial_tools or {})

    def register(self, tool: BaseTool) -> None:
        if not tool.name:
            raise ValueError(f"Tool {type(tool).__name__} has no name.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def remove(self, name: str) -> None:
        self._tools.pop(name, None)

    def list_tools(self) -> list[dict[str, str]]:
        return [{"name": t.name, "description": t.description} for t in self._tools.values()]

    async def execute(self, name: str, **kwargs: Any) -> ToolResult:
        tool = self.get(name)
        if tool is None:
            return ToolResult(
                success=False,
                output=None,
                error=f"Tool '{name}' not found.",
                tool_name=name,
            )
        try:
            logger.info("Executing tool '%s' with %d arg(s).", name, len(kwargs))
            result = await asyncio.wait_for(
                tool.execute(**kwargs),
                timeout=settings.tool_timeout_seconds,
            )
            if not isinstance(result, ToolResult):
                result = ToolResult(success=True, output=result, tool_name=name)
            return result
        except asyncio.TimeoutError:
            logger.warning("Tool '%s' timed out after %.1fs", name, settings.tool_timeout_seconds)
            return ToolResult(
                success=False,
                output=None,
                error="Tool execution timed out.",
                tool_name=name,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Tool '%s' raised %s", name, type(exc).__name__)
            return ToolResult(
                success=False,
                output=None,
                error="Tool execution failed.",
                tool_name=name,
            )

    def get_description(self) -> str:
        if not self._tools:
            return ""
        lines = ["Available tools (use JSON format to call them):"]
        for tool in self._tools.values():
            lines.append(f"- {tool.name}: {tool.description}")
        lines.append(
            "\nTo use a tool, respond ONLY with JSON: "
            '{"tool": "tool_name", "args": {"param": "value"}}'
        )
        return "\n".join(lines)


def register_tool(tool: BaseTool) -> None:
    """Register a tool instance in the global stateless registry."""
    if not tool.name:
        raise ValueError(f"Tool {type(tool).__name__} has no name.")
    _registry[tool.name] = tool
    logger.debug("Tool registered: %s", tool.name)


def get_tool(name: str) -> BaseTool | None:
    """Return a registered tool by name from the global registry, or None."""
    return _registry.get(name)


def list_tools() -> list[dict[str, str]]:
    """Return description of all globally registered tools."""
    return [{"name": t.name, "description": t.description} for t in _registry.values()]


async def execute_tool(name: str, **kwargs: Any) -> ToolResult:
    """Execute a tool from the global registry with timeout & safe error handling."""
    return await ToolRegistry(_registry).execute(name, **kwargs)


def get_tools_description() -> str:
    """Return a formatted tool list from the global registry."""
    return ToolRegistry(_registry).get_description()
