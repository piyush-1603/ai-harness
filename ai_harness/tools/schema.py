"""Tool definitions sent to models that support native tool calling."""

from typing import Any

from ai_harness.common.types import ToolName

_STR = {"type": "string"}
_INT = {"type": "integer"}


def _tool(name: str, description: str, required: dict[str, Any], optional: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": required | (optional or {}),
                "required": list(required),
            },
        },
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    _tool(ToolName.SET_PLAN.value, "Record or replace your plan as short steps.", {"steps": {"type": "array", "items": _STR}}),
    _tool(ToolName.READ_FILE.value, "Read a file, optionally a 1-based line range.", {"path": _STR}, {"start_line": _INT, "end_line": _INT}),
    _tool(
        ToolName.EDIT_FILE.value,
        "Replace search_block with replace_block. search_block must be copied exactly, with its indentation, and match once.",
        {"path": _STR, "search_block": _STR, "replace_block": _STR},
    ),
    _tool(ToolName.WRITE_FILE.value, "Create or overwrite a file.", {"path": _STR, "content": _STR}),
    _tool(ToolName.RUN_BASH.value, "Run a shell command in the repository.", {"command": _STR}, {"timeout": _INT}),
    _tool(ToolName.RUN_TESTS.value, "Run the task's test command, or another one.", {}, {"test_command": _STR, "timeout": _INT}),
    _tool(ToolName.GIT_DIFF.value, "Show uncommitted changes.", {}, {"path": _STR}),
    _tool(ToolName.GIT_STATUS.value, "List changed files.", {}),
    _tool(ToolName.GREP_SEARCH.value, "Search file contents recursively.", {"query": _STR}, {"path": _STR}),
    _tool(ToolName.LIST_DIRECTORY.value, "List a directory.", {}, {"path": _STR}),
    _tool("complete", "Declare the task finished. The harness then verifies your changes.", {"message": _STR}),
]


def describe_tools() -> str:
    """Renders the same tools for models that answer in plain JSON."""
    lines = []
    for tool in TOOL_SCHEMAS:
        fn = tool["function"]
        params = fn["parameters"]
        args = ", ".join(
            f"{name}{'' if name in params['required'] else '?'}: {spec['type']}" for name, spec in params["properties"].items()
        )
        lines.append(f"- {fn['name']}({args}): {fn['description']}")
    return "\n".join(lines)
