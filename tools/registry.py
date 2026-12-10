"""Tool registry: the only door between the LLM and the data.

Each tool = a Pydantic argument model (the contract) + a Python function.
The registry:
  1. exposes JSON schemas so the LLM knows what it can call,
  2. validates the LLM's arguments before anything runs,
  3. converts failures into error messages the LLM can react to,
  4. can hide mutating tools (e.g. for a read-only run).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from pydantic import BaseModel, ValidationError

from tools.common import ToolError

MAX_RESULT_CHARS = 9000


@dataclass
class ToolDefinition:
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable[[Any, BaseModel], dict]
    mutating: bool = False

    def schema(self) -> dict:
        params = _inline_schema(self.args_model.model_json_schema())
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": params}}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' registered twice")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self, allow_mutating: bool = True) -> list[dict]:
        return [t.schema() for t in self._tools.values() if allow_mutating or not t.mutating]

    def execute(self, name: str, arguments: str | dict | None, ctx: Any, allow_mutating: bool = True) -> dict:
        """Run a tool for the LLM. Never raises: problems come back as {"error": ...}."""
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"Unknown tool '{name}'. Available: {self.names()}"}
        if tool.mutating and not allow_mutating:
            return {"error": f"Tool '{name}' modifies data and is not allowed in this run."}
        adjusted: list[str] = []
        try:
            raw = json.loads(arguments) if isinstance(arguments, str) and arguments.strip() else (arguments or {})
            try:
                args = tool.args_model.model_validate(raw)
            except ValidationError as e:
                # a number or list just over its limit is clamped (with a note) instead of costing a turn
                raw, adjusted = _clamp_to_limits(raw, e)
                if not adjusted:
                    raise
                args = tool.args_model.model_validate(raw)
        except json.JSONDecodeError as e:
            return {"error": f"Arguments are not valid JSON: {e}"}
        except ValidationError as e:
            return {"error": "Invalid arguments", "details": e.errors(include_url=False, include_context=False)[:6]}
        try:
            result = tool.func(ctx, args)
            if adjusted and isinstance(result, dict):
                result = {"arguments_adjusted": adjusted, **result}
            return result
        except ToolError as e:
            return {"error": str(e)}
        except Exception as e:  # a bug in a tool should not kill the agent run
            return {"error": f"Internal tool error: {type(e).__name__}: {e}"}

    def call(self, name: str, ctx: Any, **kwargs) -> dict:
        """Run a tool from Python (scripts, baselines). Raises on error."""
        result = self.execute(name, kwargs, ctx)
        if "error" in result:
            raise RuntimeError(f"{name} failed: {result}")
        return result


def _clamp_to_limits(raw: Any, error: ValidationError) -> tuple[Any, list[str]]:
    """Fix top-level arguments that only exceed a numeric bound or a maximum list length.
    Returns the corrected arguments and notes; no notes if anything else is wrong."""
    if not isinstance(raw, dict):
        return raw, []
    fixed, notes = dict(raw), []
    for err in error.errors(include_url=False):
        loc, ctx = err.get("loc", ()), err.get("ctx") or {}
        if len(loc) != 1 or loc[0] not in fixed:
            return raw, []
        name = loc[0]
        if err["type"] in ("less_than_equal", "less_than") and "le" in ctx:
            notes.append(f"{name}: {fixed[name]} -> {ctx['le']} (maximum)")
            fixed[name] = ctx["le"]
        elif err["type"] == "too_long" and "max_length" in ctx and isinstance(fixed[name], list):
            n = ctx["max_length"]
            notes.append(f"{name}: only the first {n} were used (maximum); not processed: {fixed[name][n:]}")
            fixed[name] = fixed[name][:n]
        else:
            return raw, []
    return fixed, notes


def serialize_result(result: dict, max_chars: int = MAX_RESULT_CHARS) -> str:
    text = json.dumps(result, default=_jsonable, ensure_ascii=False)
    if len(text) > max_chars:
        text = text[:max_chars] + ' ... [TRUNCATED: result too long. Use a smaller limit, offset, or narrower filters.]'
    return text


def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, BaseModel):
        return o.model_dump()
    return str(o)


def _inline_schema(schema: dict) -> dict:
    """Make Pydantic schemas portable across LLM providers.

    Some providers reject `$ref` and `anyOf: [X, null]`; we inline definitions and
    collapse Optional[X] to X (optional-ness is expressed by `required`). Auto-generated
    titles are removed to save tokens (the schema is sent on every turn).
    """
    defs = schema.pop("$defs", {})

    def resolve(node: Any, is_properties: bool = False) -> Any:
        if isinstance(node, list):
            return [resolve(x) for x in node]
        if not isinstance(node, dict):
            return node
        if is_properties:   # keys are field names: keep them all
            return {k: resolve(v) for k, v in node.items()}
        if "$ref" in node:
            return resolve(dict(defs[node["$ref"].split("/")[-1]]))
        if "anyOf" in node:
            non_null = [s for s in node["anyOf"] if s.get("type") != "null"]
            if len(non_null) == 1:
                rest = {k: v for k, v in node.items() if k != "anyOf"}
                return {**resolve(non_null[0]), **resolve(rest)}
        # drop Pydantic's auto-generated titles: they cost tokens and add nothing
        return {k: resolve(v, is_properties=(k == "properties")) for k, v in node.items()
                if not (k == "title" and isinstance(v, str))}

    return resolve(schema)
