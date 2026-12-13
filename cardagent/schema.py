"""Validate responses against response.schema.json without a runtime dependency.

Supports the JSON Schema keywords the schema uses: type, enum, const, pattern,
minLength, minimum, required, properties, additionalProperties, propertyNames,
items, minItems, allOf, if/then. The tests cross-check this validator against
the reference `jsonschema` library when it is installed (CI installs it).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import List

SCHEMA_PATH = Path(__file__).resolve().parent / "response.schema.json"
_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


@lru_cache(maxsize=1)
def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _is_type(v, t: str) -> bool:
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return isinstance(v, _TYPES[t]) and not (t != "boolean" and isinstance(v, bool))


def _validate(v, s: dict, path: str, out: List[str]) -> None:
    if "type" in s:
        ts = s["type"] if isinstance(s["type"], list) else [s["type"]]
        if not any(_is_type(v, t) for t in ts):
            out.append(f"{path}: expected {'/'.join(ts)}, got {type(v).__name__}")
            return
    if "enum" in s and v not in s["enum"]:
        out.append(f"{path}: {v!r} not in enum")
    if "const" in s and v != s["const"]:
        out.append(f"{path}: expected {s['const']!r}")
    if isinstance(v, str):
        if "pattern" in s and not re.search(s["pattern"], v):
            out.append(f"{path}: {v!r} does not match {s['pattern']}")
        if len(v) < s.get("minLength", 0):
            out.append(f"{path}: shorter than {s['minLength']}")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and "minimum" in s and v < s["minimum"]:
        out.append(f"{path}: below minimum {s['minimum']}")
    if isinstance(v, dict):
        for k in s.get("required", []):
            if k not in v:
                out.append(f"{path}: missing required {k!r}")
        props = s.get("properties", {})
        for k, sub in props.items():
            if k in v:
                _validate(v[k], sub, f"{path}.{k}", out)
        extra = [k for k in v if k not in props]
        ap = s.get("additionalProperties", True)
        if ap is False and extra:
            out.append(f"{path}: unexpected properties {sorted(extra)}")
        elif isinstance(ap, dict):
            for k in extra:
                _validate(v[k], ap, f"{path}.{k}", out)
        if "propertyNames" in s:
            for k in v:
                _validate(k, s["propertyNames"], f"{path}[name {k!r}]", out)
    if isinstance(v, list):
        if len(v) < s.get("minItems", 0):
            out.append(f"{path}: fewer than {s['minItems']} items")
        if "items" in s:
            for i, item in enumerate(v):
                _validate(item, s["items"], f"{path}[{i}]", out)
    for sub in s.get("allOf", []):
        _validate(v, sub, path, out)
    if "if" in s:
        probe: List[str] = []
        _validate(v, s["if"], path, probe)
        if not probe and "then" in s:
            _validate(v, s["then"], path, out)


def validate_response(response: dict) -> List[str]:
    """[] when valid, else human-readable problems (paths, never values of account data)."""
    out: List[str] = []
    _validate(response, load_schema(), "$", out)
    return out
