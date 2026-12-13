"""Redacted per-request traces.

One trace per service.answer call. Instrumented code calls span(...) around a
retrieval, a tool call or a model call; when no trace is active (unit tests
calling a flow directly) span() is a no-op.

Redaction rule: a trace holds identifiers and measurements only, never values.
- customer id   -> customer_ref: sha256 prefix (not reversible by reading the trace)
- question      -> question_sha256 prefix and length; the text is not stored
- account data  -> never: only field NAMES that were cited
- claims        -> claim ids and citation refs; claim text is not stored
- tool errors   -> exception class / status, never the message
- ticket        -> request id and queue; not the summary
Token counts are recorded when a model call reports them, else null.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

TRACE_SCHEMA_VERSION = "1"
_current: contextvars.ContextVar = contextvars.ContextVar("cardagent_trace", default=None)


def _ref(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def new_request_id() -> str:
    return "req_" + uuid.uuid4().hex[:16]


class Trace:
    def __init__(self, request_id: str):
        self.request_id = request_id
        self.started = time.perf_counter()
        self.spans = []
        self.errors = []
        self.model = {"used": None, "prompt_version": None, "mode": None,
                      "fallback_reason": None, "input_tokens": None, "output_tokens": None}

    def add_span(self, name: str, ms: float, status: str, **attrs) -> None:
        self.spans.append({"name": name, "ms": round(ms, 2), "status": status, **attrs})
        if status not in ("ok",):
            self.errors.append({"name": name, "status": status, **{k: v for k, v in attrs.items()
                                                                   if k in ("error", "attempt")}})


@contextmanager
def active(request_id: Optional[str] = None):
    t = Trace(request_id or new_request_id())
    token = _current.set(t)
    try:
        yield t
    finally:
        _current.reset(token)


def current() -> Optional[Trace]:
    return _current.get()


@contextmanager
def span(name: str, **attrs):
    """Times the block. The block may set rec['status'] and add safe attrs to rec.
    An exception is recorded by class name only and re-raised."""
    t = _current.get()
    rec = {"status": "ok", **attrs}
    start = time.perf_counter()
    try:
        yield rec
    except Exception as e:
        rec["status"] = rec.get("status") if rec.get("status") != "ok" else "error"
        rec["error"] = e.__class__.__name__
        raise
    finally:
        if t is not None:
            status = rec.pop("status")
            t.add_span(name, (time.perf_counter() - start) * 1000, status, **rec)


def finish(t: Trace, customer_id: str, question: str, result: dict) -> dict:
    receipt = result.get("service_request") or {}
    return {
        "trace_schema": TRACE_SCHEMA_VERSION,
        "request_id": t.request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "customer_ref": _ref(customer_id),
        "question_sha256": _ref(question),
        "question_chars": len(question),
        "as_of": result.get("as_of"),
        "intent": result.get("intent"),
        "outcome": result.get("outcome"),
        "verification_passed": (result.get("verification") or {}).get("passed"),
        "claims": [{"id": c["id"], "kind": c.get("kind"), "citations": c["citations"]}
                   for c in result.get("claims", [])],
        "account_fields_cited": sorted((result.get("evidence") or {}).get("account", {})),
        "policy_chunks": [p["chunk_id"] for p in (result.get("evidence") or {}).get("policy", [])],
        "retrieved_chunks": [h.get("chunk_id") for h in result.get("retrieval", [])],
        "reason_codes": result.get("reason_codes", []),
        "ticket": ({"request_id": receipt.get("request_id"), "queue": receipt.get("queue")}
                   if receipt else None),
        "spans": t.spans,
        "tool_errors": t.errors,
        "prompt_version": t.model["prompt_version"],
        "model_used": t.model["used"],
        "composer_mode": t.model["mode"],
        "model_fallback_reason": t.model["fallback_reason"],
        "input_tokens": t.model["input_tokens"],
        "output_tokens": t.model["output_tokens"],
        "total_ms": round((time.perf_counter() - t.started) * 1000, 2),
    }


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
