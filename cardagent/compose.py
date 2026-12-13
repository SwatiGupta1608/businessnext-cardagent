"""Customer reply rendering: deterministic text, optional model presentation choice.

Every word the customer reads comes from code: verified claim texts, the refusal
reason, notices (including ticket confirmations), and fixed opening lines. The
optional model chooses presentation only:

    {"opening": <one of the openings allowed for this outcome>,
     "layout":  "paragraph" | "list"}

Anything else (free text, extra keys, an opening not allowed for the outcome)
is rejected and the deterministic reply is used. The rendered reply is then
re-checked to contain every verified text verbatim.

Why: a free-text rewrite can change meaning without changing any number
("below" -> "above"); a regression test pins this (tests/test_m8_model_safety.py).

Off by default. Enable with CARDAGENT_MODEL=<model id> (or --model) and the
optional SDK (requirements-model.txt). The model is sent only the outcome, the
number of facts and notices, whether there is a refusal, and the allowed
options: no customer id, question, account data, facts or policy text.

Fallback reasons (response + trace): model_disabled, sdk_not_installed,
client_error:<class>, api_error:<class>, refusal, truncated, invalid_choice,
render_check_failed.
"""
from __future__ import annotations

import json
import os
import re
from typing import List, Optional, Tuple

from . import trace

PROMPT_VERSION = "compose-v2-presentation"
DEFAULT_MODEL = "claude-opus-5-5"

OPENINGS = {
    "none": "",
    "thanks": "Thanks for your question.",
    "noted": "Thanks for letting us know.",
    "sorry": "I'm sorry I can't help with everything you asked.",
}
ALLOWED_OPENINGS = {
    "answer": ("none", "thanks"),
    "no_action": ("none", "noted"),
    "raise_request": ("none", "noted", "thanks"),
    "decline_with_reason": ("none", "thanks", "sorry"),
    "refuse": ("none", "thanks", "sorry"),
    "unavailable": ("none", "sorry"),
}
LAYOUTS = ("paragraph", "list")

SYSTEM_PROMPT = (
    "You choose presentation options for a bank card-service reply that is written "
    "elsewhere. You do not see or write its content. Return only a JSON object with "
    "exactly two keys: \"opening\" (one of allowed_openings) and \"layout\" (one of "
    "allowed_layouts). Prefer \"list\" when there are three or more facts, \"sorry\" only "
    "when the customer is not getting what they asked for, and \"none\" when unsure.")

_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CODE_RE = re.compile(r"\b(?:AA\d{2}|SR-\d+|POL-[A-Z]+-\d+)\b")


def _numbers(text: str) -> set:
    return {m.replace(",", "") for m in _NUM_RE.findall(_CODE_RE.sub(" ", text))}


def verified_texts(result: dict) -> List[str]:
    parts = ([result["refusal"]["reason"]] if result.get("refusal") else [])
    parts += [c["text"] for c in result.get("claims", [])]
    parts += list(result.get("limitations", []))
    return [p.strip() for p in parts if p and p.strip()]


def render(result: dict, opening: str = "none", layout: str = "paragraph") -> str:
    """Code-only rendering. Order is fixed: opening, refusal, facts, notices."""
    head = [OPENINGS[opening]] if OPENINGS[opening] else []
    refusal = [result["refusal"]["reason"].strip()] if result.get("refusal") else []
    facts = [c["text"].strip() for c in result.get("claims", [])]
    notices = [n.strip() for n in result.get("limitations", []) if n.strip()]
    if layout == "list" and facts:
        lead = " ".join(head + refusal)
        body = "\n".join(f"- {f}" for f in facts)
        tail = " ".join(notices)
        return "\n".join(p for p in (lead, body, tail) if p)
    return " ".join(head + refusal + facts + notices)


def deterministic_reply(result: dict) -> str:
    return render(result)


def model_input(result: dict) -> dict:
    """The only data a model sees: no customer data, facts or policy text."""
    return {"outcome": result["outcome"],
            "fact_count": len(result.get("claims", [])),
            "notice_count": len(result.get("limitations", [])),
            "has_refusal": bool(result.get("refusal")),
            "allowed_openings": list(ALLOWED_OPENINGS[result["outcome"]]),
            "allowed_layouts": list(LAYOUTS)}


def parse_choice(text: str, outcome: str) -> Optional[dict]:
    """The model's choice, or None if it is anything other than an allowed choice."""
    try:
        choice = json.loads(text.strip())
    except (ValueError, AttributeError):
        return None
    if not isinstance(choice, dict) or set(choice) != {"opening", "layout"}:
        return None
    if choice["opening"] not in ALLOWED_OPENINGS[outcome] or choice["layout"] not in LAYOUTS:
        return None
    return choice


def render_check(reply: str, result: dict) -> List[str]:
    """Defence in depth: every verified text verbatim, nothing numeric added."""
    problems = [f"missing verified text: {t[:40]!r}" for t in verified_texts(result)
                if t not in reply]
    if _numbers(reply) != _numbers(" ".join(verified_texts(result))):
        problems.append("numbers differ from the verified texts")
    return problems


def _make_client():
    import anthropic  # optional dependency
    return anthropic.Anthropic(max_retries=1, timeout=20.0)


def compose(result: dict, *, model: Optional[str] = None, client=None) -> Tuple[str, dict]:
    """(reply, composer_info). Never raises: any failure gives the deterministic reply."""
    reference = deterministic_reply(result)
    if model is None:                       # not specified: read the environment
        model = os.environ.get("CARDAGENT_MODEL") or None
    model = model or None                   # "" / False: explicitly disabled
    info = {"mode": "deterministic", "model": None, "prompt_version": PROMPT_VERSION,
            "fallback_reason": None}
    t = trace.current()

    def fallback(reason: str):
        info["fallback_reason"] = reason
        if t:
            t.model.update(mode="deterministic", fallback_reason=reason,
                           prompt_version=PROMPT_VERSION)
        return reference, info

    if not model:
        return fallback("model_disabled")
    with trace.span("model_compose", model=model, prompt_version=PROMPT_VERSION) as rec:
        if client is None:
            try:
                client = _make_client()
            except ImportError:
                rec["status"] = "sdk_not_installed"
                return fallback("sdk_not_installed")
            except Exception as e:
                rec["status"], rec["error"] = "client_error", e.__class__.__name__
                return fallback(f"client_error:{e.__class__.__name__}")
        try:
            resp = client.beta.messages.create(
                model=model, max_tokens=1024, system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": json.dumps(model_input(result))}],
                output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        except Exception as e:
            rec["status"], rec["error"] = "api_error", e.__class__.__name__
            return fallback(f"api_error:{e.__class__.__name__}")
        usage = getattr(resp, "usage", None)
        served_by = getattr(resp, "model", None) or model
        if t:
            t.model.update(used=served_by, prompt_version=PROMPT_VERSION,
                           input_tokens=getattr(usage, "input_tokens", None),
                           output_tokens=getattr(usage, "output_tokens", None))
        stop = getattr(resp, "stop_reason", None)
        if stop == "refusal":
            rec["status"] = "refusal"
            return fallback("refusal")
        if stop == "max_tokens":
            rec["status"] = "truncated"
            return fallback("truncated")
        text = " ".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        choice = parse_choice(text, result["outcome"])
        if choice is None:
            rec["status"] = "invalid_choice"
            return fallback("invalid_choice")
        reply = render(result, choice["opening"], choice["layout"])
        if render_check(reply, result):
            rec["status"] = "render_check_failed"
            return fallback("render_check_failed")
        rec.update(opening=choice["opening"], layout=choice["layout"])
    info.update(mode="model", model=served_by)
    if t:
        t.model.update(mode="model")
    return reply, info
