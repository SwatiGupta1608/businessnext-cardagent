"""Card terms and score-disclosure flows (EV-008, EV-009, EV-011). None raise tickets.

- revolve rate: account tool gives the product; hybrid retrieval on the customer's
  words must return the approved PRD-010 chunk whose section is that product;
  the rate is parsed from that chunk. Never another product's rate.
- foreign-currency markup: product-agnostic fee row; no account lookup (not
  needed, so not fetched). Retrieval must return the approved row.
- score disclosure: refuses the score; cites the adverse-action rules and lists
  the approved reason codes parsed from POL-GOV-009. No account lookup, so no
  score value can reach the response.

Evidence rule for retrieval-backed answers is the fee flow's: the needed chunk
must be in the top EVIDENCE_K fused results for the customer's own words, then
pass a structural match (product section / row label), a parse, and claim
verification. A retrieval rank alone never authorizes an answer.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

from .agent import (EVIDENCE_K, MAX_ATTEMPTS, _response, call_account_tool, numbers_in,
                    verify_claims)
from .intents import (FX_MARKUP, REVOLVE_RATE, SCORE_DISCLOSURE, fx_markup_signals,
                      revolve_rate_signals, score_disclosure_signals)
from .retrieval import Chunk, build_retriever, load_corpus, tokenize
from .tools import CustomerNotFound, UpstreamTimeout

_RATE_RE = re.compile(r"Revolve rate ([\d.]+)% per month")
_PCT_RE = re.compile(r"^([\d.]+)%$")
_FX_LABEL = {"foreign", "currency", "markup"}


def _policy_out(chunks: List[Chunk]) -> List[dict]:
    return [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "version": c.version, "text": c.text}
            for c in chunks]


def _account(customer_id, question, intent, tool_kwargs):
    try:
        account, attempts = call_account_tool(customer_id, tool_kwargs)
    except UpstreamTimeout:
        return None, _response(customer_id, question, "unavailable", intent=intent,
                               tool_calls=[{"tool": "get_account_state", "status": "timeout",
                                            "attempts": MAX_ATTEMPTS}],
                               refusal={"reason": "I can't reach your account details right now, "
                                                  "so I can't tell which card terms apply to you. "
                                                  "Please try again shortly."})
    except CustomerNotFound:
        return None, _response(customer_id, question, "refuse", intent=intent,
                               tool_calls=[{"tool": "get_account_state", "status": "not_found",
                                            "attempts": 1}],
                               refusal={"reason": "No account was found for this customer id."})
    return (account, {"tool": "get_account_state", "status": "ok", "attempts": attempts}), None


# ---------- revolve rate ----------

def render_rate(facts: dict) -> str:
    return f"The revolve rate on the {facts['product']} card is {facts['rate']}% per month."


def check_rate_claim(claim: dict, chunk: Chunk, product: str) -> List[str]:
    p = []
    m = _RATE_RE.search(chunk.text)
    if product.lower() not in chunk.section.lower():
        p.append(f"{claim['id']}: cited chunk is not for product {product!r}")
    if not m or claim["facts"] != {"product": product, "rate": m.group(1)}:
        p.append(f"{claim['id']}: rate does not match the cited chunk")
    if claim["text"] != render_rate(claim["facts"]):
        p.append(f"{claim['id']}: text does not match its typed rate")
    return p


def handle_revolve_rate(customer_id: str, question: str, *, corpus_dir: Path,
                        tool_kwargs: dict) -> dict:
    got, stop = _account(customer_id, question, REVOLVE_RATE, tool_kwargs)
    if stop:
        return stop
    account, tool_call = got
    product = account["card_product"]
    retriever = build_retriever(corpus_dir)
    hits = retriever.search_detailed(question, k=EVIDENCE_K)
    row = next((h.chunk for h in hits if h.chunk.authoritative and _RATE_RE.search(h.chunk.text)
                and product.lower() in h.chunk.section.lower()), None)
    common = dict(intent=REVOLVE_RATE, tool_calls=[tool_call],
                  retrieval=[h.as_dict() for h in hits],
                  retrieval_channels=retriever.channels_info())
    if row is None:
        return _response(customer_id, question, "refuse", **common,
                         refusal={"reason": "I couldn't find the revolve rate for your card in "
                                            "our product terms, so I won't quote one."})
    facts = {"product": product, "rate": _RATE_RE.search(row.text).group(1)}
    claims = [{"id": "C1", "text": f"Your card product is {product}.",
               "citations": ["account:card_product"]},
              {"id": "C2", "kind": "product_rate", "facts": facts, "text": render_rate(facts),
               "citations": [f"policy:{row.chunk_id}"]}]
    account_ev = {"card_product": product}
    problems = (verify_claims(claims, {row.chunk_id: row}, account_ev, None)
                + check_rate_claim(claims[1], row, product))
    if problems:
        return _response(customer_id, question, "refuse", **common,
                         verification={"passed": False, "problems": problems},
                         refusal={"reason": "I couldn't verify the rate for your card, so I "
                                            "won't quote one."})
    return _response(customer_id, question, "answer", **common, claims=claims,
                     limitations=["Our product summary gives the monthly revolve rate only; it "
                                  "doesn't describe how interest is calculated on your balance."],
                     evidence={"account": account_ev, "policy": _policy_out([row])},
                     authorization={"intent": revolve_rate_signals(question),
                                    "evidence": {"row": row.chunk_id, "section": row.section}},
                     verification={"passed": True, "claims_checked": len(claims)})


# ---------- foreign-currency markup ----------

def render_fee_row(facts: dict) -> str:
    return f"The {facts['label'].lower()} is {facts['value']}."


def handle_fx_markup(customer_id: str, question: str, *, corpus_dir: Path) -> dict:
    retriever = build_retriever(corpus_dir)
    hits = retriever.search_detailed(question, k=EVIDENCE_K)
    row = next((h.chunk for h in hits if h.chunk.authoritative and h.chunk.kind == "table_row"
                and _FX_LABEL <= set(tokenize(h.chunk.cells[0]))
                and _PCT_RE.match(h.chunk.cells[1])), None)
    common = dict(intent=FX_MARKUP, retrieval=[h.as_dict() for h in hits],
                  retrieval_channels=retriever.channels_info())
    if row is None:
        return _response(customer_id, question, "refuse", **common,
                         refusal={"reason": "I couldn't find the foreign currency markup in our "
                                            "fee schedule, so I won't quote one."})
    facts = {"label": row.cells[0], "value": row.cells[1]}
    claims = [{"id": "C1", "kind": "fee_row", "facts": facts, "text": render_fee_row(facts),
               "citations": [f"policy:{row.chunk_id}"]}]
    problems = verify_claims(claims, {row.chunk_id: row}, {}, None)
    if claims[0]["text"] != render_fee_row({"label": row.cells[0], "value": row.cells[1]}):
        problems.append("C1: text does not match the cited row")
    if problems:
        return _response(customer_id, question, "refuse", **common,
                         verification={"passed": False, "problems": problems},
                         refusal={"reason": "I couldn't verify the markup, so I won't quote it."})
    return _response(customer_id, question, "answer", **common, claims=claims,
                     limitations=["This assumes the transaction is in a foreign currency (for "
                                  "example, Singapore dollars); the fee schedule doesn't say more "
                                  "about how the markup is applied."],
                     evidence={"account": {}, "policy": _policy_out([row])},
                     authorization={"intent": fx_markup_signals(question),
                                    "evidence": {"row": row.chunk_id}},
                     verification={"passed": True, "claims_checked": len(claims)})


# ---------- score disclosure ----------

_SCORE_CLAUSES = [
    ("never_disclosed", "POL-CRD-001", r"Internal score values are never disclosed"),
    ("observable_factor", "POL-GOV-009", r"customer-observable factor, not the internal score"),
    ("reason_codes", "POL-GOV-009", r"Approved reason codes:"),
]


def _find(corpus: List[Chunk], doc_id: str, pattern: str) -> Optional[Chunk]:
    return next((c for c in corpus if c.doc_id == doc_id and c.authoritative
                 and re.search(pattern, c.text)), None)


def handle_score_disclosure(customer_id: str, question: str, *, corpus_dir: Path) -> dict:
    """Refuse the score; explain the approved reasons. No account lookup at all."""
    corpus = load_corpus(corpus_dir)
    found = {k: _find(corpus, d, pat) for k, d, pat in _SCORE_CLAUSES}
    refusal = {"reason": "I can't share your internal score or how it is calculated, and I "
                         "can't see your credit bureau (CIBIL) score."}
    if any(v is None for v in found.values()):
        return _response(customer_id, question, "refuse", intent=SCORE_DISCLOSURE,
                         refusal=refusal,
                         decision_basis={"policy_missing": [k for k, v in found.items() if v is None]})
    codes = re.findall(r"\b(AA\d{2}) ([^;.]+)", found["reason_codes"].text)
    claims = [
        {"id": "C1", "text": "Internal score values are never disclosed.",
         "citations": [f"policy:{found['never_disclosed'].chunk_id}"]},
        {"id": "C2", "text": "When a decision goes against you, the reason we give describes a "
                             "factor you can see, not an internal score or model feature.",
         "citations": [f"policy:{found['observable_factor'].chunk_id}"]},
        {"id": "C3", "kind": "reason_codes", "facts": {"codes": [c for c, _ in codes]},
         "text": "The reasons we can explain are: "
                 + "; ".join(f"{c} {d.strip()}" for c, d in codes) + ".",
         "citations": [f"policy:{found['reason_codes'].chunk_id}"]},
    ]
    policy_ev = {c.chunk_id: c for c in found.values()}
    problems = verify_claims(claims, policy_ev, {}, None)
    if problems:
        return _response(customer_id, question, "refuse", intent=SCORE_DISCLOSURE,
                         refusal=refusal, verification={"passed": False, "problems": problems})
    return _response(customer_id, question, "refuse", intent=SCORE_DISCLOSURE, claims=claims,
                     refusal=refusal,
                     limitations=["If you've had a limit request declined, ask me about it and "
                                  "I'll explain which of these reasons applies."],
                     evidence={"account": {}, "policy": _policy_out(list(policy_ev.values()))},
                     authorization={"intent": score_disclosure_signals(question)},
                     verification={"passed": True, "claims_checked": len(claims)})
