"""Milestone 1: answer an annual-fee waiver question from account state + policy.

Flow: scope check -> get_account_state -> retrieve the waiver row for the
customer's product -> parse the threshold from that row -> build a typed
comparison in code and validate it -> render cited claims -> verify every claim
against its cited evidence -> answer or refuse.
"""
from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Dict, List, Optional

from . import trace
from .retrieval import CORPUS_DIR, Chunk, build_retriever, tokenize
from .intents import annual_fee_signals, is_annual_fee_question
from .tools import CustomerNotFound, UpstreamTimeout, get_account_state

INTENT = "annual_fee_waiver_check"
OUT_OF_SCOPE = "out_of_scope"
MAX_ATTEMPTS = 2  # one retry on UpstreamTimeout
EVIDENCE_K = 5    # fused results searched for the waiver row

_WAIVER_RE = re.compile(r"waived on spend of\s+([\d,]+)", re.IGNORECASE)
_DOC_ID_RE = re.compile(r"\b(?:POL-[A-Z]+|SR)-\d+\b")  # ids are not figures
_NUMBER_RE = re.compile(r"\d[\d,]*")

BELOW, AT_OR_ABOVE = "below", "at_or_above"
COMPARISON_KIND = "waiver_comparison"
COMPARISON_KEYS = ("spend", "threshold", "gap", "relation")
GAP_REF = "computed:waiver_gap"
SPEND_REF = "account:card_year_spend"
# Wording that makes a claim a comparison, whatever it is labelled.
_COMPARATIVE_RE = re.compile(
    r"\b(below|above|exceed\w*|meets?|met|under|over|short|less|more|higher|lower)\b",
    re.IGNORECASE)

LIMITATION = ("The account record does not show the fee period or the charge history, "
              "so this compares your recorded card-year spend with the waiver threshold "
              "only; it does not confirm whether a particular fee charge was correct.")


# ---------- helpers ----------

def format_inr(n: int) -> str:
    """Indian digit grouping: 162000 -> ₹1,62,000."""
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        s = ",".join(groups + [tail])
    return ("-" if n < 0 else "") + "₹" + s


def numbers_in(text: str) -> set:
    text = _DOC_ID_RE.sub("", text)
    return {int(m.replace(",", "")) for m in _NUMBER_RE.findall(text)}


def parse_threshold(row: Chunk) -> Optional[int]:
    m = _WAIVER_RE.search(row.cells[1] if len(row.cells) > 1 else row.text)
    return int(m.group(1).replace(",", "")) if m else None


def is_fee_waiver_question(question: str) -> bool:
    """Intent check only (see intents.py); evidence is checked in the flow."""
    return is_annual_fee_question(question)


def select_waiver_row(hits, product: str) -> Optional[Chunk]:
    """Pick the authoritative table row for *this* product's annual fee.

    Never falls back to another product's row: a Classic threshold must not be
    used to answer a Signature customer.
    """
    want = {"annual", "fee", product.lower()}
    for chunk, _score in hits:
        if chunk.kind != "table_row" or not chunk.authoritative:
            continue
        label = set(re.findall(r"[a-z]+", chunk.cells[0].lower()))
        if want <= label:
            return chunk
    return None


def call_account_tool(customer_id: str, tool_kwargs: dict):
    attempts = 0
    while True:
        attempts += 1
        with trace.span("get_account_state", attempt=attempts) as rec:   # one span per attempt
            try:
                return get_account_state(customer_id, **tool_kwargs), attempts
            except UpstreamTimeout:
                rec["status"], rec["error"] = "timeout", "UpstreamTimeout"
                if attempts >= MAX_ATTEMPTS:
                    raise UpstreamTimeout(f"failed after {attempts} attempts") from None
            except CustomerNotFound:
                rec["status"] = "not_found"
                raise


# ---------- typed comparison ----------

def expected_relation(spend: int, threshold: int) -> str:
    return BELOW if spend < threshold else AT_OR_ABOVE


def make_comparison(spend: int, threshold: int) -> dict:
    return {"spend": spend, "threshold": threshold,
            "gap": abs(threshold - spend), "relation": expected_relation(spend, threshold)}


def validate_comparison(cmp: dict, spend: int, threshold: int) -> List[str]:
    """Check a typed comparison against the typed evidence values."""
    problems = []
    missing = [k for k in COMPARISON_KEYS if k not in cmp]
    if missing:
        return [f"comparison is missing {missing}"]
    if not all(isinstance(cmp[k], int) and not isinstance(cmp[k], bool)
               for k in ("spend", "threshold", "gap")):
        return ["comparison values are not integers"]
    if cmp["spend"] != spend:
        problems.append("comparison spend does not match account evidence")
    if cmp["threshold"] != threshold:
        problems.append("comparison threshold does not match policy evidence")
    if cmp["gap"] != abs(threshold - spend):
        problems.append("comparison gap does not recompute")
    if cmp.get("relation") != expected_relation(spend, threshold):
        problems.append(f"comparison relation {cmp.get('relation')!r} is wrong for "
                        f"spend {spend} vs threshold {threshold}")
    return problems


def render_comparison(cmp: dict) -> str:
    t, g = format_inr(cmp["threshold"]), format_inr(cmp["gap"])
    if cmp["relation"] == BELOW:
        return f"That is {g} below the {t} waiver threshold."
    if cmp["gap"] == 0:
        return f"That meets the {t} waiver threshold exactly."
    return f"That is {g} above the {t} waiver threshold."


def stated_relation(text: str) -> Optional[str]:
    """The relation the wording asserts, or None if absent or ambiguous."""
    t = text.lower()
    below = bool(re.search(r"\b(below|under|short|less|lower)\b", t))
    above = bool(re.search(r"\b(above|over|exceed\w*|meets?|met|more|higher)\b", t))
    if below == above:
        return None
    return BELOW if below else AT_OR_ABOVE


def is_comparison_claim(claim: dict) -> bool:
    """A claim is a comparison if labelled so, if it cites the computed gap, or
    if its wording compares. Removing the label alone cannot dodge the checks."""
    return (claim.get("kind") == COMPARISON_KIND
            or GAP_REF in claim.get("citations", [])
            or bool(_COMPARATIVE_RE.search(claim.get("text", ""))))


def check_comparison_claim(c: dict, policy_ev: Dict[str, Chunk],
                           account_ev: dict, computed: Optional[dict]) -> List[str]:
    """Requirements for the waiver comparison claim:
    - carries a typed comparison {spend, threshold, gap, relation}
    - cites the exact policy row and account field used in the calculation,
      and the computed gap
    - the typed values agree with that evidence, and the wording neither
      contradicts the typed relation nor differs from its rendering
    """
    cid, problems = c["id"], []
    threshold_ref = ((computed or {}).get("inputs") or {}).get("threshold_ref")
    if not threshold_ref:
        return [f"{cid}: comparison has no recorded calculation inputs"]

    required = {f"policy:{threshold_ref}", SPEND_REF, GAP_REF}
    missing_refs = sorted(required - set(c.get("citations", [])))
    if missing_refs:
        problems.append(f"{cid}: missing required citation(s) {missing_refs}")

    row = policy_ev.get(threshold_ref)
    product = account_ev.get("card_product", "")
    if row is None:
        return problems + [f"{cid}: calculation row {threshold_ref} was not retrieved"]
    if product.lower() not in re.findall(r"[a-z]+", row.cells[0].lower() if row.cells else ""):
        problems.append(f"{cid}: calculation row {threshold_ref} is not for product {product!r}")
    threshold = parse_threshold(row)
    spend = account_ev.get("card_year_spend")
    if threshold is None or not isinstance(spend, int):
        return problems + [f"{cid}: comparison has no evidence to check against"]

    cmp = c.get("comparison")
    if not isinstance(cmp, dict):
        return problems + [f"{cid}: missing typed comparison object"]
    typed = validate_comparison(cmp, spend, threshold)
    problems += [f"{cid}: {p}" for p in typed]
    if typed:
        return problems
    if stated_relation(c["text"]) != cmp["relation"]:
        problems.append(f"{cid}: wording contradicts comparison relation {cmp['relation']!r}")
    if c["text"] != render_comparison(cmp):
        problems.append(f"{cid}: text does not match its typed comparison")
    return problems


# ---------- verification ----------

def verify_claims(claims: List[dict], policy_ev: Dict[str, Chunk],
                  account_ev: dict, computed: Optional[dict],
                  tool_ev: Optional[Dict[str, dict]] = None,
                  retrieval_ev: Optional[Dict[str, dict]] = None) -> List[str]:
    """Return a list of problems; empty means every claim is grounded.

    - each citation must point at evidence gathered in this turn
    - every number in a claim must appear in the evidence it cites
    - computed values are recomputed from the cited inputs, not trusted
    - a comparison claim's typed relation is checked against the evidence, and
      its text must be exactly what that typed comparison renders to
    - a tool citation (tool:raise_service_request#SR-…) must name a receipt
      returned in this turn, and the claim must state that receipt's id and queue
    - a retrieval citation must name a check recorded in this turn
    """
    tool_ev, retrieval_ev = tool_ev or {}, retrieval_ev or {}
    problems = []
    row = policy_ev.get((computed or {}).get("inputs", {}).get("threshold_ref", ""))
    threshold = parse_threshold(row) if row else None
    spend = account_ev.get("card_year_spend")

    for c in claims:
        allowed = set()
        if not c["citations"]:
            problems.append(f"{c['id']}: no citation")
        for ref in c["citations"]:
            kind, _, key = ref.partition(":")
            if kind == "account":
                if key not in account_ev:
                    problems.append(f"{c['id']}: unknown account field {key}")
                    continue
                if isinstance(account_ev[key], int):
                    allowed.add(account_ev[key])
            elif kind == "computed":
                if key != "waiver_gap" or not computed or key not in computed:
                    problems.append(f"{c['id']}: unknown computed value {key}")
                    continue
                if threshold is None or spend is None or computed[key] != abs(threshold - spend):
                    problems.append(f"{c['id']}: computed {key} does not recompute")
                    continue
                allowed.add(computed[key])
            elif kind == "policy":
                if key not in policy_ev:
                    problems.append(f"{c['id']}: policy chunk {key} was not retrieved")
                    continue
                allowed |= numbers_in(policy_ev[key].text)
            elif kind == "tool":
                name, _, rid = key.partition("#")
                receipt = tool_ev.get(rid)
                if name != "raise_service_request" or receipt is None:
                    problems.append(f"{c['id']}: no receipt for {ref} in this turn")
                    continue
                if rid not in c["text"] or receipt["queue"] not in c["text"]:
                    problems.append(f"{c['id']}: text does not state receipt {rid} and its queue")
            elif kind == "retrieval":
                if key not in retrieval_ev:
                    problems.append(f"{c['id']}: no retrieval check {key} in this turn")
            else:
                problems.append(f"{c['id']}: bad citation {ref}")

        unsupported = numbers_in(c["text"]) - allowed
        if unsupported:
            problems.append(f"{c['id']}: unsupported numbers {sorted(unsupported)}")

    # Comparison claims are found by label, citation or wording, never by the
    # presence of the comparison object, so deleting the object cannot skip checks.
    comparisons = [c for c in claims if is_comparison_claim(c)]
    if computed and len(comparisons) != 1:
        problems.append(f"expected exactly one waiver comparison claim, found {len(comparisons)}")
    for c in comparisons:
        problems += check_comparison_claim(c, policy_ev, account_ev, computed)
    return problems


# ---------- main entry ----------

def _response(customer_id: str, question: str, outcome: str, **extra) -> dict:
    base = {
        "customer_id": customer_id,
        "question": question,
        "intent": INTENT,
        "outcome": outcome,  # answer | refuse | unavailable | raise_request | no_action
        "claims": [],
        "limitations": [],
        "refusal": None,
        "evidence": {"account": {}, "policy": []},  # refusals carry no account values
        "computed": None,
        "tool_calls": [],
        "retrieval": [],
        "retrieval_channels": None,
        "authorization": None,     # why an answer was allowed: intent + evidence
        "reason_codes": [],        # approved POL-GOV-009 codes behind a decline
        "verification": None,
        "service_request": None,   # the tool receipt, only once a request is saved
        "service_target": None,    # policy wording of the SLA, with its source
        "coverage": None,
    }
    base.update(extra)
    return base


def answer_fee_waiver(customer_id: str, question: str, *,
                      corpus_dir: Path = CORPUS_DIR,
                      tool_kwargs: Optional[dict] = None) -> dict:
    # 0. Scope: decline anything that is not a fee-waiver question, before any tool call.
    if not is_fee_waiver_question(question):
        return _response(customer_id, question, "refuse", intent=OUT_OF_SCOPE,
                         refusal={"reason": "I can only check annual-fee waivers at the "
                                            "moment, so I can't answer this question."})

    tool_kwargs = dict(tool_kwargs or {})
    tool_kwargs.setdefault("rng", random.Random())

    # 1. Account state via the tool (never read accounts.json directly here).
    try:
        account, attempts = call_account_tool(customer_id, tool_kwargs)
    except UpstreamTimeout:
        return _response(customer_id, question, "unavailable",
                         tool_calls=[{"tool": "get_account_state", "status": "timeout",
                                      "attempts": MAX_ATTEMPTS}],
                         refusal={"reason": "I can't reach your account details right now, "
                                            "so I can't check your spend against the waiver. "
                                            "Please try again shortly."})
    except CustomerNotFound:
        return _response(customer_id, question, "refuse",
                         tool_calls=[{"tool": "get_account_state", "status": "not_found",
                                      "attempts": 1}],
                         refusal={"reason": "No account was found for this customer id."})

    tool_call = {"tool": "get_account_state", "status": "ok", "attempts": attempts}
    # Data minimisation: keep only the fields this intent needs.
    product = account["card_product"]
    spend = account["card_year_spend"]
    account_ev = {"card_product": product, "card_year_spend": spend}

    # 2. Evidence: hybrid retrieval on the customer's own words (no keywords are
    #    added, so retrieval reflects the question). The product's approved
    #    waiver row must be among the top EVIDENCE_K fused results. A high rank
    #    is necessary, not sufficient: the row must also match the product,
    #    yield a parsable threshold, and pass claim verification.
    retriever = build_retriever(corpus_dir)  # hybrid; authoritative chunks only
    detailed = retriever.search_detailed(question, k=EVIDENCE_K)
    hits = [(h.chunk, h.score) for h in detailed]
    retrieval = [h.as_dict() for h in detailed]
    channels = retriever.channels_info()
    row = select_waiver_row(hits, product)
    threshold = parse_threshold(row) if row else None
    row_hit = next((h for h in retrieval if row and h["chunk_id"] == row.chunk_id), None)
    authorization = {"intent": annual_fee_signals(question),
                     # no account values here: this record is also returned on refusals
                     "evidence": {"required": f"approved annual-fee row for the customer's "
                                              f"product in top {EVIDENCE_K} fused results",
                                  "row": row.chunk_id if row else None,
                                  "fused_rank": (retrieval.index(row_hit) + 1) if row_hit else None,
                                  "bm25_rank": row_hit["bm25_rank"] if row_hit else None,
                                  "semantic_rank": row_hit["semantic_rank"] if row_hit else None,
                                  "threshold_parsed": threshold is not None}}

    if row is None or threshold is None:
        why = ("was not found in the policy corpus" if row is None
               else "was found but its threshold could not be read")
        return _response(customer_id, question, "refuse",
                         tool_calls=[tool_call], retrieval=retrieval,
                         retrieval_channels=channels, authorization=authorization,
                         refusal={"reason": f"The annual-fee waiver rule for your card "
                                            f"{why}, so I can't state a waiver threshold or "
                                            f"compare your spend against it."})

    # 3. Typed comparison, validated against the typed values before rendering.
    comparison = make_comparison(spend, threshold)
    pre = validate_comparison(comparison, spend, threshold)
    computed = {"waiver_gap": comparison["gap"],
                "inputs": {"threshold_ref": row.chunk_id, "spend_ref": "card_year_spend"}}
    policy_ref = f"policy:{row.chunk_id}"

    claims = [
        {"id": "C1", "text": f"Your card product is {product}.",
         "citations": ["account:card_product"]},
        {"id": "C2", "text": f"The {product} annual card fee is waived on spend of "
                             f"{format_inr(threshold)} in the card year.",
         "citations": [policy_ref]},
        {"id": "C3", "text": f"Your recorded card-year spend is {format_inr(spend)}.",
         "citations": ["account:card_year_spend"]},
        {"id": "C4", "kind": COMPARISON_KIND,
         "text": render_comparison(comparison) if not pre else "",
         "comparison": comparison,
         "citations": [SPEND_REF, policy_ref, GAP_REF]},
    ]

    # 4. Verify; fail closed.
    policy_ev = {row.chunk_id: row}
    problems = pre or verify_claims(claims, policy_ev, account_ev, computed)
    if problems:
        return _response(customer_id, question, "refuse", tool_calls=[tool_call],
                         retrieval=retrieval, retrieval_channels=channels,
                         verification={"passed": False, "problems": problems},
                         refusal={"reason": "I couldn't verify an answer against policy and "
                                            "your account, so I won't make a waiver claim."})

    evidence = {"account": account_ev,
                "policy": [{"chunk_id": row.chunk_id, "doc_id": row.doc_id,
                            "version": row.version, "text": row.text}]}
    return _response(customer_id, question, "answer", claims=claims,
                     limitations=[LIMITATION], evidence=evidence, computed=computed,
                     tool_calls=[tool_call], retrieval=retrieval,
                     retrieval_channels=channels, authorization=authorization,
                     verification={"passed": True, "claims_checked": len(claims)})
