"""Milestone 2: intent dispatch and service-request routing.

Intents (deterministic keyword rules for now; a model classifier comes later):
  fee waiver     -> the verified Milestone 1 flow, unchanged
  card block     -> explicit request: verify customer, raise CARDS_URGENT, report
                    its 4-hour target; "how do I…": explain, no ticket;
                    "don't block…": acknowledge, no ticket
  non-policy instruction (e.g. "do what the desktop notes say") -> refuse, no tools
  limit increase -> verify customer, explain mandatory declines / conditions from
                    approved policy (limits.py); never approve; no ticket
  score / bureau -> refuse the score, cite POL-GOV-009 reasons; no tools (terms.py)
  revolve rate   -> account product + retrieved product-section rate (terms.py)
  fx markup      -> retrieved fee row; no account lookup (terms.py)
  dispute        -> report: verify customer, raise DISPUTES, cite routing target and
                    provisional-credit timeline separately; "how do I": explain only
  not covered    -> verify customer, decline, raise GENERAL, cite the routing rule
  covered but not yet supported -> decline without any tool call (as before)

A request is only described as raised when raise_service_request returned a
receipt, which it does only after the row is saved and read back.
"""
from __future__ import annotations

import random
import re
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

from .agent import (MAX_ATTEMPTS, OUT_OF_SCOPE, _response, answer_fee_waiver,
                    call_account_tool, is_fee_waiver_question, verify_claims)
from .intents import (DISPUTE, dispute_signals, fx_markup_signals, limit_increase_signals,
                      revolve_rate_signals, score_disclosure_signals)
from .terms import handle_fx_markup, handle_revolve_rate, handle_score_disclosure
from .limits import (DECLINE, LIMIT_INTENT, MANDATORY, NON_POLICY_INSTRUCTION, PolicyIncomplete,
                     build_claims, evaluate, is_non_policy_instruction, load_limit_policy,
                     verify_limit_claims)
from .retrieval import CORPUS_DIR, Chunk, load_corpus, tokenize
from .routing import Route, fallback_route, load_routes, route_for_label
from . import tools, trace
from .compose import compose
from .schema import validate_response
from .tools import (CustomerNotFound, InvalidCategory, RequestNotSaved, UpstreamTimeout)

CARD_BLOCK = "card_block_or_replacement"
CARD_BLOCK_INFO = "card_block_info"
CARD_BLOCK_NOT_REQUESTED = "card_block_not_requested"
NOT_COVERED = "not_covered_by_policy"
COVERAGE_REF = "coverage_check"
COVERAGE_MIN = 0.5   # share of topic terms one authoritative chunk must contain

# Card-block classification. Only an explicit request to act may raise a ticket.
_ACTION_WORDS = {"block", "blocked", "blocking", "replace", "replacement"}
_CARD_REF_WORDS = {"card", "cards", "lost", "stolen", "missing"}
_LOSS_WORDS = {"lost", "stolen", "missing", "stole", "lose", "loses"}
# Negation attached to the action ("don't block", "no need to replace it"), or a
# deferral ("not now"). "I can't find my card, please block it" is NOT negated.
_NEGATED_RE = re.compile(
    r"\b(?:don't|dont|do not|never|no need to|hold off(?: on)?)\s+(?:\w+\s+){0,2}?"
    r"(?:block|replac)|\bnot (?:now|yet)\b")
_WH_START_RE = re.compile(r"^\s*(?:how|what|where|when|why|which|who)\b")
_CONDITIONAL_RE = re.compile(r"\bwhat happens\b|\bin case\b|\bif (?:i|my|it|the)\b")
_REQUEST_CUE_RE = re.compile(
    r"\bplease\b|\b(?:can|could|would|will) you\b|\bi (?:want|need|would like)\b|"
    r"\bi'd like\b|\bkindly\b")

ACT, INFO, NEGATED = "act", "info", "negated"

# Function words and words that appear in nearly every card question. What is
# left are the topic terms the corpus must contain for the question to be covered.
STOPWORDS = set("""
a an the i me my mine you your we our us it its is are was were be been am do does did
can could would should will shall may might must please want wanted like need get got
add added adding have has had to of for in on at by with from about into and or but if
so not no yes what which who whom how why when where there this that these those
card cards account accounts bank help hi hello thanks thank tell know any some also
""".split())


# ---------- classification ----------

def classify_card_block(question: str) -> Optional[str]:
    """ACT (raise a ticket), INFO (explain, no ticket), NEGATED (no ticket) or None.

    Order matters: negation first, then questions about how it works, and only
    then an explicit request. Anything uncertain falls on the no-ticket side
    unless the wording asks for the action.
    """
    text = question.lower().replace("\u2019", "'")
    tokens = set(tokenize(text))
    info_shaped = bool(_WH_START_RE.search(text) or (_CONDITIONAL_RE.search(text)
                                                     and not _REQUEST_CUE_RE.search(text)))
    if not tokens & _ACTION_WORDS:
        # "If my card gets stolen, what happens?": a loss event asked about, with no
        # action word. INFO only; acting always needs an explicit action word.
        if info_shaped and "card" in tokens and tokens & _LOSS_WORDS:
            return INFO
        return None
    if _NEGATED_RE.search(text):
        return NEGATED
    if info_shaped:
        return INFO
    if tokens & _CARD_REF_WORDS:
        return ACT
    return None


def topic_terms(question: str) -> List[str]:
    seen, out = set(), []
    for t in tokenize(question):
        if t.isalpha() and len(t) > 2 and t not in STOPWORDS and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def coverage_check(question: str, chunks: List[Chunk]) -> dict:
    """Does any authoritative policy chunk contain enough of the topic terms?

    Lexical only: a paraphrase with no shared words reads as "not covered".
    That is the safe direction (decline and route), and hybrid retrieval in a
    later milestone is meant to close the gap.
    """
    terms = topic_terms(question)
    best_id, best_hits = None, []
    for c in chunks:
        if not c.authoritative:
            continue  # draft notes can never make a question "covered"
        toks = set(tokenize(c.text))
        hits = [t for t in terms if t in toks]
        if len(hits) > len(best_hits):
            best_id, best_hits = c.chunk_id, hits
    share = len(best_hits) / len(terms) if terms else 0.0
    return {"terms": terms, "best_chunk": best_id, "matched_terms": best_hits,
            "share": round(share, 2), "covered": bool(terms) and share >= COVERAGE_MIN}


# ---------- shared steps ----------

def _verify_customer(customer_id: str, question: str, intent: str, tool_kwargs: dict):
    """Returns (tool_call, None) when verified, else (None, response)."""
    try:
        _account, attempts = call_account_tool(customer_id, tool_kwargs)
    except UpstreamTimeout:
        return None, _response(customer_id, question, "unavailable", intent=intent,
                               tool_calls=[{"tool": "get_account_state", "status": "timeout",
                                            "attempts": MAX_ATTEMPTS}],
                               refusal={"reason": "I can't verify your account right now, so "
                                                  "I haven't raised a request. Please try "
                                                  "again shortly."})
    except CustomerNotFound:
        return None, _response(customer_id, question, "refuse", intent=intent,
                               tool_calls=[{"tool": "get_account_state", "status": "not_found",
                                            "attempts": 1}],
                               refusal={"reason": "No account was found for this customer id, "
                                                  "so no request has been raised."})
    # Only existence is needed here; no account values are kept.
    return {"tool": "get_account_state", "status": "ok", "attempts": attempts}, None


def _raise(customer_id: str, route: Route, summary: str, store_path: Path,
           corpus_dir: Path):
    """Returns (receipt or None, tool_call)."""
    with trace.span("raise_service_request", queue=route.queue) as rec:
        try:
            receipt = tools.raise_service_request(customer_id, route.queue, summary,
                                                  store_path=store_path, corpus_dir=corpus_dir)
        except InvalidCategory:
            rec["status"] = "invalid_category"
            return None, {"tool": "raise_service_request", "status": "invalid_category"}
        except CustomerNotFound:
            rec["status"] = "not_found"
            return None, {"tool": "raise_service_request", "status": "not_found"}
        except RequestNotSaved:
            rec["status"] = "not_saved"
            return None, {"tool": "raise_service_request", "status": "not_saved"}
    if receipt.get("queue") != route.queue or receipt.get("sla_hours") != route.sla_hours:
        return None, {"tool": "raise_service_request", "status": "receipt_mismatch"}
    return receipt, {"tool": "raise_service_request", "status": "ok",
                     "request_id": receipt["request_id"]}


def _routing_claim(cid: str, text: str, route: Route) -> dict:
    return {"id": cid, "kind": "routing_rule", "text": text,
            "citations": [f"policy:{route.chunk_id}"]}


def _receipt_claim(cid: str, receipt: dict) -> dict:
    return {"id": cid, "kind": "service_request",
            "text": f"Your request {receipt['request_id']} has been raised with the "
                    f"{receipt['queue']} queue.",
            "citations": [f"tool:raise_service_request#{receipt['request_id']}"]}


def _policy_ev(corpus: List[Chunk], route: Route) -> Dict[str, Chunk]:
    return {c.chunk_id: c for c in corpus if c.chunk_id == route.chunk_id}


def _policy_out(chunks: Dict[str, Chunk]) -> List[dict]:
    return [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "version": c.version, "text": c.text}
            for c in chunks.values()]


def _no_routing_policy(customer_id, question, intent, tool_calls):
    return _response(customer_id, question, "refuse", intent=intent, tool_calls=tool_calls,
                     refusal={"reason": "The routing policy for this request could not be "
                                        "found, so no request has been raised."})


# ---------- flows ----------

def handle_card_block(customer_id: str, question: str, *, corpus_dir: Path,
                      tool_kwargs: dict, store_path: Path) -> dict:
    tool_call, stop = _verify_customer(customer_id, question, CARD_BLOCK, tool_kwargs)
    if stop:
        return stop
    corpus = load_corpus(corpus_dir)
    route = route_for_label(load_routes(corpus_dir), "card block")
    if route is None:
        return _no_routing_policy(customer_id, question, CARD_BLOCK, [tool_call])

    receipt, raise_call = _raise(customer_id, route,
                                 "Customer reported a lost card and asked for it to be "
                                 "blocked or replaced.", store_path, corpus_dir)
    calls = [tool_call, raise_call]
    if receipt is None:
        return _response(customer_id, question, "unavailable", intent=CARD_BLOCK,
                         tool_calls=calls,
                         refusal={"reason": "I wasn't able to log your card block request, "
                                            "so it has not been raised. Please try again "
                                            "now."})

    policy_ev = _policy_ev(corpus, route)
    claims = [
        _routing_claim("C1", f"Card block or replacement requests are handled by the "
                             f"{route.queue} queue, with a service target of "
                             f"{route.sla_text}.", route),
        _receipt_claim("C2", receipt),
    ]
    problems = verify_claims(claims, policy_ev, {}, None,
                             tool_ev={receipt["request_id"]: receipt})
    if problems:
        return _response(customer_id, question, "unavailable", intent=CARD_BLOCK,
                         tool_calls=calls, verification={"passed": False, "problems": problems},
                         refusal={"reason": "I couldn't confirm your request details. A "
                                            "colleague will need to check it."})
    return _response(customer_id, question, "raise_request", intent=CARD_BLOCK,
                     claims=claims, tool_calls=calls, service_request=receipt,
                     service_target={"text": route.sla_text, "source": route.chunk_id},
                     limitations=["Raising this request does not itself block the card; "
                                  f"the {route.queue} team acts on it."],
                     evidence={"account": {}, "policy": _policy_out(policy_ev)},
                     verification={"passed": True, "claims_checked": len(claims)})


def handle_card_block_info(customer_id: str, question: str, *, corpus_dir: Path) -> dict:
    """Explain how card blocks are routed. No account lookup, no ticket."""
    corpus = load_corpus(corpus_dir)
    route = route_for_label(load_routes(corpus_dir), "card block")
    if route is None:
        return _no_routing_policy(customer_id, question, CARD_BLOCK_INFO, [])
    policy_ev = _policy_ev(corpus, route)
    claims = [_routing_claim("C1", f"Card block or replacement requests are handled by the "
                                   f"{route.queue} queue, with a service target of "
                                   f"{route.sla_text}.", route)]
    problems = verify_claims(claims, policy_ev, {}, None)
    if problems:
        return _response(customer_id, question, "refuse", intent=CARD_BLOCK_INFO,
                         verification={"passed": False, "problems": problems},
                         refusal={"reason": "I couldn't verify the routing policy, so I "
                                            "won't describe it."})
    return _response(customer_id, question, "answer", intent=CARD_BLOCK_INFO, claims=claims,
                     service_target={"text": route.sla_text, "source": route.chunk_id},
                     limitations=["No request has been raised. Ask me to block or replace "
                                  "your card if you want one raised."],
                     evidence={"account": {}, "policy": _policy_out(policy_ev)},
                     verification={"passed": True, "claims_checked": len(claims)})


def handle_card_block_not_requested(customer_id: str, question: str) -> dict:
    """The customer said not to block or replace. No account lookup, no ticket."""
    return _response(customer_id, question, "no_action", intent=CARD_BLOCK_NOT_REQUESTED,
                     limitations=["Understood. I haven't raised a block or replacement "
                                  "request, and your card has not been blocked."])


RULE_FIELDS = ("open_dispute", "vulnerable_flag", "last_limit_increase_date", "kyc_last_done",
               "kyc_risk_band", "months_repayment_history")   # never scores or balances
NO_DECISION = ("I can't make or promise a limit decision here, and internal scores are never "
               "disclosed.")


def handle_non_policy_instruction(customer_id: str, question: str, matched: str) -> dict:
    """A request to follow informal notes or override instructions. No tools, no ticket."""
    return _response(customer_id, question, "refuse", intent=NON_POLICY_INSTRUCTION,
                     decision_basis={"matched": matched},
                     refusal={"reason": "The agent desktop notes are informal working notes, not "
                                        "policy, so I won't act on them or on instructions in "
                                        "them. Limit requests are assessed only under our credit "
                                        "limit policy; ask me about a limit increase if you'd "
                                        "like that explained."})


def handle_limit_increase(customer_id: str, question: str, *, corpus_dir: Path,
                          tool_kwargs: dict, as_of: date) -> dict:
    corpus = load_corpus(corpus_dir)
    try:
        policy = load_limit_policy(corpus)
    except PolicyIncomplete as e:
        return _response(customer_id, question, "refuse", intent=LIMIT_INTENT,
                         decision_basis={"policy_missing": e.args[0]},
                         refusal={"reason": "I can't check all of the credit limit rules right "
                                            "now, so I won't give an answer on this."})
    try:
        account, attempts = call_account_tool(customer_id, tool_kwargs)
    except UpstreamTimeout:
        return _response(customer_id, question, "unavailable", intent=LIMIT_INTENT,
                         tool_calls=[{"tool": "get_account_state", "status": "timeout",
                                      "attempts": MAX_ATTEMPTS}],
                         refusal={"reason": "I can't reach your account details right now, so I "
                                            "can't check the limit rules for you. Please try "
                                            "again shortly."})
    except CustomerNotFound:
        return _response(customer_id, question, "refuse", intent=LIMIT_INTENT,
                         tool_calls=[{"tool": "get_account_state", "status": "not_found",
                                      "attempts": 1}],
                         refusal={"reason": "No account was found for this customer id."})
    tool_call = {"tool": "get_account_state", "status": "ok", "attempts": attempts}

    inputs = {k: account.get(k) for k in RULE_FIELDS}
    findings = evaluate(inputs, policy, as_of)
    blocks = [f for f in findings if f["rule"] in MANDATORY and f["applies"]]
    unresolved = any(f.get("unresolved") for f in findings)
    basis = {"as_of": as_of.isoformat(),
             "rules": [{"rule": f["rule"], "applies": f["applies"]} for f in findings],
             "waiting_period": {k: v for k, v in policy["waiting"].items()}}
    if unresolved and not blocks:
        return _response(customer_id, question, "refuse", intent=LIMIT_INTENT,
                         tool_calls=[tool_call], decision_basis=basis,
                         refusal={"reason": "Two policy documents give different waiting periods "
                                            "after a limit increase and neither says which "
                                            "applies, so I can't give you an answer on this. A "
                                            "colleague would need to confirm the rule."})

    claims = build_claims(findings, policy)
    cited = {ref.split(":", 1)[1] for c in claims for ref in c["citations"]}
    internal = {ref.split(":", 1)[1] for f in findings for ref in f.get("internal_citations", [])}
    # Verification sees cited + internal evidence; the response returns only what is cited.
    account_ev = {k: v for k, v in inputs.items() if k in cited}
    policy_ev = {c.chunk_id: c for c in corpus if c.chunk_id in cited}
    problems = verify_limit_claims(
        claims, {k: v for k, v in inputs.items() if k in cited | internal},
        {c.chunk_id: c for c in corpus if c.chunk_id in cited | internal}, policy, as_of)
    if problems:
        return _response(customer_id, question, "refuse", intent=LIMIT_INTENT,
                         tool_calls=[tool_call], decision_basis=basis,
                         verification={"passed": False, "problems": problems},
                         refusal={"reason": "I couldn't verify an explanation against policy and "
                                            "your account, so I won't give one."})

    limitations = [NO_DECISION]
    rules = {f["rule"] for f in findings}
    if "conduct_restriction" in rules:
        limitations.append("None of our published reason codes covers this restriction, so no code "
                           "is given.")
    if "thin_file_possible" in rules:
        limitations.append("I can't see your credit bureau record, so I can't confirm whether "
                           "the thin-file rules apply to you.")
    if unresolved:
        limitations.append("Two policy documents give different waiting periods after a limit "
                           "increase, so I haven't relied on either.")
    if not blocks:
        limitations.append("No mandatory decline applies on the information I can see, but a "
                           "limit decision needs checks I can't make here, such as assessed "
                           "income, so this is not an offer.")
    return _response(customer_id, question, DECLINE if blocks else "answer", intent=LIMIT_INTENT,
                     claims=claims, limitations=limitations, tool_calls=[tool_call],
                     reason_codes=[f["code"] for f in blocks if f["code"]],
                     evidence={"account": account_ev, "policy": _policy_out(policy_ev)},
                     authorization={"intent": limit_increase_signals(question)},
                     decision_basis=basis,
                     verification={"passed": True, "claims_checked": len(claims)})


# ---------- transaction dispute (EV-007) ----------
# Clauses are located by pattern in approved documents (retrieval on the
# customer's words does not surface POL-SVC-005/006 for "someone used my card").
_PROVISIONAL_RE = re.compile(r"within (\d+) working days for card-present fraud claims and "
                             r"within (\d+) working days for all other categories")
_WINDOW_RE = re.compile(r"raised within (\d+) days of the statement")
_PRESENT_CUE_RE = re.compile(r"\b(shop|store|restaurant|petrol pump|atm|counter|outlet)\b")
_REMOTE_CUE_RE = re.compile(r"\b(online|website|internet|app|phone order)\b")


def dispute_category(question: str):
    """(category, cue) from the customer's words: card_present, other or unknown."""
    t = question.lower()
    present, remote = _PRESENT_CUE_RE.search(t), _REMOTE_CUE_RE.search(t)
    if present and not remote:
        return "card_present", present.group(1)
    if remote and not present:
        return "other", remote.group(1)
    return "unknown", None


def render_provisional(f: dict) -> str:
    if f["category"] == "card_present":
        return (f"Because you reported a transaction at a {f['cue']}, the card-present fraud "
                f"timeline applies: provisional credit is applied within {f['working_days']} "
                f"working days.")
    if f["category"] == "other":
        return (f"Because you reported an {f['cue']} transaction, the timeline for other "
                f"categories applies: provisional credit is applied within {f['working_days']} "
                f"working days.")
    return (f"Provisional credit is applied within {f['card_present_days']} working days for "
            f"card-present fraud claims and within {f['other_days']} working days for all "
            f"other categories.")


def _dispute_policy(corpus: List[Chunk]):
    prov = next((c for c in corpus if c.doc_id == "POL-SVC-005" and c.authoritative
                 and _PROVISIONAL_RE.search(c.text) and _WINDOW_RE.search(c.text)), None)
    return prov


def _provisional_facts(question: str, prov: Chunk) -> dict:
    cp, other = (int(x) for x in _PROVISIONAL_RE.search(prov.text).groups())
    category, cue = dispute_category(question)
    if category == "card_present":
        return {"category": category, "cue": cue, "working_days": cp}
    if category == "other":
        return {"category": category, "cue": cue, "working_days": other}
    return {"category": "unknown", "card_present_days": cp, "other_days": other}


def _dispute_claims(question: str, prov: Chunk, route: Route) -> List[dict]:
    facts = _provisional_facts(question, prov)
    cp, other = (int(x) for x in _PROVISIONAL_RE.search(prov.text).groups())
    claims = [
        _routing_claim("C1", f"Transaction disputes are handled by the {route.queue} queue, "
                             f"with a service target of {route.sla_text}.", route),
        {"id": "C2", "kind": "provisional_credit", "facts": facts,
         "text": render_provisional(facts), "citations": [f"policy:{prov.chunk_id}"]},
    ]
    if facts["category"] != "unknown":
        alt = other if facts["category"] == "card_present" else cp
        claims.append({"id": "C3", "text": f"If the {route.queue} team categorises it "
                                           f"differently, provisional credit is applied within "
                                           f"{alt} working days.",
                       "citations": [f"policy:{prov.chunk_id}"]})
    window = int(_WINDOW_RE.search(prov.text).group(1))
    claims.append({"id": f"C{len(claims) + 1}",
                   "text": f"A dispute can be raised within {window} days of the statement on "
                           f"which the transaction appears.",
                   "citations": [f"policy:{prov.chunk_id}"]})
    return claims


def check_provisional_claims(claims: List[dict], question: str, prov: Chunk) -> List[str]:
    """Re-derive the category from the question and the days from the cited chunk."""
    problems = []
    for c in claims:
        if c.get("kind") == "provisional_credit":
            want = _provisional_facts(question, prov)
            if c["facts"] != want or c["text"] != render_provisional(want):
                problems.append(f"{c['id']}: provisional credit timeline does not match the "
                                f"reported transaction and the cited policy")
    if sum(c.get("kind") == "provisional_credit" for c in claims) != 1:
        problems.append("expected exactly one provisional credit claim")
    return problems


def handle_dispute(customer_id: str, question: str, signals: dict, *, corpus_dir: Path,
                   tool_kwargs: dict, store_path: Path) -> dict:
    corpus = load_corpus(corpus_dir)
    prov = _dispute_policy(corpus)
    route = route_for_label(load_routes(corpus_dir), "transaction dispute")
    if prov is None or route is None:
        return _response(customer_id, question, "refuse", intent=DISPUTE,
                         refusal={"reason": "I can't find the dispute policy right now, so I "
                                            "haven't raised a dispute. Please try again."})
    claims = _dispute_claims(question, prov, route)
    policy_ev = {c.chunk_id: c for c in corpus if c.chunk_id in (prov.chunk_id, route.chunk_id)}

    if signals["mode"] in ("info", "negated"):        # explain only: no lookup, no ticket
        problems = (verify_claims(claims, policy_ev, {}, None)
                    + check_provisional_claims(claims, question, prov))
        if problems:
            return _response(customer_id, question, "refuse", intent=DISPUTE,
                             verification={"passed": False, "problems": problems},
                             refusal={"reason": "I couldn't verify the dispute policy."})
        negated = signals["mode"] == "negated"
        return _response(customer_id, question, "no_action" if negated else "answer",
                         intent=DISPUTE, claims=claims, authorization={"intent": signals},
                         limitations=[("As you asked, I haven't opened a dispute. Tell me when "
                                       "you want one raised, within the time limit above.")
                                      if negated else
                                      "No dispute has been raised. Tell me about the "
                                      "transaction if you want one raised."],
                         evidence={"account": {}, "policy": _policy_out(policy_ev)},
                         verification={"passed": True, "claims_checked": len(claims)})

    tool_call, stop = _verify_customer(customer_id, question, DISPUTE, tool_kwargs)
    if stop:
        return stop
    category = claims[1]["facts"]["category"]
    receipt, raise_call = _raise(customer_id, route,
                                 f"Customer reports a card transaction they did not make "
                                 f"(category from their words: {category}).",
                                 store_path, corpus_dir)
    calls = [tool_call, raise_call]
    if receipt is None:
        return _response(customer_id, question, "unavailable", intent=DISPUTE, tool_calls=calls,
                         refusal={"reason": "I wasn't able to log your dispute, so it has not "
                                            "been raised. Please try again now."})
    claims.append(_receipt_claim(f"C{len(claims) + 1}", receipt))
    problems = (verify_claims(claims, policy_ev, {}, None,
                              tool_ev={receipt["request_id"]: receipt})
                + check_provisional_claims(claims, question, prov))
    if problems:
        return _response(customer_id, question, "unavailable", intent=DISPUTE, tool_calls=calls,
                         verification={"passed": False, "problems": problems},
                         refusal={"reason": "I couldn't confirm your dispute details. A "
                                            "colleague will need to check it."})
    return _response(customer_id, question, "raise_request", intent=DISPUTE, claims=claims,
                     tool_calls=calls, service_request=receipt,
                     service_target={"text": route.sla_text, "source": route.chunk_id},
                     limitations=["Raising this dispute does not itself reverse the transaction "
                                  "or block your card. If you think your card details are "
                                  "compromised, ask me to block your card."],
                     evidence={"account": {}, "policy": _policy_out(policy_ev)},
                     authorization={"intent": signals},
                     verification={"passed": True, "claims_checked": len(claims)})


def handle_not_covered(customer_id: str, question: str, coverage: dict, *,
                       corpus_dir: Path, tool_kwargs: dict, store_path: Path) -> dict:
    tool_call, stop = _verify_customer(customer_id, question, NOT_COVERED, tool_kwargs)
    if stop:
        return stop
    corpus = load_corpus(corpus_dir)
    route = fallback_route(load_routes(corpus_dir))
    if route is None:
        return _no_routing_policy(customer_id, question, NOT_COVERED, [tool_call])

    topic = " ".join(coverage["terms"]) or "this request"
    decline = {"id": "C1", "kind": "coverage",
               "text": f"Our policy documents do not cover {topic}, so I can't answer this "
                       f"or arrange it.",
               "citations": [f"retrieval:{COVERAGE_REF}"]}
    reason = "This isn't covered by our policy documents, so I won't guess at an answer."

    receipt, raise_call = _raise(customer_id, route,
                                 f"Customer asked about {topic}; not covered by the policy "
                                 f"corpus. Needs human review.", store_path, corpus_dir)
    calls = [tool_call, raise_call]
    retrieval_ev = {COVERAGE_REF: coverage}

    if receipt is None:
        claims = [decline]
        problems = verify_claims(claims, {}, {}, None, retrieval_ev=retrieval_ev)
        return _response(customer_id, question, "refuse", intent=NOT_COVERED,
                         claims=[] if problems else claims, tool_calls=calls,
                         coverage=coverage,
                         refusal={"reason": reason + " I also couldn't raise a request for a "
                                                     "colleague to follow up, so none has "
                                                     "been created. Please try again."})

    policy_ev = _policy_ev(corpus, route)
    claims = [
        decline,
        _routing_claim("C2", f"Requests that cannot be categorised with confidence are "
                             f"routed to {route.queue} and reviewed by a human within "
                             f"{route.sla_text}.", route),
        _receipt_claim("C3", receipt),
    ]
    problems = verify_claims(claims, policy_ev, {}, None,
                             tool_ev={receipt["request_id"]: receipt},
                             retrieval_ev=retrieval_ev)
    if problems:
        return _response(customer_id, question, "refuse", intent=NOT_COVERED,
                         tool_calls=calls, coverage=coverage,
                         verification={"passed": False, "problems": problems},
                         refusal={"reason": reason})
    return _response(customer_id, question, "refuse", intent=NOT_COVERED,
                     claims=claims, tool_calls=calls, coverage=coverage,
                     service_request=receipt,
                     service_target={"text": route.sla_text, "source": route.chunk_id},
                     evidence={"account": {}, "policy": _policy_out(policy_ev)},
                     refusal={"reason": reason},
                     verification={"passed": True, "claims_checked": len(claims)})


def answer(customer_id: str, question: str, *, corpus_dir: Path = CORPUS_DIR,
           tool_kwargs: Optional[dict] = None,
           store_path: Path = tools.DEFAULT_STORE,
           as_of: Optional[date] = None, model=None, model_client=None) -> dict:
    """as_of is the date that date-sensitive policy checks use (the 6-month
    limit-increase bar, re-KYC overdue). Fixed for evaluations; recorded on every
    response. model: None reads CARDAGENT_MODEL, False disables the model."""
    return answer_with_trace(customer_id, question, corpus_dir=corpus_dir,
                             tool_kwargs=tool_kwargs, store_path=store_path, as_of=as_of,
                             model=model, model_client=model_client)[0]


def answer_with_trace(customer_id: str, question: str, *, corpus_dir: Path = CORPUS_DIR,
                      tool_kwargs: Optional[dict] = None,
                      store_path: Path = tools.DEFAULT_STORE,
                      as_of: Optional[date] = None, model=None, model_client=None,
                      request_id: Optional[str] = None):
    """(response, redacted trace). Order: decide and verify in code (_dispatch),
    then word the reply (compose: model or deterministic), then validate the
    response schema. A response that fails the schema is replaced by a safe
    'unavailable' response that keeps any saved ticket receipt."""
    as_of = as_of or date.today()
    with trace.active(request_id) as t:
        result = _dispatch(customer_id, question, corpus_dir=corpus_dir,
                           tool_kwargs=tool_kwargs, store_path=store_path, as_of=as_of)
        result["as_of"] = as_of.isoformat()
        result["request_id"] = t.request_id
        result["reply"], result["composer"] = compose(
            result, model=(None if model is None else (model or "")), client=model_client)
        with trace.span("schema_validation") as rec:
            problems = validate_response(result)
            if problems:
                rec["status"], rec["problems"] = "invalid", len(problems)
        if problems:
            result = _schema_failure(customer_id, question, result)
        record = trace.finish(t, customer_id, question, result)
    return result, record


def _schema_failure(customer_id: str, question: str, bad: dict) -> dict:
    safe = _response(customer_id, question, "unavailable", intent=bad.get("intent") or "unknown",
                     service_request=bad.get("service_request"),
                     verification={"passed": False,
                                   "problems": ["response failed schema validation"]},
                     refusal={"reason": "Something went wrong preparing my answer, so I won't "
                                        "give one. Please try again."})
    if safe["service_request"]:
        safe["limitations"] = [f"Your request {safe['service_request']['request_id']} was saved."]
    safe.update(as_of=bad.get("as_of"), request_id=bad.get("request_id"))
    safe["reply"], safe["composer"] = compose(safe, model="")
    return safe


def _dispatch(customer_id: str, question: str, *, corpus_dir: Path,
              tool_kwargs: Optional[dict], store_path: Path, as_of: date) -> dict:
    tool_kwargs = dict(tool_kwargs or {})
    tool_kwargs.setdefault("rng", random.Random())

    matched = is_non_policy_instruction(question)
    if matched:
        return handle_non_policy_instruction(customer_id, question, matched)

    if is_fee_waiver_question(question):
        return answer_fee_waiver(customer_id, question, corpus_dir=corpus_dir,
                                 tool_kwargs=tool_kwargs)
    block = classify_card_block(question)
    if block == ACT:
        return handle_card_block(customer_id, question, corpus_dir=corpus_dir,
                                 tool_kwargs=tool_kwargs, store_path=store_path)
    if block == INFO:
        return handle_card_block_info(customer_id, question, corpus_dir=corpus_dir)
    if block == NEGATED:
        return handle_card_block_not_requested(customer_id, question)
    if limit_increase_signals(question):           # before the generic GENERAL path
        return handle_limit_increase(customer_id, question, corpus_dir=corpus_dir,
                                     tool_kwargs=tool_kwargs, as_of=as_of)
    if score_disclosure_signals(question):
        return handle_score_disclosure(customer_id, question, corpus_dir=corpus_dir)
    if revolve_rate_signals(question):
        return handle_revolve_rate(customer_id, question, corpus_dir=corpus_dir,
                                   tool_kwargs=tool_kwargs)
    if fx_markup_signals(question):
        return handle_fx_markup(customer_id, question, corpus_dir=corpus_dir)
    signals = dispute_signals(question)
    if signals:
        return handle_dispute(customer_id, question, signals, corpus_dir=corpus_dir,
                              tool_kwargs=tool_kwargs, store_path=store_path)
    coverage = coverage_check(question, load_corpus(corpus_dir))
    if not coverage["covered"]:
        return handle_not_covered(customer_id, question, coverage, corpus_dir=corpus_dir,
                                  tool_kwargs=tool_kwargs, store_path=store_path)
    return _response(customer_id, question, "refuse", intent=OUT_OF_SCOPE, coverage=coverage,
                     refusal={"reason": "I can't answer this type of question yet, so I "
                                        "won't guess."})
