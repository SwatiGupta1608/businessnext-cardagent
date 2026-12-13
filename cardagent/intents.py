"""Intent classification. Decides which flow handles a question; never whether
it can be answered. Evidence checking (retrieval, product match, threshold
parsing, claim verification) happens inside each flow, so a classification
alone never authorizes an answer or a tool action, and neither does a
retrieval or similarity score.

Rules are deterministic word lists so a reviewer can see exactly why a question
was routed. A model classifier is a later milestone.
"""
from __future__ import annotations

import re
from typing import Optional

from .retrieval import tokenize

ANNUAL_FEE = "annual_fee_waiver_check"

# Annual-fee waiver: a charge word AND an annual/waiver word, and no word that
# names a different charge (those questions are about another fee row).
_CHARGE_WORDS = {"fee", "fees", "charge", "charges", "charged", "cost", "costs"}
_ANNUAL_OR_WAIVER_WORDS = {"annual", "annually", "yearly", "waive", "waived", "waiver",
                           "exempt", "exempted", "exemption"}
_OTHER_CHARGE_WORDS = {"late", "cash", "advance", "markup", "foreign", "currency",
                       "statement", "duplicate", "interest", "revolve", "foreclosure",
                       "emi", "loan"}


def annual_fee_signals(question: str) -> Optional[dict]:
    """The matched words if the question is an annual-fee waiver question, else None."""
    t = set(tokenize(question))
    charge, annual, other = t & _CHARGE_WORDS, t & _ANNUAL_OR_WAIVER_WORDS, t & _OTHER_CHARGE_WORDS
    if charge and annual and not other:
        return {"rule": "charge_word AND annual_or_waiver_word AND NOT other_charge_word",
                "charge_words": sorted(charge), "annual_or_waiver_words": sorted(annual)}
    return None


def is_annual_fee_question(question: str) -> bool:
    return annual_fee_signals(question) is not None


LIMIT_INCREASE = "limit_increase"

# Limit increase: "limit" with an increase word, or "increase" on its own; never
# when another product topic is named (an interest-rate increase is not a limit).
_LIMIT_WORDS = {"limit", "limits"}
_INCREASE_WORDS = {"increase", "increased", "increasing", "higher", "raise", "raised",
                   "bigger", "more"}
_NOT_LIMIT_TOPIC = {"interest", "rate", "fee", "fees", "charge", "charges", "markup", "emi",
                    "loan", "insurance", "statement"}


def limit_increase_signals(question: str) -> Optional[dict]:
    t = set(tokenize(question))
    if t & _NOT_LIMIT_TOPIC:
        return None
    limit, inc = t & _LIMIT_WORDS, t & _INCREASE_WORDS
    if (limit and inc) or "increase" in t:
        return {"rule": "(limit_word AND increase_word) OR 'increase', AND NOT other_topic_word",
                "limit_words": sorted(limit), "increase_words": sorted(inc)}
    return None


REVOLVE_RATE = "card_revolve_rate"
FX_MARKUP = "fx_markup"
SCORE_DISCLOSURE = "score_disclosure"
DISPUTE = "transaction_dispute"

_RATE_WORDS = {"interest", "revolve", "revolving", "apr"}
_CARRY_WORDS = {"pay", "full", "balance", "carry", "minimum"}
_LOAN_WORDS = {"loan", "emi", "emis", "foreclosure", "tenure"}
_FX_WORDS = {"markup", "foreign", "forex", "overseas", "abroad", "currency", "international"}
_SCORE_WORDS = {"score", "scores", "cibil", "bureau", "scoring"}
_DISPUTE_RE = re.compile(
    r"\bsomeone (?:else )?used my card\b|\b(?:didn't|did not|never) (?:make|made|authori[sz]e)\b|"
    r"\bnever been\b|\b(?:don't|do not) recogni[sz]e\b|\bunauthori[sz]ed\b|\bfraud(?:ulent)?\b|"
    r"\bdispute\b")
_WH_START_RE = re.compile(r"^\s*(?:how|what|where|when|why|which|who)\b")
# The customer asks us NOT to act ("don't open a dispute yet", "hold off on the
# claim"). An action word is required after the negation, so "I have never been
# to that shop" is not a negation.
_DISPUTE_NEGATED_RE = re.compile(
    r"\b(?:don't|dont|do not|no need to|hold off(?: on)?|wait (?:before|to)|not ready to)\s+"
    r"(?:\w+\s+){0,3}?(?:dispute|disputing|rais|open|fil|log|lodg|report|claim|ticket|request)"
    r"|\bnot (?:now|yet)\b")


def revolve_rate_signals(question: str) -> Optional[dict]:
    """Interest charged on a carried balance. 'interest-free period' is a different
    fact (not answered by the rate), so 'free' excludes."""
    t = set(tokenize(question))
    if t & _LOAN_WORDS or "free" in t:
        return None
    direct = t & {"revolve", "revolving", "apr"}
    interest = "interest" in t and t & (_CARRY_WORDS | {"rate", "charge", "charged"})
    if direct or interest or ("rate" in t and t & _CARRY_WORDS):
        return {"rule": "revolve word, or interest/rate with a rate/carry-balance word; "
                        "NOT loan, NOT interest-free",
                "matched": sorted(t & (_RATE_WORDS | _CARRY_WORDS | {"rate", "charge", "charged"}))}
    return None


def fx_markup_signals(question: str) -> Optional[dict]:
    t = set(tokenize(question))
    hit = t & _FX_WORDS
    return {"rule": "foreign-currency word", "matched": sorted(hit)} if hit else None


def score_disclosure_signals(question: str) -> Optional[dict]:
    t = set(tokenize(question))
    hit = t & _SCORE_WORDS
    return {"rule": "score/bureau word", "matched": sorted(hit)} if hit else None


def dispute_signals(question: str) -> Optional[dict]:
    """Report of a transaction the customer did not make. Modes: 'negated' (the
    customer asks us not to act) and 'info' ('how/what…') never raise a ticket;
    only 'report' does."""
    text = question.lower().replace("’", "'")
    m = _DISPUTE_RE.search(text)
    if not m:
        return None
    if _DISPUTE_NEGATED_RE.search(text):
        mode = "negated"            # checked first: anything uncertain gets no ticket
    elif _WH_START_RE.search(text):
        mode = "info"
    else:
        mode = "report"
    return {"rule": "unauthorised-transaction phrase", "matched": m.group(0), "mode": mode}
