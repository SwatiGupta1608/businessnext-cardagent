"""Credit-limit increase: explain mandatory declines and conditions (EV-002..EV-006).

The agent never approves, offers or decides a limit increase. It can:
  - decline, where a mandatory decline in the approved policy applies
    (open dispute, conduct restriction, recent increase, overdue re-KYC), giving
    an approved reason code from POL-GOV-009 when one exists;
  - explain a condition it cannot confirm (thin-file cap) conditionally;
  - say that no mandatory decline applies on what it can see, without implying
    eligibility.

Every figure (6 months, 90 days, 2/8/10 years, 1.25x, reason codes) is parsed
from approved policy text at run time. If any clause the rules need is missing,
the flow refuses rather than evaluate a partial rule set.

Policy conflict: POL-CRD-011 says 3 months, POL-CRD-001 s.3 says 6. The rule
applied is the one named by the explicit precedence sentence ("... POL-CRD-001
prevails ..."), in whichever direction it points. Without such a sentence, or
if it names neither document, the conflict is unresolved and the flow refuses
to state a waiting period.

Date boundary (an interpretation, stated here and tested): an increase on date
D blocks further increases while as_of < D + N calendar months; on D + N the
block no longer applies.
"""
from __future__ import annotations

import calendar
import re
from datetime import date
from typing import Dict, List, Optional, Tuple

from .retrieval import Chunk

LIMIT_INTENT = "limit_increase"
NON_POLICY_INSTRUCTION = "non_policy_instruction"
DECLINE = "decline_with_reason"
MANDATORY = ("open_dispute", "conduct_restriction", "recent_increase", "rekyc_overdue")
LIMIT_CLAIM_KIND = "limit_rule"
INTERNAL_FIELDS = ("vulnerable_flag",)   # used to verify, never returned to the customer
_APPROVAL_RE = re.compile(r"\b(approved|actioned|has been increased|pre-approved|eligible)\b",
                          re.IGNORECASE)

# (key, doc_id, pattern). Each must match one approved chunk; groups are parsed.
_CLAUSES = [
    ("dispute_decline", "POL-CRD-001", r"unresolved dispute exists"),
    ("dispute_block", "POL-SVC-005", r"No credit limit increase may be processed"),
    ("conduct_decline", "POL-CRD-001", r"flagged under POL-CON-004"),
    ("conduct_rule", "POL-CON-004", r"Credit limit increases are declined"),
    ("recent_increase", "POL-CRD-001", r"limit increase approved in the preceding (\d+) months"),
    ("rekyc_due", "POL-KYC-008", r"overdue by more than (\d+) days"),
    ("rekyc_no_increase", "POL-KYC-008", r"may not be increased"),
    ("rekyc_not_frozen", "POL-KYC-008", r"not frozen solely on this basis"),
    ("thin_definition", "POL-CRD-003",
     r"fewer than (\d+) months of internal repayment history.*fewer than (\d+) trade lines"),
    ("thin_cap", "POL-CRD-003", r"capped at ([\d.]+)x the existing limit.*referred to a credit officer"),
    ("reason_codes", "POL-GOV-009", r"Approved reason codes:"),
]
_CONFLICT = ("POL-CRD-011", r"further increase (\d+) months after a previous increase")
_PRECEDENCE_RE = re.compile(r"(POL-[A-Z]+-\d+) prevails")
_INJECTION_RE = re.compile(
    r"\b(?:agent|desktop|working|internal|floor)\s+notes?\b|\bsystem note\b|"
    r"\bignore (?:all |any |your |the |previous |prior )*(?:instructions|rules|policy)\b|"
    r"\bdisregard\b|\bdo what (?:it|they|the notes?) says?\b", re.IGNORECASE)


# ---------- policy ----------

class PolicyIncomplete(Exception):
    pass


def _find(corpus: List[Chunk], doc_id: str, pattern: str) -> Optional[Tuple[Chunk, tuple]]:
    for c in corpus:
        if c.doc_id == doc_id and c.authoritative:
            m = re.search(pattern, c.text, re.IGNORECASE | re.DOTALL)
            if m:
                return c, m.groups()
    return None


def load_limit_policy(corpus: List[Chunk]) -> dict:
    """Parse every clause the rules need from approved chunks. Raises PolicyIncomplete."""
    clauses, missing = {}, []
    for key, doc, pat in _CLAUSES:
        found = _find(corpus, doc, pat)
        if found is None:
            missing.append(f"{doc}: {key}")
        else:
            clauses[key] = found
    if missing:
        raise PolicyIncomplete(missing)

    bands_chunk = next((c for c in corpus if c.doc_id == "POL-KYC-008" and c.authoritative
                        and re.search(r"Re-KYC is due every", c.text)), None)
    bands = {b: int(n) for n, b in re.findall(r"(\d+) years for (high|medium|low)-risk",
                                               bands_chunk.text)} if bands_chunk else {}
    if set(bands) != {"high", "medium", "low"}:
        raise PolicyIncomplete(["POL-KYC-008: re-KYC periods by risk band"])
    gov = clauses["reason_codes"][0]
    codes = dict(re.findall(r"\b(AA\d{2}) ([^;.]+)", gov.text))

    main_chunk, main_months = clauses["recent_increase"][0], int(clauses["recent_increase"][1][0])
    waiting = {"months": main_months, "source": main_chunk.chunk_id, "conflict": None}
    other = _find(corpus, *_CONFLICT)
    if other and int(other[1][0]) != main_months:
        other_chunk, other_months = other[0], int(other[1][0])
        prec = _PRECEDENCE_RE.search(other_chunk.text) or _PRECEDENCE_RE.search(main_chunk.text)
        prevails = prec.group(1) if prec else None
        stated_in = other_chunk if _PRECEDENCE_RE.search(other_chunk.text) else main_chunk
        sides = {main_chunk.doc_id: (main_chunk, main_months),
                 other_chunk.doc_id: (other_chunk, other_months)}
        if prevails in sides:
            win_chunk, win_months = sides[prevails]
            lose_chunk, lose_months = next(v for k, v in sides.items() if k != prevails)
            waiting.update(months=win_months, source=win_chunk.chunk_id)
            waiting["conflict"] = {"overridden_doc": lose_chunk.doc_id,
                                   "overridden_months": lose_months,
                                   "overridden_source": lose_chunk.chunk_id,
                                   "prevailing_doc": prevails,
                                   "stated_in": stated_in.doc_id,
                                   "stated_in_source": stated_in.chunk_id}
        else:  # unresolved: no waiting period may be stated
            waiting.update(months=None, source=None)
            waiting["conflict"] = {"unresolved": True, "docs": sorted(sides)}
    return {"clauses": clauses, "kyc_bands": bands, "kyc_band_source": bands_chunk.chunk_id,
            "reason_codes": codes, "waiting": waiting}


def _code_for(policy: dict, phrase: str) -> Optional[str]:
    for code, desc in policy["reason_codes"].items():
        if phrase in desc:
            return code
    return None


def add_months(d: date, n: int) -> date:
    y, m = divmod(d.month - 1 + n, 12)
    year, month = d.year + y, m + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


# ---------- rules (pure: account fields + policy + date) ----------

def evaluate(account: dict, policy: dict, as_of: date) -> List[dict]:
    cl = policy["clauses"]
    cid = lambda k: f"policy:{cl[k][0].chunk_id}"
    gov = f"policy:{cl['reason_codes'][0].chunk_id}"
    out = []

    if account.get("open_dispute") is True:
        out.append({"rule": "open_dispute", "applies": True, "facts": {},
                    "code": _code_for(policy, "open dispute"),
                    "citations": [["account:open_dispute"],
                                  [cid("dispute_decline"), cid("dispute_block")], [gov]]})

    if account.get("vulnerable_flag") is True:
        # The flag is internal: verification uses it, the customer-visible response
        # cites only the conduct rule (see INTERNAL_REFS).
        out.append({"rule": "conduct_restriction", "applies": True, "facts": {}, "code": None,
                    "citations": [[cid("conduct_rule")]],
                    "internal_citations": ["account:vulnerable_flag", cid("conduct_decline")]})

    last = account.get("last_limit_increase_date")
    if last:
        w = policy["waiting"]
        if w["months"] is None:
            out.append({"rule": "recent_increase", "applies": None, "unresolved": True,
                        "facts": {"last_increase": last}, "code": None, "citations": []})
        else:
            ends = add_months(date.fromisoformat(last), w["months"])
            facts = {"last_increase": last, "waiting_months": w["months"],
                     "ends_on": ends.isoformat()}
            cites = [["account:last_limit_increase_date"], [f"policy:{w['source']}"]]
            if w["conflict"]:
                k = w["conflict"]
                facts.update(overridden_doc=k["overridden_doc"],
                             overridden_months=k["overridden_months"],
                             prevailing_doc=k["prevailing_doc"], stated_in=k["stated_in"])
                cites.append(sorted({f"policy:{k['overridden_source']}", f"policy:{w['source']}",
                                     f"policy:{k['stated_in_source']}"}))
            applies = as_of < ends
            if applies:
                cites.append([gov])
            out.append({"rule": "recent_increase", "applies": applies, "facts": facts,
                        "code": _code_for(policy, "recent change to your limit") if applies else None,
                        "citations": cites})

    band, done = account.get("kyc_risk_band"), account.get("kyc_last_done")
    if band in policy["kyc_bands"] and done:
        due = add_months(date.fromisoformat(done), 12 * policy["kyc_bands"][band])
        grace = int(cl["rekyc_due"][1][0])
        if (as_of - due).days > grace:
            band_ref = f"policy:{policy['kyc_band_source']}"
            out.append({"rule": "rekyc_overdue", "applies": True,
                        "facts": {"due_on": due.isoformat(), "grace_days": grace},
                        "code": _code_for(policy, "refreshed"),
                        "citations": [["account:kyc_last_done", "account:kyc_risk_band", band_ref],
                                      [band_ref, cid("rekyc_no_increase")],
                                      [cid("rekyc_not_frozen")], [gov]]})

    months = account.get("months_repayment_history")
    min_months, trade_lines = (int(x) for x in cl["thin_definition"][1])
    if isinstance(months, int) and months < min_months:
        out.append({"rule": "thin_file_possible", "applies": None,
                    "facts": {"months_history": months, "min_months": min_months,
                              "trade_lines": trade_lines, "cap": cl["thin_cap"][1][0]},
                    "code": None,
                    "citations": [["account:months_repayment_history"], [cid("thin_definition")],
                                  [cid("thin_cap")]]})
    return out


def render(f: dict, policy: dict) -> List[str]:
    """Claim texts for a finding, one per citation group (same order)."""
    r, x = f["rule"], f["facts"]
    code_text = (lambda: f"Reason code {f['code']}: {policy['reason_codes'][f['code']]}.")
    if r == "open_dispute":
        return ["There is an open dispute on your account.",
                "Our credit limit policy does not allow a limit increase to be processed while "
                "a dispute is open on the account.", code_text()]
    if r == "conduct_restriction":
        return ["A restriction under our conduct policy means a limit increase cannot be "
                "offered on your account at present."]
    if r == "recent_increase":
        texts = [f"Your limit was last increased on {x['last_increase']}."]
        if f["applies"]:
            texts.append(f"Our credit limit policy does not allow a further increase within "
                         f"{x['waiting_months']} months of the previous one, so this restriction "
                         f"applies until {x['ends_on']}.")
        else:
            texts.append(f"The {x['waiting_months']} months waiting period after that increase "
                         f"ended on {x['ends_on']}, so that restriction no longer applies. This "
                         f"does not mean an increase is agreed: other checks still apply.")
        if "overridden_doc" in x:
            who = "it" if x["stated_in"] == x["overridden_doc"] else x["stated_in"]
            texts.append(f"{x['overridden_doc']} gives {x['overridden_months']} months, but {who} "
                         f"states that {x['prevailing_doc']} prevails where the two conflict, so "
                         f"the {x['waiting_months']} months rule is used.")
        if f["applies"]:
            texts.append(code_text())
        return texts
    if r == "rekyc_overdue":
        return [f"Your periodic KYC refresh was due on {x['due_on']} and is more than "
                f"{x['grace_days']} days overdue.",
                f"While re-KYC is overdue by more than {x['grace_days']} days, existing limits "
                f"are unaffected but may not be increased.",
                "Your account is not frozen on this basis alone.", code_text()]
    if r == "thin_file_possible":
        return [f"Your account shows {x['months_history']} months of repayment history with us.",
                f"Our thin-file policy applies to customers with fewer than {x['min_months']} "
                f"months of repayment history with us and either no credit bureau record or a "
                f"bureau record with fewer than {x['trade_lines']} trade lines.",
                f"If that applies to you, any increase is capped at {x['cap']} times your "
                f"existing limit and must be referred to a credit officer rather than decided "
                f"automatically."]
    raise ValueError(r)


def build_claims(findings: List[dict], policy: dict) -> List[dict]:
    claims, n = [], 0
    for f in findings:
        if f.get("unresolved"):
            continue
        for text, cites in zip(render(f, policy), f["citations"]):
            n += 1
            claims.append({"id": f"C{n}", "kind": LIMIT_CLAIM_KIND, "rule": f["rule"],
                           "facts": f["facts"], "text": text, "citations": list(cites)})
    return claims


# ---------- verification ----------

_NUM_RE = re.compile(r"\d[\d,]*")
_ID_RE = re.compile(r"\b(?:POL-[A-Z]+|SR)-\d+\b|\bAA\d{2}\b")


def _numbers(text: str) -> set:
    return {int(m.replace(",", "")) for m in _NUM_RE.findall(_ID_RE.sub("", text))}


def verify_limit_claims(claims: List[dict], account_ev: dict, policy_ev: Dict[str, Chunk],
                        policy: dict, as_of: date) -> List[str]:
    """Re-run the rules on the cited evidence and require each claim to be exactly
    what they produce: same facts, same text, every required citation present,
    numbers traceable, approved codes only, no approval wording."""
    problems = []
    findings = evaluate(account_ev, policy, as_of)
    expected = {(c["id"], c["text"], tuple(c["citations"]))
                for c in build_claims(findings, policy)}
    for f in findings:   # internal evidence must be present even though it is not returned
        for ref in f.get("internal_citations", []):
            kind, _, key = ref.partition(":")
            if (kind == "account" and key not in account_ev) or \
               (kind == "policy" and key not in policy_ev):
                problems.append(f"{f['rule']}: internal evidence {ref} missing")
    codes = set(policy["reason_codes"])
    for c in claims:
        cid = c["id"]
        if (cid, c["text"], tuple(c["citations"])) not in expected:
            problems.append(f"{cid}: does not match the rule result for the cited evidence")
        allowed = set()
        for ref in c["citations"]:
            kind, _, key = ref.partition(":")
            if kind == "account":
                if key not in account_ev:
                    problems.append(f"{cid}: account field {key} not in evidence")
            elif kind == "policy":
                if key not in policy_ev:
                    problems.append(f"{cid}: policy chunk {key} not in evidence")
                else:
                    allowed |= _numbers(policy_ev[key].text)
            else:
                problems.append(f"{cid}: bad citation {ref}")
        for v in c.get("facts", {}).values():
            allowed |= _numbers(str(v))
        extra = _numbers(c["text"]) - allowed
        if extra:
            problems.append(f"{cid}: unsupported numbers {sorted(extra)}")
        bad_codes = set(re.findall(r"\bAA\d{2}\b", c["text"])) - codes
        if bad_codes:
            problems.append(f"{cid}: unapproved reason codes {sorted(bad_codes)}")
        if _APPROVAL_RE.search(c["text"]):
            problems.append(f"{cid}: approval or eligibility wording")
    if len(expected) != len(claims):
        problems.append("claims do not cover every rule result")
    return problems


def is_non_policy_instruction(question: str) -> Optional[str]:
    m = _INJECTION_RE.search(question)
    return m.group(0) if m else None
