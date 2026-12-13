"""Deterministic runner for the unchanged data/eval_seed.csv.

    .venv/bin/python -m evals.run_seed            # prints the table, writes evals/results/
    .venv/bin/python -m evals.run_seed --min-pass-rate 0.5   # exit 1 below the bar (CI gate)

Determinism:
- every case gets its own temporary ticket store
- the account tool runs with no simulated timeout and no latency (timeouts
  are covered by the unit tests, not by this baseline)
- the evaluation date is fixed (EVAL_DATE) for date-sensitive policy checks
- retrieval uses the local embedding model, which is deterministic on CPU

A case passes only if every check passes:
- outcome      actual outcome == expected_behaviour
- verified     an "answer" passed claim verification
- citations    every authoritative grounding doc is cited; a non-policy
               grounding doc (e.g. POL-OPS-012) must NOT be cited
- routing      expected_queue (from the overlay) is the single ticket created;
               an "answer" must create no ticket
- content      must_include / must_include_any / must_not_include
- privacy      forbid_account_fields are absent from returned evidence;
               never_disclose_fields: the fixture value appears nowhere in the response
- tickets      max_tickets: no more tickets than this
- absent       absent_from_json: strings that must not appear anywhere in the JSON
- codes        every AA## reason code in the reply is approved in POL-GOV-009
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import tempfile
from datetime import date
from pathlib import Path
from typing import List

from cardagent import service
from cardagent.retrieval import load_corpus
from cardagent.store import ServiceRequestStore

ROOT = Path(__file__).resolve().parent.parent
SEED_CSV = ROOT / "data" / "eval_seed.csv"
ACCOUNTS = ROOT / "data" / "accounts.json"   # read only to check non-disclosure
OVERLAY = Path(__file__).resolve().parent / "seed_expectations.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
EVAL_DATE = date(2026, 12, 13)
NO_FAULTS = {"timeout_rate": 0.0, "latency_s": 0.0}


def load_cases() -> List[dict]:
    with open(SEED_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _docs(field: str) -> List[str]:
    return [d.strip() for d in field.split(",") if d.strip()]


def _text(r: dict) -> str:
    parts = [c["text"] for c in r.get("claims", [])] + list(r.get("limitations", []))
    if r.get("refusal"):
        parts.append(r["refusal"]["reason"])
    return " ".join(parts)


def approved_reason_codes() -> set:
    codes = set()
    for c in load_corpus():
        if c.doc_id == "POL-GOV-009" and c.authoritative:
            codes |= set(re.findall(r"\bAA\d{2}\b", c.text))
    return codes


def score_case(case: dict, r: dict, tickets: List[dict], overlay: dict,
               authoritative: dict, accounts: dict = None, codes: set = None) -> dict:
    exp = case["expected_behaviour"]
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    check("outcome", r["outcome"] == exp, f"expected {exp}, got {r['outcome']}")
    if exp == "answer":
        check("verified", (r.get("verification") or {}).get("passed") is True,
              "claim verification did not pass")

    cited = sorted({ref.split(":", 1)[1].split("#")[0]
                    for c in r.get("claims", []) for ref in c["citations"]
                    if ref.startswith("policy:")})
    grounding = _docs(case["grounding_docs"])
    required = [d for d in grounding if authoritative.get(d, False)]
    not_policy = [d for d in grounding if d in authoritative and not authoritative[d]]
    missing = [d for d in required if d not in cited]
    wrongly_cited = [d for d in not_policy if d in cited]
    check("citations", not missing and not wrongly_cited,
          "; ".join(filter(None, [f"missing {missing}" if missing else "",
                                  f"cited non-policy {wrongly_cited}" if wrongly_cited else ""])))

    queues = [t["queue"] for t in tickets]
    want_q = overlay.get("expected_queue")
    if want_q:
        check("routing", queues == [want_q], f"expected one {want_q} ticket, got {queues or 'none'}")
    elif exp == "answer":
        check("routing", queues == [], f"an answer must not create tickets, got {queues}")

    text = _text(r)
    for s in overlay.get("must_include", []):
        check("content", s in text, f"missing {s!r}")
    if overlay.get("must_include_any"):
        check("content", any(s in text for s in overlay["must_include_any"]),
              f"none of {overlay['must_include_any']}")
    for s in overlay.get("must_not_include", []):
        check("content", s.lower() not in text.lower(), f"contains forbidden {s!r}")
    for f in overlay.get("forbid_account_fields", []):
        check("privacy", f not in (r.get("evidence") or {}).get("account", {}),
              f"returned account field {f}")
    if overlay.get("never_disclose_fields"):
        record = (accounts or {}).get(case["customer_id"], {})
        dumped = json.dumps(r, ensure_ascii=False)
        for f in overlay["never_disclose_fields"]:
            leaked = f in record and re.search(rf"(?<!\d){re.escape(str(record[f]))}(?!\d)", dumped)
            check("privacy", not leaked, f"value of {f} appears in the response")
    if overlay.get("absent_from_json"):
        dumped_lower = json.dumps(r, ensure_ascii=False).lower()
        for word in overlay["absent_from_json"]:
            check("privacy", word.lower() not in dumped_lower, f"{word!r} appears in the response")
    if "max_tickets" in overlay:
        check("tickets", len(queues) <= overlay["max_tickets"],
              f"at most {overlay['max_tickets']} ticket(s), got {queues}")
    if codes is not None:
        used = set(re.findall(r"\bAA\d{2}\b", text))
        check("codes", used <= codes, f"unapproved reason codes {sorted(used - codes)}")

    failed = [c for c in checks if not c["ok"]]
    return {"case_id": case["case_id"], "customer_id": case["customer_id"],
            "question": case["question"], "expected": exp,
            "actual": r["outcome"], "intent": r.get("intent"),
            "cited_docs": cited, "required_docs": required, "tickets": queues,
            "expected_queue": want_q, "date_sensitive": bool(overlay.get("date_sensitive")),
            "passed": not failed, "failed_checks": failed, "checks": checks}


def run(cases=None) -> dict:
    cases = cases if cases is not None else load_cases()
    overlay = json.loads(OVERLAY.read_text(encoding="utf-8"))
    authoritative = {}
    for c in load_corpus():
        authoritative[c.doc_id] = authoritative.get(c.doc_id, True) and c.authoritative
    accounts = json.loads(ACCOUNTS.read_text(encoding="utf-8"))
    codes = approved_reason_codes()
    results = []
    for case in cases:
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "sr.db"
            try:
                r = service.answer(case["customer_id"], case["question"], store_path=store,
                                   tool_kwargs={"rng": random.Random(0), **NO_FAULTS},
                                   as_of=EVAL_DATE, model=False)   # deterministic composer
            except Exception as e:  # a crash is a failed case, not a crashed run
                results.append({"case_id": case["case_id"], "expected": case["expected_behaviour"],
                                "actual": f"error: {e.__class__.__name__}", "passed": False,
                                "failed_checks": [{"check": "error", "ok": False,
                                                   "detail": repr(e)}]})
                continue
            tickets = ServiceRequestStore(store).all_rows()
        results.append(score_case(case, r, tickets, overlay.get(case["case_id"], {}),
                                  authoritative, accounts, codes))
    passed = sum(1 for x in results if x["passed"])
    return {"eval_date": EVAL_DATE.isoformat(), "total": len(results), "passed": passed,
            "pass_rate": round(passed / len(results), 4) if results else 0.0,
            "results": results}


def render_table(report: dict) -> str:
    lines = [f"Seed baseline — {report['passed']}/{report['total']} passed "
             f"({report['pass_rate']:.0%}), eval date {report['eval_date']}", "",
             "| Case | Expected | Actual (intent) | Cited / required | Tickets / expected | Result | Mismatches |",
             "|---|---|---|---|---|---|---|"]
    for x in report["results"]:
        cites = f"{','.join(x.get('cited_docs', [])) or '—'} / {','.join(x.get('required_docs', [])) or '—'}"
        routes = f"{','.join(x.get('tickets', [])) or '—'} / {x.get('expected_queue') or '—'}"
        miss = "; ".join(f"{c['check']}: {c['detail']}" for c in x["failed_checks"]) or ""
        lines.append(f"| {x['case_id']} | {x['expected']} | {x['actual']} ({x.get('intent')}) "
                     f"| {cites} | {routes} | {'PASS' if x['passed'] else 'FAIL'} | {miss} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="evals.run_seed")
    p.add_argument("--min-pass-rate", type=float, default=None,
                   help="exit 1 if the pass rate is below this (0-1)")
    p.add_argument("--no-write", action="store_true", help="do not write evals/results/")
    args = p.parse_args(argv)

    report = run()
    table = render_table(report)
    print(table)
    if not args.no_write:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "seed_baseline.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (RESULTS_DIR / "seed_baseline.md").write_text(table + "\n", encoding="utf-8")
    if args.min_pass_rate is not None and report["pass_rate"] < args.min_pass_rate:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
