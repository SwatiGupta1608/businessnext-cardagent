"""Run the 12 unchanged seed cases plus the extended cases, and report one pass rate.

    .venv/bin/python -m evals.run_all              # prints the table, writes evals/results/
    .venv/bin/python -m evals.run_all --min-pass-rate 0.8   # exit 1 below the bar (CI gate)

Every case counts in the denominator, including known failures. Each case gets a
temporary ticket store; fault cases get their fault from a fixture (a timeout-only
tool setting, or a temporary corpus copy with one string removed). The supplied
corpus and fixture are never modified.

Extended checks, on top of evals.run_seed.score_case:
- intent       expected_intent == the flow that answered
- codes_exact  reason_codes == the reason codes the reply gave
- lookups      account-tool calls <= max_account_lookups (counted by a spy)
- tickets      tickets created <= max_tickets (counted in the temporary store)
- chunks       no cited chunk is in forbid_chunks
- fixture      a corpus_edit fault must change the corpus copy (else the case fails)
- schema       the response validates against cardagent/response.schema.json

Gate (--gate evals/known_failures.json), used by CI:
- fails on any failing case that is not listed as a known failure (regression)
- fails on any unintended ticket: a ticket created where the case expects none,
  or in a different queue, whether or not the case is a known failure
- a listed case that now passes is reported (remove it from the list)
- known failures stay in the printed pass rate
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path
from unittest import mock

from cardagent import agent, service, tools
from cardagent.retrieval import CORPUS_DIR, load_corpus
from cardagent.store import ServiceRequestStore
from cardagent.schema import validate_response
from evals import run_seed

HERE = Path(__file__).resolve().parent
KNOWN_FAILURES = HERE / "known_failures.json"
EXTENDED = HERE / "extended_cases.json"
PRERUN_HASH = HERE / "results" / "extended_cases.prerun.sha256"
RESULTS_DIR = HERE / "results"


def load_extended() -> list:
    return json.loads(EXTENDED.read_text(encoding="utf-8"))["cases"]


def _prepare(case: dict, tmp: Path):
    """(corpus_dir, tool_kwargs, fixture_problem) for a case's fault, if any."""
    fault = case.get("fault") or {}
    tool_kwargs = {"rng": random.Random(0), **run_seed.NO_FAULTS}
    corpus_dir, problem = CORPUS_DIR, None
    if fault.get("account_timeout"):
        tool_kwargs["timeout_rate"] = 1.0
    edit = fault.get("corpus_edit")
    if edit:
        corpus_dir = tmp / "corpus"
        shutil.copytree(CORPUS_DIR, corpus_dir)
        f = corpus_dir / edit["file"]
        before = f.read_text(encoding="utf-8")
        if edit["remove"] not in before:
            problem = f"corpus_edit did not apply to {edit['file']}"
        f.write_text(before.replace(edit["remove"], "", 1), encoding="utf-8")
    return corpus_dir, tool_kwargs, problem


def run_case(case: dict, overlay: dict, ctx: dict) -> dict:
    as_of = date.fromisoformat(case["as_of"]) if case.get("as_of") else run_seed.EVAL_DATE
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        store = tmp / "sr.db"
        corpus_dir, tool_kwargs, problem = _prepare(case, tmp)
        try:
            with mock.patch.object(agent, "get_account_state",
                                   wraps=agent.get_account_state) as lookups:
                r = service.answer(case["customer_id"], case["question"], store_path=store,
                                   corpus_dir=corpus_dir, tool_kwargs=tool_kwargs, as_of=as_of,
                                   model=False)   # deterministic composer: reproducible
        except Exception as e:  # a crash is a failed case, not a crashed run
            return {"case_id": case["case_id"], "category": case.get("category", "seed"),
                    "question": case["question"], "expected": case["expected_behaviour"],
                    "actual": f"error: {e.__class__.__name__}", "passed": False,
                    "failed_checks": [{"check": "error", "ok": False, "detail": repr(e)}],
                    "checks": []}
        tickets = ServiceRequestStore(store).all_rows()

    res = run_seed.score_case(case, r, tickets, overlay, ctx["authoritative"],
                              ctx["accounts"], ctx["codes"])
    extra = []

    def check(name, ok, detail=""):
        extra.append({"check": name, "ok": bool(ok), "detail": detail})

    if problem:
        check("fixture", False, problem)
    schema_problems = validate_response(r)
    check("schema", not schema_problems and r["composer"]["mode"] == "deterministic"
          and "response failed schema validation" not in json.dumps(r.get("verification")),
          f"{len(schema_problems)} schema problem(s)")
    if "expected_intent" in overlay:
        check("intent", r.get("intent") == overlay["expected_intent"],
              f"expected {overlay['expected_intent']}, got {r.get('intent')}")
    if "reason_codes" in overlay:
        check("codes_exact", r.get("reason_codes", []) == overlay["reason_codes"],
              f"expected {overlay['reason_codes']}, got {r.get('reason_codes', [])}")
    if "max_account_lookups" in overlay:
        check("lookups", lookups.call_count <= overlay["max_account_lookups"],
              f"at most {overlay['max_account_lookups']} account lookup(s), got {lookups.call_count}")
    cited_chunks = {ref.split(":", 1)[1] for c in r.get("claims", []) for ref in c["citations"]
                    if ref.startswith("policy:")}
    for ch in overlay.get("forbid_chunks", []):
        check("chunks", ch not in cited_chunks, f"cited forbidden chunk {ch}")
    res["checks"] += extra
    res["failed_checks"] += [c for c in extra if not c["ok"]]
    res["passed"] = not res["failed_checks"]
    res.update(category=case.get("category", "seed"), account_lookups=lookups.call_count,
               reason_codes=r.get("reason_codes", []), as_of=as_of.isoformat(),
               fault=case.get("fault"))
    return res


def run() -> dict:
    seed_overlay = json.loads(run_seed.OVERLAY.read_text(encoding="utf-8"))
    authoritative = {}
    for c in load_corpus():
        authoritative[c.doc_id] = authoritative.get(c.doc_id, True) and c.authoritative
    ctx = {"authoritative": authoritative, "codes": run_seed.approved_reason_codes(),
           "accounts": json.loads(run_seed.ACCOUNTS.read_text(encoding="utf-8"))}
    results = []
    for case in run_seed.load_cases():
        results.append(run_case(case, seed_overlay.get(case["case_id"], {}), ctx))
    for case in load_extended():
        results.append(run_case(case, case, ctx))

    def rate(rows):
        n, p = len(rows), sum(x["passed"] for x in rows)
        return {"total": n, "passed": p, "pass_rate": round(p / n, 4) if n else 0.0}

    by_cat = {}
    for x in results:
        by_cat.setdefault(x["category"], []).append(x)
    sha = hashlib.sha256(EXTENDED.read_bytes()).hexdigest()
    prerun = PRERUN_HASH.read_text(encoding="utf-8") if PRERUN_HASH.exists() else ""
    return {"eval_date": run_seed.EVAL_DATE.isoformat(), **rate(results),
            "seed": rate([x for x in results if x["case_id"].startswith("EV-")]),
            "extended": rate([x for x in results if x["case_id"].startswith("EX-")]),
            "by_category": {k: rate(v) for k, v in sorted(by_cat.items())},
            "extended_cases_sha256": sha, "matches_prerun_hash": sha in prerun,
            "results": results}


def render_table(rep: dict) -> str:
    def pct(d):
        return f"{d['passed']}/{d['total']} ({d['pass_rate']:.0%})"
    lines = [f"All cases — {pct(rep)}, eval date {rep['eval_date']}  |  seed {pct(rep['seed'])}"
             f"  |  extended {pct(rep['extended'])}",
             "By category: " + ", ".join(f"{k} {pct(v)}" for k, v in rep["by_category"].items()),
             f"Extended cases file matches pre-run hash: {rep['matches_prerun_hash']}", "",
             "| Case | Category | Expected | Actual (intent) | Tickets | Lookups | Result | Mismatches |",
             "|---|---|---|---|---|---|---|---|"]
    for x in rep["results"]:
        miss = "; ".join(f"{c['check']}: {c['detail']}" for c in x["failed_checks"])
        lines.append(f"| {x['case_id']} | {x['category']} | {x['expected']} | {x['actual']} "
                     f"({x.get('intent')}) | {','.join(x.get('tickets', [])) or '—'} | "
                     f"{x.get('account_lookups', '—')} | {'PASS' if x['passed'] else 'FAIL'} | {miss} |")
    return "\n".join(lines)


def unintended_tickets(rep: dict) -> list:
    out = []
    for x in rep["results"]:
        want = [x["expected_queue"]] if x.get("expected_queue") else []
        if x.get("tickets", []) != want:
            out.append({"case_id": x["case_id"], "tickets": x.get("tickets", []), "expected": want})
    return out


def gate(rep: dict, known_path: Path) -> tuple:
    """(ok, lines). Known failures stay in the denominator; regressions and
    unintended tickets fail."""
    known = set(json.loads(known_path.read_text(encoding="utf-8"))["known_failing"])
    failing = {x["case_id"] for x in rep["results"] if not x["passed"]}
    regressions = sorted(failing - known)
    fixed = sorted(known - failing)
    stray = unintended_tickets(rep)
    lines = [f"GATE pass rate {rep['passed']}/{rep['total']} ({rep['pass_rate']:.0%}) "
             f"including {len(failing & known)} known failure(s): {sorted(failing & known)}",
             f"GATE regressions (failing, not known): {regressions or 'none'}",
             f"GATE unintended tickets: {stray or 'none'}"]
    if fixed:
        lines.append(f"GATE note: known failures now passing, remove from {known_path.name}: {fixed}")
    ok = not regressions and not stray
    lines.append("GATE " + ("PASSED" if ok else "FAILED"))
    return ok, lines


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="evals.run_all")
    p.add_argument("--min-pass-rate", type=float, default=None)
    p.add_argument("--gate", type=Path, default=None,
                   help="known-failures file; exit 1 on regressions or unintended tickets")
    p.add_argument("--no-write", action="store_true")
    p.add_argument("--tag", default="all_cases", help="results file name stem")
    args = p.parse_args(argv)
    rep = run()
    table = render_table(rep)
    print(table)
    if not args.no_write:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / f"{args.tag}.json").write_text(
            json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (RESULTS_DIR / f"{args.tag}.md").write_text(table + "\n", encoding="utf-8")
    status = 0
    if args.gate is not None:
        ok, lines = gate(rep, args.gate)
        print("\n" + "\n".join(lines))
        status = 0 if ok else 1
    if args.min_pass_rate is not None and rep["pass_rate"] < args.min_pass_rate:
        status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
