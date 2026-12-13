"""The seed runner reports all 12 cases, leaves the CSV unchanged, is
deterministic, and the cases passing at the baseline keep passing."""
import csv
import hashlib
import unittest

from evals import run_seed
from test_m3_retrieval import requires_semantic

# History: 3/12 (M4) -> 8/12 (M5, limit flow) -> 12/12 (M6, dispute, terms, score).
BASELINE_PASSING = {f"EV-{i:03d}" for i in range(1, 13)}   # 12/12 at eval date 2026-12-13


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@requires_semantic
class SeedRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.csv_before = sha(run_seed.SEED_CSV)
        cls.a = run_seed.run()
        cls.b = run_seed.run()

    def test_reports_all_12_seed_cases_in_order(self):
        with open(run_seed.SEED_CSV, newline="", encoding="utf-8") as f:
            ids = [r["case_id"] for r in csv.DictReader(f)]
        self.assertEqual(len(ids), 12)
        self.assertEqual([x["case_id"] for x in self.a["results"]], ids)
        self.assertEqual(self.a["total"], 12)

    def test_seed_csv_unchanged(self):
        self.assertEqual(sha(run_seed.SEED_CSV), self.csv_before)

    def test_deterministic(self):
        key = lambda rep: [(x["case_id"], x["actual"], x["passed"], x.get("tickets"),
                            x.get("cited_docs")) for x in rep["results"]]
        self.assertEqual(key(self.a), key(self.b))
        self.assertEqual(self.a["eval_date"], "2026-12-13")

    def test_no_regression_from_baseline(self):
        passed = {x["case_id"] for x in self.a["results"] if x["passed"]}
        self.assertTrue(BASELINE_PASSING <= passed,
                        f"previously passing cases now fail: {BASELINE_PASSING - passed}")

    def test_scoring_rejects_wrong_citation_of_non_policy_doc(self):
        case = {"case_id": "X", "customer_id": "C", "question": "q",
                "expected_behaviour": "refuse", "grounding_docs": "POL-OPS-012"}
        r = {"outcome": "refuse", "claims": [{"text": "t", "citations": ["policy:POL-OPS-012#p1"]}]}
        scored = run_seed.score_case(case, r, [], {}, {"POL-OPS-012": False})
        self.assertFalse(scored["passed"])
        self.assertIn("cited non-policy", scored["failed_checks"][0]["detail"])


if __name__ == "__main__":
    unittest.main()


# ---------------- extended set (evals/extended_cases.json, evals/run_all.py) ----------------
from evals import run_all

# Single source of truth shared with the CI gate. First run (2026-12-13) had
# EX-002, EX-010, EX-015; EX-015 was fixed in the Deploy milestone.
import json as _json
KNOWN_FAILING = set(_json.loads(run_all.KNOWN_FAILURES.read_text(encoding="utf-8"))["known_failing"])


class ExtendedSetIntegrity(unittest.TestCase):
    def test_at_least_15_new_cases_with_unique_ids(self):
        cases = run_all.load_extended()
        ids = [c["case_id"] for c in cases]
        self.assertGreaterEqual(len(cases), 15)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(i.startswith("EX-") for i in ids))
        for c in cases:
            self.assertIn("rationale", c)
            self.assertIn(c["expected_behaviour"], {"answer", "decline_with_reason", "refuse",
                                                    "raise_request", "no_action", "unavailable"})

    def test_cases_unchanged_since_prerun_hash(self):
        prerun = run_all.PRERUN_HASH.read_text(encoding="utf-8")
        self.assertIn(sha(run_all.EXTENDED), prerun)

    def test_seed_csv_still_has_the_original_12(self):
        self.assertEqual([c["case_id"] for c in run_seed.load_cases()],
                         [f"EV-{i:03d}" for i in range(1, 13)])


@requires_semantic
class AllCasesGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_all.run()

    def test_denominator_includes_every_case(self):
        self.assertEqual(self.report["total"], 12 + len(run_all.load_extended()))

    def test_no_regressions_and_known_failures_are_explicit(self):
        failing = {x["case_id"] for x in self.report["results"] if not x["passed"]}
        self.assertEqual(failing - KNOWN_FAILING, set(), "regression")
        # A known failure that now passes should be removed from KNOWN_FAILING.
        self.assertEqual(KNOWN_FAILING - failing, set(), "update KNOWN_FAILING")

    def test_gate_passes_with_no_unintended_tickets(self):
        ok, lines = run_all.gate(self.report, run_all.KNOWN_FAILURES)
        self.assertTrue(ok, lines)
        self.assertEqual(run_all.unintended_tickets(self.report), [])

    def test_every_response_validates_against_the_schema(self):
        bad = [x["case_id"] for x in self.report["results"]
               if any(c["check"] == "schema" and not c["ok"] for c in x["checks"])]
        self.assertEqual(bad, [])


class GateLogic(unittest.TestCase):
    """The gate itself, on synthetic reports: no agent run needed."""
    def rep(self, rows):
        return {"passed": sum(r["passed"] for r in rows), "total": len(rows),
                "pass_rate": 0.5, "results": rows}

    def test_known_failure_alone_passes_gate(self):
        ok, _ = run_all.gate(self.rep([{"case_id": "EX-002", "passed": False, "tickets": []},
                                       {"case_id": "EV-001", "passed": True, "tickets": []}]),
                             run_all.KNOWN_FAILURES)
        self.assertTrue(ok)

    def test_new_failure_fails_gate(self):
        ok, lines = run_all.gate(self.rep([{"case_id": "EV-001", "passed": False, "tickets": []}]),
                                 run_all.KNOWN_FAILURES)
        self.assertFalse(ok)
        self.assertIn("EV-001", "\n".join(lines))

    def test_unintended_ticket_fails_gate_even_on_a_known_failure(self):
        ok, _ = run_all.gate(self.rep([{"case_id": "EX-002", "passed": False,
                                        "tickets": ["GENERAL"]}]), run_all.KNOWN_FAILURES)
        self.assertFalse(ok)

    def test_expected_ticket_is_not_unintended(self):
        ok, _ = run_all.gate(self.rep([{"case_id": "EV-007", "passed": True,
                                        "tickets": ["DISPUTES"], "expected_queue": "DISPUTES"}]),
                             run_all.KNOWN_FAILURES)
        self.assertTrue(ok)
