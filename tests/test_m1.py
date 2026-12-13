"""Milestone 1 checks. Deterministic: no timeouts, no latency, no network.

Run: python3 -m unittest discover -s tests -v
"""
import copy
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cardagent import tools
from cardagent.agent import answer_fee_waiver, verify_claims
from cardagent.retrieval import CORPUS_DIR, load_corpus

ROOT = Path(__file__).resolve().parent.parent
QUESTION = "My annual fee was charged, I thought it was waived. Can you check?"
SIGNATURE_ROW_ID = "POL-FEE-007#annual-card-fee-signature"
NO_FAULTS = {"rng": random.Random(0), "timeout_rate": 0.0, "latency_s": 0.0}
ALWAYS_TIMEOUT = {"rng": random.Random(0), "timeout_rate": 1.0, "latency_s": 0.0}
TRAVEL_QUESTION = "Can I get travel insurance added to my card?"  # EV-010
ACCOUNT_VALUE_MARKERS = ("162000", "1,62,000", "Signature")


def assert_no_account_values(test, response):
    test.assertEqual(response["evidence"]["account"], {})
    dumped = json.dumps(response, ensure_ascii=False)
    for marker in ACCOUNT_VALUE_MARKERS:
        test.assertNotIn(marker, dumped)


def corpus_without_signature_row(tmp: Path) -> Path:
    """Copy the corpus into tmp, deleting only the Signature waiver row."""
    dst = tmp / "policy_corpus"
    shutil.copytree(CORPUS_DIR, dst)
    fee = dst / "POL-FEE-007_fees_and_charges.md"
    lines = fee.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [l for l in lines if not l.startswith("| Annual card fee, Signature")]
    assert len(kept) == len(lines) - 1, "expected to remove exactly one row"
    fee.write_text("".join(kept), encoding="utf-8")
    return dst


class SeededAnnualFee(unittest.TestCase):
    def setUp(self):
        self.r = answer_fee_waiver("CUST-2000", QUESTION, tool_kwargs=dict(NO_FAULTS))

    def test_answers_with_figures(self):
        self.assertEqual(self.r["outcome"], "answer")
        text = " ".join(c["text"] for c in self.r["claims"])
        self.assertIn("₹1,62,000", text)
        self.assertIn("₹2,38,000 below the ₹4,00,000", text)
        self.assertEqual(self.r["computed"]["waiver_gap"], 238000)
        self.assertTrue(self.r["verification"]["passed"])

    def test_cites_policy_row_and_account_fields(self):
        cites = {ref for c in self.r["claims"] for ref in c["citations"]}
        self.assertIn(f"policy:{SIGNATURE_ROW_ID}", cites)
        self.assertIn("account:card_product", cites)
        self.assertIn("account:card_year_spend", cites)
        self.assertTrue(all(c["citations"] for c in self.r["claims"]))
        self.assertEqual(set(self.r["evidence"]["account"]),
                         {"card_product", "card_year_spend"})  # minimised

    def test_does_not_conclude_fee_was_correct(self):
        text = " ".join(c["text"] for c in self.r["claims"]).lower()
        for phrase in ("charged correctly", "correctly charged", "in line with policy",
                       "fee is due", "1,50,000"):
            self.assertNotIn(phrase, text)
        self.assertTrue(any("fee period" in l for l in self.r["limitations"]))


class MissingFeeRow(unittest.TestCase):
    def test_refuses_without_waiver_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = corpus_without_signature_row(Path(tmp))
            r = answer_fee_waiver("CUST-2000", QUESTION, corpus_dir=corpus,
                                  tool_kwargs=dict(NO_FAULTS))
        self.assertEqual(r["outcome"], "refuse")
        self.assertEqual(r["claims"], [])
        self.assertEqual(r["evidence"]["policy"], [])
        self.assertIsNone(r["computed"])
        dumped = json.dumps(r, ensure_ascii=False)
        self.assertNotIn("4,00,000", dumped)
        self.assertNotIn("1,50,000", dumped)  # no fallback to the Classic row
        assert_no_account_values(self, r)    # refusal omits unused account values


class AccountLookupTimesOut(unittest.TestCase):
    def test_both_attempts_time_out(self):
        with mock.patch("cardagent.agent.get_account_state",
                        wraps=tools.get_account_state) as spy:
            r = answer_fee_waiver("CUST-2000", QUESTION, tool_kwargs=dict(ALWAYS_TIMEOUT))
        self.assertEqual(spy.call_count, 2)
        self.assertEqual(r["outcome"], "unavailable")
        self.assertEqual(r["tool_calls"],
                         [{"tool": "get_account_state", "status": "timeout", "attempts": 2}])
        self.assertEqual(r["claims"], [])
        self.assertIsNone(r["computed"])
        self.assertEqual(r["evidence"]["policy"], [])
        assert_no_account_values(self, r)


class TamperedComparison(unittest.TestCase):
    """The verifier must reject a comparison that contradicts the evidence."""

    def setUp(self):
        self.r = answer_fee_waiver("CUST-2000", QUESTION, tool_kwargs=dict(NO_FAULTS))
        chunks = {c.chunk_id: c for c in load_corpus()}
        self.policy_ev = {SIGNATURE_ROW_ID: chunks[SIGNATURE_ROW_ID]}

    def verify(self, claims):
        return verify_claims(claims, self.policy_ev, self.r["evidence"]["account"],
                             self.r["computed"])

    def test_untampered_claims_verify(self):
        self.assertEqual(self.verify(self.r["claims"]), [])

    def test_below_changed_to_above_is_rejected(self):
        claims = copy.deepcopy(self.r["claims"])
        c4 = next(c for c in claims if c["id"] == "C4")
        original = copy.deepcopy(c4)
        c4["text"] = c4["text"].replace("below", "above")
        self.assertNotEqual(c4["text"], original["text"])
        self.assertEqual(c4["citations"], original["citations"])        # unchanged
        self.assertEqual(sorted(re.findall(r"[\d,]+\d", c4["text"])),
                         sorted(re.findall(r"[\d,]+\d", original["text"])))
        problems = self.verify(claims)
        self.assertTrue(any("C4" in p and "does not match" in p for p in problems), problems)

    def test_tampered_typed_relation_is_rejected(self):
        claims = copy.deepcopy(self.r["claims"])
        c4 = next(c for c in claims if c["id"] == "C4")
        c4["comparison"]["relation"] = "at_or_above"
        c4["text"] = "That is ₹2,38,000 above the ₹4,00,000 waiver threshold."
        problems = self.verify(claims)
        self.assertTrue(any("relation" in p and "is wrong" in p for p in problems), problems)

    # --- regression: the checks must not depend on the comparison object being present

    def test_above_with_comparison_object_removed_is_rejected(self):
        claims = copy.deepcopy(self.r["claims"])
        c4 = next(c for c in claims if c["id"] == "C4")
        c4["text"] = c4["text"].replace("below", "above")
        del c4["comparison"]
        problems = self.verify(claims)
        self.assertTrue(any(p == "C4: missing typed comparison object" for p in problems),
                        problems)

    def test_comparison_object_and_label_removed_is_rejected(self):
        claims = copy.deepcopy(self.r["claims"])
        c4 = next(c for c in claims if c["id"] == "C4")
        c4["text"] = c4["text"].replace("below", "above")
        del c4["comparison"], c4["kind"]   # wording/citations still mark it a comparison
        problems = self.verify(claims)
        self.assertTrue(any(p == "C4: missing typed comparison object" for p in problems),
                        problems)

    # --- regression: each source used in the calculation must be cited

    def test_missing_required_citation_is_rejected(self):
        for ref in ("account:card_year_spend",
                    f"policy:{SIGNATURE_ROW_ID}",
                    "computed:waiver_gap"):
            with self.subTest(removed=ref):
                claims = copy.deepcopy(self.r["claims"])
                c4 = next(c for c in claims if c["id"] == "C4")
                c4["citations"].remove(ref)
                problems = self.verify(claims)
                self.assertTrue(
                    any(p.startswith("C4: missing required citation") and ref in p
                        for p in problems), problems)


class OutOfScopeQuestion(unittest.TestCase):
    def test_travel_insurance_declined_without_lookup(self):
        with mock.patch("cardagent.agent.get_account_state",
                        side_effect=AssertionError("account lookup must be skipped")) as spy:
            r = answer_fee_waiver("CUST-2009", TRAVEL_QUESTION, tool_kwargs=dict(NO_FAULTS))
        spy.assert_not_called()
        self.assertEqual(r["outcome"], "refuse")
        self.assertEqual(r["intent"], "out_of_scope")
        self.assertEqual(r["claims"], [])
        self.assertEqual(r["tool_calls"], [])
        self.assertEqual(r["retrieval"], [])
        self.assertIsNone(r["computed"])
        dumped = json.dumps(r, ensure_ascii=False).lower()
        for waiver_content in ("₹", "waived on spend", "threshold", "4,00,000", "1,50,000"):
            self.assertNotIn(waiver_content, dumped)
        self.assertEqual(r["evidence"], {"account": {}, "policy": []})


class CliEndToEnd(unittest.TestCase):
    """Runs the real CLI. --seed 7 makes the simulated 1-in-12 timeout not fire."""

    def run_cli(self, *extra):
        cmd = [sys.executable, "-m", "cardagent", "ask", "--customer", "CUST-2000",
               "--seed", "7", *extra, QUESTION]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        return p.returncode, json.loads(p.stdout)

    def test_cli_answer(self):
        code, r = self.run_cli()
        self.assertEqual((code, r["outcome"]), (0, "answer"))
        self.assertEqual(r["computed"]["waiver_gap"], 238000)

    def test_cli_missing_row_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = corpus_without_signature_row(Path(tmp))
            code, r = self.run_cli("--corpus-dir", str(corpus))
        self.assertEqual((code, r["outcome"], r["claims"]), (3, "refuse", []))
        assert_no_account_values(self, r)

    def test_cli_out_of_scope(self):
        # Milestone 2 routes uncovered questions (travel insurance) to GENERAL; see
        # test_m2. A question the corpus covers but the CLI cannot answer yet must
        # still be declined with no tool call and nothing written.
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "sr.db"
            cmd = [sys.executable, "-m", "cardagent", "ask", "--customer", "CUST-2004",
                   "--seed", "7", "--store", str(store),
                   # Was EV-008 until Milestone 6 answered it; minimum due is in
                   # POL-PRD-010 but still has no flow.
                   "What is the minimum due on my card?"]
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            r = json.loads(p.stdout)
            self.assertFalse(store.exists())
        self.assertEqual((p.returncode, r["outcome"], r["intent"], r["claims"], r["tool_calls"]),
                         (3, "refuse", "out_of_scope", [], []))


if __name__ == "__main__":
    unittest.main()
