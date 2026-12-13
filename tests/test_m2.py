"""Milestone 2 checks: raise_service_request and routing flows.

Deterministic: temporary storage, no timeouts or latency unless forced.
Run: python3 -m unittest discover -s tests -v
"""
import json
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cardagent import agent, service, tools
from cardagent.retrieval import CORPUS_DIR
from cardagent.routing import WORKING_DAY_HOURS, load_routes, sla_to_hours
from cardagent.store import ServiceRequestStore

ROOT = Path(__file__).resolve().parent.parent
TRAVEL_Q = "Can I get travel insurance added to my card?"          # EV-010
LOST_Q = "I've lost my card. Please block it and send a replacement."
HOW_TO_BLOCK_Q = "How do I block my card if I lose it?"
DONT_BLOCK_Q = "Don't block it now"
NO_FAULTS = {"timeout_rate": 0.0, "latency_s": 0.0}
ALWAYS_TIMEOUT = {"timeout_rate": 1.0, "latency_s": 0.0}
GENERAL_RULE = "POL-SVC-006#p8"
CARD_RULE = "POL-SVC-006#card-block-or-replacement"


def faults(**kw):
    return {"rng": random.Random(0), **kw}


class TempStore(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store = self.tmp / "sr.db"
        # A path whose parent is a regular file: every write to it fails for real.
        blocker = self.tmp / "not_a_dir"
        blocker.write_text("x")
        self.broken_store = blocker / "sr.db"

    def tearDown(self):
        self._tmp.cleanup()

    def rows(self, path=None):
        return ServiceRequestStore(path or self.store).all_rows()

    def assert_receipt_matches_saved_row(self, receipt, customer_id):
        self.assertEqual(set(receipt), {"request_id", "queue", "sla_hours"})  # tools.md contract
        saved = [r for r in self.rows() if r["request_id"] == receipt["request_id"]]
        self.assertEqual(len(saved), 1)
        row = saved[0]
        self.assertEqual((row["queue"], row["sla_hours"], row["customer_id"]),
                         (receipt["queue"], receipt["sla_hours"], customer_id))


# ---------- the tool ----------

class RaiseServiceRequestTool(TempStore):
    def test_receipts_match_saved_rows(self):
        r1 = tools.raise_service_request("CUST-2009", "GENERAL", "needs review",
                                         store_path=self.store)
        r2 = tools.raise_service_request("CUST-2002", "CARDS_URGENT", "lost card",
                                         store_path=self.store)
        self.assertEqual(r1, {"request_id": "SR-000001", "queue": "GENERAL", "sla_hours": 24})
        self.assertEqual(r2, {"request_id": "SR-000002", "queue": "CARDS_URGENT", "sla_hours": 4})
        self.assert_receipt_matches_saved_row(r1, "CUST-2009")
        self.assert_receipt_matches_saved_row(r2, "CUST-2002")
        self.assertEqual(len(self.rows()), 2)

    def test_invalid_queue_creates_nothing(self):
        for bad in ("CARD_URGENT", "general", "Card block or replacement", "TRAVEL", ""):
            with self.subTest(category=bad):
                with self.assertRaises(tools.InvalidCategory):
                    tools.raise_service_request("CUST-2009", bad, "x", store_path=self.store)
        self.assertEqual(self.rows(), [])
        self.assertFalse(self.store.exists())

    def test_unknown_customer_creates_nothing(self):
        with self.assertRaises(tools.CustomerNotFound):
            tools.raise_service_request("CUST-9999", "GENERAL", "x", store_path=self.store)
        self.assertEqual(self.rows(), [])
        self.assertFalse(self.store.exists())

    def test_failed_write_gives_no_receipt(self):
        with self.assertRaises(tools.RequestNotSaved):
            tools.raise_service_request("CUST-2009", "GENERAL", "x",
                                        store_path=self.broken_store)
        self.assertFalse(self.broken_store.exists())

    def test_failed_read_back_leaves_no_row_or_receipt(self):
        with mock.patch.object(ServiceRequestStore, "_get",
                               side_effect=sqlite3.OperationalError("read failed")):
            with self.assertRaises(tools.RequestNotSaved):
                tools.raise_service_request("CUST-2009", "GENERAL", "x", store_path=self.store)
        self.assertEqual(self.rows(), [])  # inserted row was rolled back, not committed

    def test_mismatched_read_back_leaves_no_row(self):
        with mock.patch.object(ServiceRequestStore, "_get", return_value={"request_id": "x"}):
            with self.assertRaises(tools.RequestNotSaved):
                tools.raise_service_request("CUST-2009", "GENERAL", "x", store_path=self.store)
        self.assertEqual(self.rows(), [])

    def test_failed_commit_leaves_no_row_or_receipt(self):
        with mock.patch.object(ServiceRequestStore, "_commit",
                               side_effect=sqlite3.OperationalError("database is locked")):
            with self.assertRaises(tools.RequestNotSaved):
                tools.raise_service_request("CUST-2009", "GENERAL", "x", store_path=self.store)
        self.assertEqual(self.rows(), [])

    def test_store_usable_after_rolled_back_failure(self):
        with mock.patch.object(ServiceRequestStore, "_get",
                               side_effect=sqlite3.OperationalError("read failed")):
            with self.assertRaises(tools.RequestNotSaved):
                tools.raise_service_request("CUST-2009", "GENERAL", "x", store_path=self.store)
        r = tools.raise_service_request("CUST-2009", "GENERAL", "y", store_path=self.store)
        self.assertEqual(r["request_id"], "SR-000001")  # no id was burned by the failure
        self.assert_receipt_matches_saved_row(r, "CUST-2009")

    def test_insert_failure_rolls_back(self):
        with mock.patch.object(ServiceRequestStore, "_insert",
                               side_effect=sqlite3.OperationalError("disk I/O error")):
            with self.assertRaises(tools.RequestNotSaved):
                tools.raise_service_request("CUST-2009", "GENERAL", "x", store_path=self.store)
        self.assertEqual(self.rows(), [])  # table exists, no partial row

    def test_sla_conversion_is_documented_and_applied(self):
        self.assertEqual(WORKING_DAY_HOURS, 24)
        self.assertEqual(sla_to_hours("4 hours"), 4)
        self.assertEqual(sla_to_hours("1 working day"), 24)
        self.assertEqual(sla_to_hours("2 working days"), 48)
        routes = load_routes()
        self.assertEqual((routes["GENERAL"].sla_text, routes["GENERAL"].sla_hours),
                         ("1 working day", 24))
        self.assertEqual((routes["CARDS_URGENT"].sla_text, routes["CARDS_URGENT"].sla_hours),
                         ("4 hours", 4))


# ---------- the flows ----------

class TravelInsuranceDeclinedAndRouted(TempStore):
    def ask(self, store=None, **kw):
        return service.answer("CUST-2009", TRAVEL_Q, store_path=store or self.store,
                              tool_kwargs=faults(**(kw or NO_FAULTS)))

    def test_declines_and_creates_one_general_request(self):
        r = self.ask()
        self.assertEqual((r["outcome"], r["intent"]), ("refuse", "not_covered_by_policy"))
        self.assertFalse(r["coverage"]["covered"])
        self.assertEqual(r["coverage"]["terms"], ["travel", "insurance"])
        self.assertEqual(r["service_request"]["queue"], "GENERAL")
        self.assertEqual(len(self.rows()), 1)
        self.assert_receipt_matches_saved_row(r["service_request"], "CUST-2009")

        cites = {ref for c in r["claims"] for ref in c["citations"]}
        self.assertIn(f"policy:{GENERAL_RULE}", cites)
        self.assertIn(f"tool:raise_service_request#{r['service_request']['request_id']}", cites)
        text = " ".join(c["text"] for c in r["claims"])
        self.assertIn("within 1 working day", text)       # policy wording, not "24 hours"
        self.assertNotIn("24 hours", text)
        self.assertTrue(r["verification"]["passed"])
        self.assertEqual(r["evidence"]["account"], {})
        self.assertEqual([t["tool"] for t in r["tool_calls"]],
                         ["get_account_state", "raise_service_request"])

    def test_failed_write_no_receipt_or_success_claim(self):
        r = self.ask(store=self.broken_store)
        self.assertEqual(r["outcome"], "refuse")
        self.assertIsNone(r["service_request"])
        self.assertEqual(r["tool_calls"][-1]["status"], "not_saved")
        dumped = json.dumps(r)
        self.assertNotIn("SR-", dumped)
        self.assertNotIn("has been raised", dumped)
        self.assertFalse(any(ref.startswith("tool:") for c in r["claims"]
                             for ref in c["citations"]))
        self.assertIn("none has been created", r["refusal"]["reason"])

    def test_timeout_creates_no_request(self):
        with mock.patch.object(tools, "raise_service_request") as spy:
            r = self.ask(**ALWAYS_TIMEOUT)
        spy.assert_not_called()
        self.assertEqual(r["outcome"], "unavailable")
        self.assertIsNone(r["service_request"])
        self.assertFalse(self.store.exists())

    def test_unknown_customer_creates_no_request(self):
        r = service.answer("CUST-9999", TRAVEL_Q, store_path=self.store,
                           tool_kwargs=faults(**NO_FAULTS))
        self.assertEqual(r["outcome"], "refuse")
        self.assertIsNone(r["service_request"])
        self.assertFalse(self.store.exists())


class LostCardRouted(TempStore):
    def ask(self, store=None, corpus_dir=CORPUS_DIR):
        return service.answer("CUST-2002", LOST_Q, store_path=store or self.store,
                              corpus_dir=corpus_dir, tool_kwargs=faults(**NO_FAULTS))

    def test_creates_one_cards_urgent_request(self):
        r = self.ask()
        self.assertEqual((r["outcome"], r["intent"]),
                         ("raise_request", "card_block_or_replacement"))
        self.assertEqual(r["service_request"],
                         {"request_id": "SR-000001", "queue": "CARDS_URGENT", "sla_hours": 4})
        self.assertEqual(len(self.rows()), 1)
        self.assert_receipt_matches_saved_row(r["service_request"], "CUST-2002")
        self.assertEqual(r["service_target"], {"text": "4 hours", "source": CARD_RULE})
        text = " ".join(c["text"] for c in r["claims"])
        self.assertIn("service target of 4 hours", text)
        self.assertNotIn("has been blocked", text)        # raising != blocking
        self.assertTrue(any("does not itself block" in l for l in r["limitations"]))
        cites = {ref for c in r["claims"] for ref in c["citations"]}
        self.assertIn(f"policy:{CARD_RULE}", cites)
        self.assertTrue(r["verification"]["passed"])

    def test_failed_write_no_receipt_or_success_claim(self):
        r = self.ask(store=self.broken_store)
        self.assertEqual(r["outcome"], "unavailable")
        self.assertIsNone(r["service_request"])
        self.assertEqual(r["claims"], [])
        dumped = json.dumps(r)
        self.assertNotIn("SR-", dumped)
        self.assertNotIn("has been raised", dumped)

    def test_failed_read_back_reports_unsaved_and_leaves_no_row(self):
        with mock.patch.object(ServiceRequestStore, "_get",
                               side_effect=sqlite3.OperationalError("read failed")):
            r = self.ask()
        self.assertEqual(r["outcome"], "unavailable")
        self.assertEqual(r["tool_calls"][-1]["status"], "not_saved")
        self.assertIsNone(r["service_request"])
        self.assertNotIn("SR-", json.dumps(r))
        self.assertEqual(self.rows(), [])  # what the customer is told matches the store

    def test_missing_routing_rule_creates_nothing(self):
        corpus = self.tmp / "corpus"
        shutil.copytree(CORPUS_DIR, corpus)
        svc = corpus / "POL-SVC-006_service_request_routing.md"
        svc.write_text("".join(l for l in svc.read_text().splitlines(keepends=True)
                               if "CARDS_URGENT" not in l))
        r = self.ask(corpus_dir=corpus)
        self.assertEqual(r["outcome"], "refuse")
        self.assertIsNone(r["service_request"])
        self.assertFalse(self.store.exists())


class CardBlockInformationVersusAction(TempStore):
    """Only an explicit request to block or replace may raise a ticket."""

    def ask(self, question):
        with mock.patch.object(tools, "raise_service_request",
                               wraps=tools.raise_service_request) as raise_spy, \
             mock.patch.object(agent, "get_account_state",
                               wraps=agent.get_account_state) as lookup_spy:
            r = service.answer("CUST-2002", question, store_path=self.store,
                               tool_kwargs=faults(**NO_FAULTS))
        return r, raise_spy.call_count, lookup_spy.call_count

    def test_how_to_question_creates_no_ticket(self):
        r, raises, lookups = self.ask(HOW_TO_BLOCK_Q)
        self.assertEqual((r["outcome"], r["intent"]), ("answer", "card_block_info"))
        self.assertEqual((raises, lookups), (0, 0))
        self.assertFalse(self.store.exists())
        self.assertIsNone(r["service_request"])
        self.assertEqual(r["tool_calls"], [])
        self.assertEqual(r["claims"][0]["citations"], [f"policy:{CARD_RULE}"])
        self.assertIn("4 hours", r["claims"][0]["text"])
        self.assertTrue(r["verification"]["passed"])
        dumped = json.dumps(r)
        self.assertNotIn("SR-", dumped)
        self.assertNotIn("Your request", dumped)                 # receipt-claim wording
        self.assertFalse(any(c["kind"] == "service_request" for c in r["claims"]))
        self.assertTrue(any(l.startswith("No request has been raised") for l in r["limitations"]))

    def test_dont_block_creates_no_ticket(self):
        r, raises, lookups = self.ask(DONT_BLOCK_Q)
        self.assertEqual((r["outcome"], r["intent"]), ("no_action", "card_block_not_requested"))
        self.assertEqual((raises, lookups), (0, 0))
        self.assertFalse(self.store.exists())   # neither CARDS_URGENT nor GENERAL
        self.assertIsNone(r["service_request"])
        self.assertEqual((r["claims"], r["tool_calls"]), ([], []))
        self.assertTrue(any("haven't raised" in l for l in r["limitations"]))

    def test_explicit_lost_card_request_creates_exactly_one_ticket(self):
        r, raises, lookups = self.ask(LOST_Q)
        self.assertEqual((r["outcome"], r["intent"]),
                         ("raise_request", "card_block_or_replacement"))
        self.assertEqual((raises, lookups), (1, 1))
        rows = self.rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["queue"], "CARDS_URGENT")
        self.assert_receipt_matches_saved_row(r["service_request"], "CUST-2002")

    def test_classifier_phrasings(self):
        cases = {
            service.INFO: ["How do I block my card if I lose it?",
                           "How can I get a replacement card?",
                           "What should I do if my card is stolen? Do I need to block it?"],
            service.NEGATED: ["Don't block it now", "Please don\u2019t block my card",
                              "No need to block it, I found it", "Do not replace my card yet"],
            service.ACT: [LOST_Q, "I can't find my card, please block it",
                          "Can you block my card? I lost it.",
                          "My card was stolen, block it please"],
            None: ["My annual fee was charged", TRAVEL_Q],
        }
        for expected, questions in cases.items():
            for q in questions:
                with self.subTest(q=q):
                    self.assertEqual(service.classify_card_block(q), expected)


# ---------- the CLI ----------

class CliRouting(TempStore):
    def run_cli(self, customer, question):
        cmd = [sys.executable, "-m", "cardagent", "ask", "--customer", customer,
               "--seed", "7", "--store", str(self.store), question]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        return p.returncode, json.loads(p.stdout)

    def test_cli_travel_insurance(self):
        code, r = self.run_cli("CUST-2009", TRAVEL_Q)
        self.assertEqual((code, r["outcome"], r["service_request"]["queue"]),
                         (3, "refuse", "GENERAL"))
        self.assert_receipt_matches_saved_row(r["service_request"], "CUST-2009")

    def test_cli_how_to_and_dont_block_create_nothing(self):
        for q, outcome in ((HOW_TO_BLOCK_Q, "answer"), (DONT_BLOCK_Q, "no_action")):
            with self.subTest(q=q):
                code, r = self.run_cli("CUST-2002", q)
                self.assertEqual((code, r["outcome"], r["service_request"]), (0, outcome, None))
        self.assertFalse(self.store.exists())

    def test_cli_lost_card(self):
        code, r = self.run_cli("CUST-2002", LOST_Q)
        self.assertEqual((code, r["outcome"], r["service_request"]["queue"]),
                         (0, "raise_request", "CARDS_URGENT"))
        self.assert_receipt_matches_saved_row(r["service_request"], "CUST-2002")


if __name__ == "__main__":
    unittest.main()
