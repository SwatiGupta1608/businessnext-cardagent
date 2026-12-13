"""Milestone 4 checks: intent classification is separate from evidence checking.

- intents.py decides the flow (pure word rules; no retrieval, no scores)
- the fee flow decides whether it can answer (hybrid retrieval on the
  customer's words, product match, threshold parse, claim verification)
Neither alone produces a waiver claim or a tool action.

Run with the project venv (semantic channel required):
    .venv/bin/python -m unittest discover -s tests -v
"""
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cardagent import service, tools
from cardagent.intents import annual_fee_signals, is_annual_fee_question
from cardagent.retrieval import build_retriever
from cardagent.store import ServiceRequestStore
from test_m3_retrieval import (ALLOW_NO_SEMANTIC, EMBEDDER, SIG, CLASSIC,
                               corpus_without_signature_row, requires_semantic)

ROOT = Path(__file__).resolve().parent.parent
ORIGINAL_Q = "My annual fee was charged, I thought it was waived. Can you check?"
PARAPHRASE_Q = "Does my yearly card charge qualify for an exemption?"
TRAVEL_Q = "Can I get travel insurance added to my card?"
MARKUP_Q = "What is the markup if I use my card in Singapore?"
NO_FAULTS = {"timeout_rate": 0.0, "latency_s": 0.0}


def run(customer, question, store, corpus_dir=None):
    """service.answer with a spy on raise_service_request. Returns (response, tickets)."""
    kw = {"corpus_dir": corpus_dir} if corpus_dir else {}
    with mock.patch.object(tools, "raise_service_request",
                           wraps=tools.raise_service_request) as spy:
        r = service.answer(customer, question, store_path=store,
                           tool_kwargs={"rng": random.Random(0), **NO_FAULTS}, **kw)
    return r, spy.call_count


class IntentRulesArePure(unittest.TestCase):
    """Classification only: no retrieval, no account, no scores."""

    def test_fee_questions(self):
        for q in (ORIGINAL_Q, PARAPHRASE_Q, "Will my annual membership fee be waived?",
                  "Is the yearly cost exempted if I spend enough?"):
            with self.subTest(q=q):
                self.assertTrue(is_annual_fee_question(q))

    def test_not_fee_questions(self):
        for q in (TRAVEL_Q, MARKUP_Q, "Is there an exemption on the late payment charge?",
                  "What is the interest rate if I do not pay in full?",
                  "I've lost my card. Please block it and send a replacement."):
            with self.subTest(q=q):
                self.assertFalse(is_annual_fee_question(q))

    def test_signals_explain_the_match(self):
        s = annual_fee_signals(PARAPHRASE_Q)
        self.assertEqual((s["charge_words"], s["annual_or_waiver_words"]),
                         (["charge"], ["exemption", "yearly"]))


@requires_semantic
class ParaphraseEndToEnd(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = Path(self._tmp.name) / "sr.db"

    def tearDown(self):
        self._tmp.cleanup()

    def test_paraphrase_answers_with_citations_and_zero_tickets(self):
        r, tickets = run("CUST-2000", PARAPHRASE_Q, self.store)
        self.assertEqual((r["outcome"], r["intent"]), ("answer", "annual_fee_waiver_check"))
        self.assertEqual(tickets, 0)
        self.assertFalse(self.store.exists())
        self.assertIsNone(r["service_request"])
        cites = {ref for c in r["claims"] for ref in c["citations"]}
        self.assertTrue({f"policy:{SIG}", "account:card_product",
                         "account:card_year_spend", "computed:waiver_gap"} <= cites)
        text = " ".join(c["text"] for c in r["claims"])
        self.assertIn("₹2,38,000 below the ₹4,00,000", text)
        self.assertTrue(r["verification"]["passed"])
        ev = r["authorization"]["evidence"]
        self.assertEqual((ev["row"], ev["fused_rank"]), (SIG, 1))
        self.assertIsNotNone(ev["semantic_rank"])

    def test_paraphrase_cli(self):
        cmd = [sys.executable, "-m", "cardagent", "ask", "--customer", "CUST-2000", "--seed", "7",
               "--store", str(self.store), PARAPHRASE_Q]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        r = json.loads(p.stdout)
        self.assertEqual((p.returncode, r["outcome"], r["service_request"]), (0, "answer", None))
        self.assertFalse(self.store.exists())

    def test_original_question_still_answers(self):
        r, tickets = run("CUST-2000", ORIGINAL_Q, self.store)
        self.assertEqual((r["outcome"], tickets), ("answer", 0))
        self.assertIn(f"policy:{SIG}", {x for c in r["claims"] for x in c["citations"]})

    def test_travel_insurance_still_refuses_with_one_general_request(self):
        r, tickets = run("CUST-2009", TRAVEL_Q, self.store)
        self.assertEqual((r["outcome"], r["intent"], tickets), ("refuse", "not_covered_by_policy", 1))
        rows = ServiceRequestStore(self.store).all_rows()
        self.assertEqual([x["queue"] for x in rows], ["GENERAL"])
        self.assertEqual(r["service_request"]["request_id"], rows[0]["request_id"])


@requires_semantic
class NeitherSignalAuthorizesAlone(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store = self.tmp / "sr.db"
        self.retriever = build_retriever()

    def tearDown(self):
        self._tmp.cleanup()

    def test_high_retrieval_rank_without_fee_intent_gives_no_waiver_claim(self):
        for q, customer in ((TRAVEL_Q, "CUST-2009"), (MARKUP_Q, "CUST-2007")):
            with self.subTest(q=q):
                top2 = [h.chunk.chunk_id for h in self.retriever.search_detailed(q, k=2)]
                self.assertTrue({SIG, CLASSIC} & set(top2))   # waiver row ranks high...
                r, _ = run(customer, q, self.store)
                self.assertNotEqual(r["intent"], "annual_fee_waiver_check")  # ...but not routed
                text = json.dumps([r["claims"], r["evidence"]], ensure_ascii=False)
                self.assertNotIn("waived on spend", text)
                self.assertIsNone(r["computed"])

    def test_fee_intent_without_row_refuses_with_no_claim_or_ticket(self):
        corpus = corpus_without_signature_row(self.tmp)
        for q in (ORIGINAL_Q, PARAPHRASE_Q):
            with self.subTest(q=q):
                r, tickets = run("CUST-2000", q, self.store, corpus_dir=corpus)
                self.assertEqual((r["outcome"], r["intent"]), ("refuse", "annual_fee_waiver_check"))
                self.assertEqual((r["claims"], tickets), ([], 0))
                self.assertIsNone(r["authorization"]["evidence"]["row"])
                self.assertIn(CLASSIC, [x["chunk_id"] for x in r["retrieval"]])  # seen, rejected
                self.assertNotIn("1,50,000", json.dumps(r, ensure_ascii=False))
        self.assertFalse(self.store.exists())


if __name__ == "__main__":
    unittest.main()
