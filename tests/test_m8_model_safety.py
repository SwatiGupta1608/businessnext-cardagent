"""Model safety: facts, refusals and ticket confirmations are rendered by code.

Regression: a model reply that changes "below" to "above" while keeping every
number passed the old free-text output check (reproduced 2026-12-13). The model
may now only choose presentation options from fixed lists; it never writes text
that reaches the customer.
"""
import json
import random
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS

from cardagent import compose, service

FEE_Q = "My annual fee was charged, I thought it was waived. Can you check?"
DISPUTE_Q = "Someone used my card at a shop I have never been to."
NO_FAULTS = {"timeout_rate": 0.0, "latency_s": 0.0}


def client_returning(text, calls=None):
    def create(**kw):
        if calls is not None:
            calls.append(kw)
        return NS(content=[NS(type="text", text=text)], stop_reason="end_turn",
                  model="claude-opus-5-5", usage=NS(input_tokens=120, output_tokens=14))
    return NS(beta=NS(messages=NS(create=create)))


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.n = 0

    def tearDown(self):
        self._tmp.cleanup()

    def ask(self, customer, q, model=False, client=None):
        self.n += 1
        return service.answer(customer, q, store_path=Path(self._tmp.name) / f"{self.n}.db",
                              tool_kwargs={"rng": random.Random(0), **NO_FAULTS},
                              as_of=date(2026, 12, 13), model=model, model_client=client)


class BelowAboveRegression(Base):
    def test_model_reply_flipping_below_to_above_is_rejected(self):
        det = self.ask("CUST-2000", FEE_Q)["reply"]
        self.assertIn("below", det)
        flipped = det.replace("below", "above")
        self.assertEqual(sorted(compose._numbers(flipped)), sorted(compose._numbers(det)))
        r = self.ask("CUST-2000", FEE_Q, model="claude-opus-5-5", client=client_returning(flipped))
        self.assertEqual(r["composer"]["mode"], "deterministic")
        self.assertIn("below", r["reply"])
        self.assertNotIn("above", r["reply"])
        self.assertEqual(r["reply"], det)

    def test_text_smuggled_into_a_choice_field_is_rejected(self):
        for bad in ({"opening": "Your spend is above the threshold.", "layout": "paragraph"},
                    {"opening": "thanks", "layout": "paragraph", "note": "above"},
                    {"opening": "thanks"},
                    ["thanks", "paragraph"]):
            with self.subTest(bad=bad):
                r = self.ask("CUST-2000", FEE_Q, model="m", client=client_returning(json.dumps(bad)))
                self.assertEqual((r["composer"]["mode"], r["composer"]["fallback_reason"]),
                                 ("deterministic", "invalid_choice"))
                self.assertNotIn("above", r["reply"])


class PresentationOnly(Base):
    def verified_texts(self, r):
        return ([r["refusal"]["reason"]] if r["refusal"] else []) + \
               [c["text"] for c in r["claims"]] + list(r["limitations"])

    def test_valid_choice_keeps_every_verified_text_verbatim(self):
        calls = []
        r = self.ask("CUST-2000", FEE_Q, model="claude-opus-5-5",
                     client=client_returning('{"opening": "thanks", "layout": "list"}', calls))
        self.assertEqual(r["composer"]["mode"], "model")
        for t in self.verified_texts(r):
            self.assertIn(t, r["reply"])
        self.assertTrue(r["reply"].startswith(compose.OPENINGS["thanks"]))
        self.assertIn("\n- ", r["reply"])

    def test_model_sees_no_customer_data(self):
        calls = []
        self.ask("CUST-2000", FEE_Q, model="m",
                 client=client_returning('{"opening": "none", "layout": "paragraph"}', calls))
        sent = calls[0]["messages"][0]["content"]
        for leak in ("CUST-2000", "annual fee", "1,62,000", "4,00,000", "below", "Signature"):
            self.assertNotIn(leak, sent)
        self.assertEqual(set(json.loads(sent)), {"outcome", "fact_count", "notice_count",
                                                 "has_refusal", "allowed_openings",
                                                 "allowed_layouts"})

    def test_opening_must_suit_the_outcome(self):
        r = self.ask("CUST-2000", FEE_Q, model="m",          # answer: no apology opening
                     client=client_returning('{"opening": "sorry", "layout": "paragraph"}'))
        self.assertEqual(r["composer"]["fallback_reason"], "invalid_choice")

    def test_ticket_confirmation_and_refusal_stay_deterministic(self):
        r = self.ask("CUST-2002", DISPUTE_Q, model="m",
                     client=client_returning('{"opening": "noted", "layout": "list"}'))
        self.assertEqual(r["composer"]["mode"], "model")
        receipt = r["service_request"]["request_id"]
        self.assertIn(f"Your request {receipt} has been raised with the DISPUTES queue.", r["reply"])
        r = self.ask("CUST-2009", "What is my exact CIBIL score?", model="m",
                     client=client_returning('{"opening": "sorry", "layout": "paragraph"}'))
        self.assertIn(r["refusal"]["reason"], r["reply"])
        for t in self.verified_texts(r):
            self.assertIn(t, r["reply"])

    def test_free_text_reply_is_never_used(self):
        r = self.ask("CUST-2000", FEE_Q, model="m",
                     client=client_returning("Good news: your fee will be refunded."))
        self.assertEqual(r["composer"]["fallback_reason"], "invalid_choice")
        self.assertNotIn("refund", r["reply"])


if __name__ == "__main__":
    unittest.main()
