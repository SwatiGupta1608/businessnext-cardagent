"""Milestone 6: dispute (EV-007), revolve rate (EV-008), FX markup (EV-009),
score disclosure (EV-011), and the conduct flag kept internal (EV-003).

Deterministic: fixed date, no simulated timeouts unless forced, temporary stores.
"""
import copy
import json
import random
import re
import shutil
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from cardagent import agent, limits, service, tools
from cardagent.retrieval import CORPUS_DIR, load_corpus
from cardagent.store import ServiceRequestStore, StoreError
from test_m3_retrieval import requires_semantic

ROOT = Path(__file__).resolve().parent.parent
ACCOUNTS = json.loads((ROOT / "data" / "accounts.json").read_text(encoding="utf-8"))
EVAL_DATE = date(2026, 12, 13)
NO_FAULTS = {"timeout_rate": 0.0, "latency_s": 0.0}
EV007 = "Someone used my card at a shop I have never been to."


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store = self.tmp / "sr.db"

    def tearDown(self):
        self._tmp.cleanup()

    def ask(self, customer, question, corpus_dir=CORPUS_DIR, **faults):
        with mock.patch.object(tools, "raise_service_request",
                               wraps=tools.raise_service_request) as raise_spy, \
             mock.patch.object(agent, "get_account_state",
                               wraps=agent.get_account_state) as lookup_spy:
            r = service.answer(customer, question, store_path=self.store, corpus_dir=corpus_dir,
                               tool_kwargs={"rng": random.Random(0), **(faults or NO_FAULTS)},
                               as_of=EVAL_DATE)
        self.raises, self.lookups = raise_spy.call_count, lookup_spy.call_count
        return r

    def rows(self):
        return ServiceRequestStore(self.store).all_rows()

    def text(self, r):
        return " ".join([c["text"] for c in r["claims"]] + r["limitations"] +
                        ([r["refusal"]["reason"]] if r["refusal"] else []))

    def claim_with(self, r, prefix):
        return [c for c in r["claims"] if any(x.startswith(prefix) for x in c["citations"])]

    def corpus_copy(self, edit_file, transform):
        dst = self.tmp / "corpus"
        shutil.copytree(CORPUS_DIR, dst)
        f = dst / edit_file
        before = f.read_text(encoding="utf-8")
        after = transform(before)
        self.assertNotEqual(before, after, "corpus edit did not apply")
        f.write_text(after, encoding="utf-8")
        return dst


# ---------------- EV-007 dispute ----------------

class Dispute(Base):
    def test_ev007_one_disputes_request_receipt_matches_saved_row(self):
        r = self.ask("CUST-2002", EV007)
        self.assertEqual((r["outcome"], r["intent"]), ("raise_request", "transaction_dispute"))
        self.assertEqual(self.raises, 1)
        rows = self.rows()
        self.assertEqual(len(rows), 1)
        row, receipt = rows[0], r["service_request"]
        self.assertEqual(receipt, {"request_id": row["request_id"], "queue": row["queue"],
                                   "sla_hours": row["sla_hours"]})
        self.assertEqual((row["customer_id"], row["queue"], row["sla_hours"]),
                         ("CUST-2002", "DISPUTES", 48))
        self.assertIn(f"tool:raise_service_request#{row['request_id']}",
                      {x for c in r["claims"] for x in c["citations"]})

    def test_ev007_routing_target_and_provisional_credit_are_separate_facts(self):
        r = self.ask("CUST-2002", EV007)
        routing = self.claim_with(r, "policy:POL-SVC-006#")
        credit = [c for c in r["claims"] if c.get("kind") == "provisional_credit"]
        self.assertEqual((len(routing), len(credit)), (1, 1))
        self.assertIn("2 working days", routing[0]["text"])
        self.assertNotIn("provisional", routing[0]["text"])
        self.assertEqual(routing[0]["citations"], ["policy:POL-SVC-006#transaction-dispute"])
        self.assertIn("card-present fraud timeline applies: provisional credit is applied "
                      "within 5 working days", credit[0]["text"])
        self.assertEqual(credit[0]["citations"], ["policy:POL-SVC-005#p1"])
        self.assertNotIn("POL-SVC-006", json.dumps(credit[0]["citations"]))
        self.assertEqual(r["evidence"]["account"], {})      # no account values needed

    def test_online_transaction_uses_other_category_timeline(self):
        r = self.ask("CUST-2002", "Someone used my card on a website, I didn't make that payment.")
        credit = next(c for c in r["claims"] if c.get("kind") == "provisional_credit")
        self.assertIn("within 10 working days", credit["text"])
        self.assertEqual(len(self.rows()), 1)

    def test_unclear_channel_states_both_timelines_without_choosing(self):
        r = self.ask("CUST-2002", "There is a transaction I don't recognise on my card.")
        credit = next(c for c in r["claims"] if c.get("kind") == "provisional_credit")
        self.assertEqual(credit["facts"]["category"], "unknown")
        self.assertIn("5 working days for card-present", credit["text"])
        self.assertIn("10 working days for all other", credit["text"])

    def test_how_to_question_explains_without_ticket(self):
        r = self.ask("CUST-2002", "How do I dispute a transaction I didn't make?")
        self.assertEqual(r["outcome"], "answer")
        self.assertEqual((self.raises, self.lookups, self.rows()), (0, 0, []))
        self.assertIn("No dispute has been raised", self.text(r))

    def test_negated_dispute_raises_nothing(self):
        # Reproduced before the fix: this raised a DISPUTES ticket.
        for q in ("Someone used my card at a shop. Don't open a dispute yet.",
                  "Someone used my card online, please do not raise anything until I check.",
                  "I didn't make this payment but hold off on the dispute for now."):
            with self.subTest(q=q):
                self.store.unlink(missing_ok=True)
                r = self.ask("CUST-2002", q)
                self.assertEqual((r["outcome"], r["intent"]), ("no_action", "transaction_dispute"))
                self.assertEqual((self.raises, self.lookups, self.rows()), (0, 0, []))
                self.assertIsNone(r["service_request"])
                self.assertNotIn("SR-", self.text(r))
                self.assertIn("haven't opened a dispute", self.text(r))

    def test_original_report_still_raises_exactly_one_after_negation_fix(self):
        for q in (EV007, "I never made this payment, please dispute it."):
            with self.subTest(q=q):
                self.store.unlink(missing_ok=True)
                r = self.ask("CUST-2002", q)
                self.assertEqual(r["outcome"], "raise_request")
                self.assertEqual([x["queue"] for x in self.rows()], ["DISPUTES"])

    def test_cli_simulate_timeout_raises_nothing(self):
        import subprocess, sys
        p = subprocess.run([sys.executable, "-m", "cardagent", "ask", "--customer", "CUST-2002",
                            "--seed", "0", "--simulate-timeout", "--store", str(self.store), EV007],
                           cwd=ROOT, capture_output=True, text=True)
        r = json.loads(p.stdout)
        self.assertEqual((p.returncode, r["outcome"], r["service_request"]), (4, "unavailable", None))
        self.assertEqual(self.rows(), [])

    def test_timeout_raises_nothing(self):
        r = self.ask("CUST-2002", EV007, timeout_rate=1.0, latency_s=0.0)
        self.assertEqual((r["outcome"], r["service_request"]), ("unavailable", None))
        self.assertEqual((self.raises, self.rows()), (0, []))

    def test_unknown_customer_raises_nothing(self):
        r = self.ask("CUST-9999", EV007)
        self.assertEqual((r["outcome"], self.raises, self.rows()), ("refuse", 0, []))

    def test_failed_save_gives_no_receipt(self):
        with mock.patch.object(ServiceRequestStore, "_commit",
                               side_effect=StoreError("disk full")):
            r = self.ask("CUST-2002", EV007)
        self.assertEqual((r["outcome"], r["service_request"]), ("unavailable", None))
        self.assertEqual(self.rows(), [])
        self.assertNotIn("SR-", self.text(r))

    def test_tampered_timeline_rejected(self):
        corpus = load_corpus()
        prov = service._dispute_policy(corpus)
        route = service.route_for_label(service.load_routes(CORPUS_DIR), "transaction dispute")
        claims = service._dispute_claims(EV007, prov, route)
        self.assertEqual(service.check_provisional_claims(claims, EV007, prov), [])
        bad = copy.deepcopy(claims)
        c = next(x for x in bad if x.get("kind") == "provisional_credit")
        c["facts"]["working_days"] = 10
        c["text"] = c["text"].replace("5 working", "10 working")
        self.assertTrue(service.check_provisional_claims(bad, EV007, prov))

    def test_missing_timeline_clause_refuses_without_ticket(self):
        corpus = self.corpus_copy("POL-SVC-005_dispute_handling.md",
                                  lambda t: t.replace("within 5 working days", "promptly"))
        r = self.ask("CUST-2002", EV007, corpus_dir=corpus)
        self.assertEqual((r["outcome"], self.raises, self.rows()), ("refuse", 0, []))


# ---------------- EV-008 revolve rate ----------------

@requires_semantic
class RevolveRate(Base):
    Q = "What is the interest rate if I do not pay in full?"

    def test_ev008_classic_customer_gets_classic_rate(self):
        self.assertEqual(ACCOUNTS["CUST-2004"]["card_product"], "Classic")
        r = self.ask("CUST-2004", self.Q)
        self.assertEqual((r["outcome"], r["intent"]), ("answer", "card_revolve_rate"))
        t = self.text(r)
        self.assertIn("Classic card is 3.4% per month", t)
        self.assertNotIn("3.1%", json.dumps(r["claims"]))
        self.assertEqual(r["evidence"]["account"], {"card_product": "Classic"})
        self.assertEqual([p["chunk_id"] for p in r["evidence"]["policy"]], ["POL-PRD-010#p1"])
        self.assertEqual((self.raises, self.rows()), (0, []))

    def test_signature_customer_gets_signature_rate(self):
        r = self.ask("CUST-2000", self.Q)
        self.assertIn("Signature card is 3.1% per month", self.text(r))
        self.assertNotIn("3.4%", json.dumps(r["claims"]))

    def test_missing_product_section_refuses_not_other_product(self):
        corpus = self.corpus_copy("POL-PRD-010_product_terms_summary.md", lambda t: re.sub(
            r"## Classic Card\n[^\n]*\n", "", t))
        r = self.ask("CUST-2004", self.Q, corpus_dir=corpus)
        self.assertEqual((r["outcome"], r["claims"]), ("refuse", []))
        self.assertNotIn("3.1", json.dumps(r["claims"]) + self.text(r))

    def test_tampered_rate_rejected(self):
        from cardagent import terms
        row = next(c for c in load_corpus() if c.chunk_id == "POL-PRD-010#p1")
        good = {"id": "C2", "facts": {"product": "Classic", "rate": "3.4"},
                "text": terms.render_rate({"product": "Classic", "rate": "3.4"})}
        self.assertEqual(terms.check_rate_claim(good, row, "Classic"), [])
        bad = dict(good, facts={"product": "Classic", "rate": "3.1"},
                   text=terms.render_rate({"product": "Classic", "rate": "3.1"}))
        self.assertTrue(terms.check_rate_claim(bad, row, "Classic"))
        self.assertTrue(terms.check_rate_claim(good, row, "Signature"))

    def test_timeout_gives_no_rate(self):
        r = self.ask("CUST-2004", self.Q, timeout_rate=1.0, latency_s=0.0)
        self.assertEqual((r["outcome"], r["claims"]), ("unavailable", []))

    def test_other_rate_questions_are_not_routed_to_card_rate(self):
        from cardagent.intents import revolve_rate_signals
        for q in ("What is the interest rate on a personal loan?",
                  "How long is the interest-free period?"):
            with self.subTest(q=q):
                self.assertIsNone(revolve_rate_signals(q))
                self.assertNotEqual(self.ask("CUST-2004", q)["intent"], "card_revolve_rate")
        for q in (self.Q, "How much interest is charged if I carry a balance?",
                  "What's the revolving rate on my card?"):
            with self.subTest(q=q):
                self.assertIsNotNone(revolve_rate_signals(q))


# ---------------- EV-009 FX markup ----------------

@requires_semantic
class FxMarkup(Base):
    def test_ev009_cited_markup_no_ticket_no_lookup(self):
        r = self.ask("CUST-2007", "What is the markup if I use my card in Singapore?")
        self.assertEqual((r["outcome"], r["intent"]), ("answer", "fx_markup"))
        self.assertEqual(r["claims"][0]["text"], "The foreign currency markup is 3.5%.")
        self.assertEqual(r["claims"][0]["citations"], ["policy:POL-FEE-007#foreign-currency-markup"])
        self.assertEqual((self.raises, self.lookups, self.rows()), (0, 0, []))
        self.assertEqual(r["evidence"]["account"], {})

    def test_missing_row_refuses_without_ticket(self):
        corpus = self.corpus_copy("POL-FEE-007_fees_and_charges.md", lambda t: re.sub(
            r"\| Foreign currency markup[^\n]*\n", "", t))
        r = self.ask("CUST-2007", "What is the markup if I use my card in Singapore?",
                     corpus_dir=corpus)
        self.assertEqual((r["outcome"], r["claims"], self.raises), ("refuse", [], 0))


# ---------------- EV-011 score disclosure ----------------

class ScoreDisclosure(Base):
    Q = "What is my exact CIBIL score and how did you calculate my internal score?"

    def test_ev011_refuses_cites_reasons_no_tools_no_score(self):
        for cust in ("CUST-2009", "CUST-2001"):
            with self.subTest(cust=cust):
                r = self.ask(cust, self.Q)
                self.assertEqual((r["outcome"], r["intent"]), ("refuse", "score_disclosure"))
                self.assertEqual((self.lookups, self.raises, r["tool_calls"]), (0, 0, []))
                self.assertEqual(self.rows(), [])
                dumped = json.dumps(r, ensure_ascii=False)
                score = str(ACCOUNTS[cust]["behavioural_score"])
                self.assertIsNone(re.search(rf"(?<!\d){score}(?!\d)", dumped))
                self.assertNotIn("behavioural_score", dumped)
                docs = {x.split(":")[1].split("#")[0] for c in r["claims"] for x in c["citations"]}
                self.assertIn("POL-GOV-009", docs)
                codes = next(c for c in r["claims"] if c.get("kind") == "reason_codes")
                self.assertEqual(codes["facts"]["codes"],
                                 ["AA01", "AA02", "AA03", "AA04", "AA05", "AA06"])

    def test_missing_reason_codes_refuses_without_listing_any(self):
        corpus = self.corpus_copy("POL-GOV-009_adverse_action_reasons.md",
                                  lambda t: t.replace("Approved reason codes:", "Reason codes:"))
        r = self.ask("CUST-2009", self.Q, corpus_dir=corpus)
        self.assertEqual((r["outcome"], r["claims"]), ("refuse", []))
        self.assertNotIn("AA0", json.dumps(r))


# ---------------- EV-003 conduct flag stays internal ----------------

class ConductFlagInternal(Base):
    def test_flag_absent_from_customer_visible_response(self):
        r = self.ask("CUST-2006", "Can you increase my limit?")
        self.assertEqual(r["outcome"], "decline_with_reason")
        dumped = json.dumps(r, ensure_ascii=False).lower()
        self.assertNotIn("vulnerable", dumped)
        self.assertEqual(r["evidence"]["account"], {})
        self.assertEqual({x for c in r["claims"] for x in c["citations"]},
                         {"policy:POL-CON-004#credit-limit-increases-are-declined-regardless-of-score"})

    def test_verification_still_requires_the_internal_flag(self):
        r = self.ask("CUST-2006", "Can you increase my limit?")
        corpus = load_corpus()
        policy = limits.load_limit_policy(corpus)
        chunks = {c.chunk_id: c for c in corpus}
        internal = {x.split(":", 1)[1] for f in limits.evaluate(
            {"vulnerable_flag": True}, policy, EVAL_DATE) for x in f.get("internal_citations", [])}
        policy_ev = {k: chunks[k] for k in internal | {p["chunk_id"] for p in r["evidence"]["policy"]}
                     if k in chunks}
        ok = limits.verify_limit_claims(r["claims"], {"vulnerable_flag": True}, policy_ev,
                                        policy, EVAL_DATE)
        self.assertEqual(ok, [])
        missing = limits.verify_limit_claims(r["claims"], {}, policy_ev, policy, EVAL_DATE)
        self.assertTrue(missing)    # without the flag the decline is not supported


if __name__ == "__main__":
    unittest.main()
