"""Deploy milestone: EX-015 fix, response schema, redacted traces, optional model
with deterministic fallback. No live credential and no network are needed: the
model is exercised through a fake client, and the real SDK path is pointed at a
closed local port.
"""
import copy
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from cardagent import agent, compose, schema, service, tools, trace
from cardagent.store import ServiceRequestStore

ROOT = Path(__file__).resolve().parent.parent
ACCOUNTS = json.loads((ROOT / "data" / "accounts.json").read_text(encoding="utf-8"))
EVAL_DATE = date(2026, 12, 13)
NO_FAULTS = {"timeout_rate": 0.0, "latency_s": 0.0}
TIMEOUT = {"timeout_rate": 1.0, "latency_s": 0.0}
SENSITIVE = ("name", "current_limit", "statement_balance", "minimum_due", "due_date",
             "card_year_spend", "last_limit_increase_date", "kyc_last_done",
             "avg_utilisation_3m", "behavioural_score")
FEE_Q = "My annual fee was charged, I thought it was waived. Can you check?"
DISPUTE_Q = "Someone used my card at a shop I have never been to."

try:
    import jsonschema
except ImportError:
    jsonschema = None


class FakeClient:
    """Duck-types client.beta.messages.create; records every request."""
    def __init__(self, text=None, stop="end_turn", exc=None, model="claude-opus-5-5",
                 usage=(812, 64)):
        self.calls, self.text, self.stop, self.exc = [], text, stop, exc
        self.model, self.usage = model, usage
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.text)], stop_reason=self.stop,
            model=self.model,
            usage=SimpleNamespace(input_tokens=self.usage[0], output_tokens=self.usage[1]))


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = Path(self._tmp.name) / "sr.db"

    def tearDown(self):
        self._tmp.cleanup()

    def ask(self, customer, question, faults=NO_FAULTS, model=False, client=None):
        with mock.patch.object(agent, "get_account_state",
                               wraps=agent.get_account_state) as spy:
            r, t = service.answer_with_trace(
                customer, question, store_path=self.store, as_of=EVAL_DATE,
                tool_kwargs={"rng": random.Random(0), **faults}, model=model, model_client=client)
        self.lookups = spy.call_count
        return r, t

    def rows(self):
        return [x["queue"] for x in ServiceRequestStore(self.store).all_rows()]


# ---------------- EX-015 ----------------

class StolenCardInfo(Base):
    def test_ex015_cited_answer_no_lookup_no_ticket(self):
        for q in ("If my card gets stolen, what happens?", "What should I do if I lose my card?",
                  "What happens if my card goes missing?"):
            with self.subTest(q=q):
                self.store.unlink(missing_ok=True)
                r, _ = self.ask("CUST-2000", q)
                self.assertEqual((r["outcome"], r["intent"]), ("answer", "card_block_info"))
                self.assertEqual((self.lookups, self.rows(), r["service_request"]), (0, [], None))
                self.assertEqual(r["claims"][0]["citations"],
                                 ["policy:POL-SVC-006#card-block-or-replacement"])
                self.assertIn("4 hours", r["reply"])

    def test_explicit_lost_card_request_still_raises_one(self):
        for q in ("I lost my card, please block it.", "My card was stolen, block it now."):
            with self.subTest(q=q):
                self.store.unlink(missing_ok=True)
                r, _ = self.ask("CUST-2000", q)
                self.assertEqual((r["outcome"], self.rows()), ("raise_request", ["CARDS_URGENT"]))

    def test_travel_insurance_still_routes_general(self):
        r, _ = self.ask("CUST-2000", "Can I get travel insurance added to my card?")
        self.assertEqual((r["outcome"], self.rows()), ("refuse", ["GENERAL"]))

    def test_loss_statement_without_question_or_action_is_not_classified(self):
        self.assertIsNone(service.classify_card_block("My card was stolen."))


# ---------------- schema ----------------

class ResponseSchema(Base):
    def responses(self):
        out = []
        for cust, q, f in (("CUST-2000", FEE_Q, NO_FAULTS), ("CUST-2000", FEE_Q, TIMEOUT),
                           ("CUST-2002", DISPUTE_Q, NO_FAULTS), ("CUST-2001", "I would like a "
                            "higher limit please.", NO_FAULTS),
                           ("CUST-9999", "Can you increase my limit?", NO_FAULTS)):
            self.store.unlink(missing_ok=True)
            out.append(self.ask(cust, q, f)[0])
        return out

    def test_real_responses_validate(self):
        for r in self.responses():
            self.assertEqual(schema.validate_response(r), [], r["outcome"])

    def invalid_variants(self, r):
        def v(fn):
            x = copy.deepcopy(r)
            fn(x)
            return x
        return {
            "score in evidence": v(lambda x: x["evidence"]["account"].update(behavioural_score=1)),
            "claim without citation": v(lambda x: x["claims"][0].update(citations=[])),
            "unknown citation form": v(lambda x: x["claims"][0].update(citations=["web:x"])),
            "raise_request without receipt": v(lambda x: x.update(outcome="raise_request",
                                                                  service_request=None)),
            "answer not verified": v(lambda x: x.update(verification={"passed": False})),
            "bad receipt id": v(lambda x: x.update(service_request={
                "request_id": "SR-1", "queue": "GENERAL", "sla_hours": 24})),
            "unexpected key": v(lambda x: x.update(debug="x")),
            "refuse without reason": v(lambda x: x.update(outcome="refuse", refusal=None)),
        }

    def test_invalid_variants_rejected(self):
        r = self.ask("CUST-2000", FEE_Q)[0]
        for name, bad in self.invalid_variants(r).items():
            with self.subTest(name=name):
                self.assertTrue(schema.validate_response(bad))

    @unittest.skipIf(jsonschema is None, "jsonschema not installed (CI installs it)")
    def test_validator_agrees_with_reference_library(self):
        ref = jsonschema.Draft202012Validator(schema.load_schema())
        r = self.ask("CUST-2000", FEE_Q)[0]
        samples = self.responses() + list(self.invalid_variants(r).values())
        for s in samples:
            self.assertEqual(schema.validate_response(s) == [], ref.is_valid(s))

    def test_schema_failure_fails_closed_and_keeps_receipt(self):
        with mock.patch.object(service, "validate_response",
                               side_effect=[["$.x: forced"], []]):
            r, t = self.ask("CUST-2002", DISPUTE_Q)
        self.assertEqual(r["outcome"], "unavailable")
        self.assertEqual(r["claims"], [])
        self.assertEqual(self.rows(), ["DISPUTES"])           # the saved ticket is not hidden
        self.assertIsNotNone(r["service_request"])
        self.assertIn(r["service_request"]["request_id"], r["reply"])
        self.assertIn({"name": "schema_validation", "status": "invalid"},
                      [{k: s[k] for k in ("name", "status")} for s in t["spans"]])


# ---------------- traces ----------------

class Traces(Base):
    GENERATED = ("request_id", "timestamp", "customer_ref", "question_sha256", "total_ms")

    def assert_redacted(self, t, customer, question):
        # Hashes, ids, timestamps and durations are produced by code and can match a
        # value by coincidence ("640" inside a hex hash), so they are removed first;
        # everything else is searched with digit boundaries.
        import re
        rest = {k: v for k, v in t.items() if k not in self.GENERATED}
        rest["spans"] = [{k: v for k, v in sp.items() if k != "ms"} for sp in t["spans"]]
        dumped = json.dumps(rest, ensure_ascii=False)
        self.assertNotIn(customer, json.dumps(t))
        self.assertNotIn(question, json.dumps(t, ensure_ascii=False))
        for f in SENSITIVE:
            v = ACCOUNTS[customer].get(f)
            if v is not None:
                self.assertIsNone(re.search(rf"(?<![\d.]){re.escape(str(v))}(?![\d.])", dumped),
                                  f"{f} value in trace")

    def test_answer_trace_has_ids_timings_and_no_values(self):
        r, t = self.ask("CUST-2000", FEE_Q)
        self.assertEqual(t["request_id"], r["request_id"])
        names = [s["name"] for s in t["spans"]]
        for n in ("retrieval_index", "retrieval_search", "get_account_state", "schema_validation"):
            self.assertIn(n, names)
        self.assertTrue(all(isinstance(s["ms"], float) and s["ms"] >= 0 for s in t["spans"]))
        self.assertEqual(t["tool_errors"], [])
        self.assertEqual((t["prompt_version"], t["composer_mode"]),
                         (compose.PROMPT_VERSION, "deterministic"))
        self.assertEqual((t["model_used"], t["input_tokens"], t["output_tokens"]), (None, None, None))
        self.assertEqual(t["model_fallback_reason"], "model_disabled")
        self.assertEqual(t["account_fields_cited"], sorted(r["evidence"]["account"]))
        self.assert_redacted(t, "CUST-2000", FEE_Q)

    def test_timeout_trace_records_each_attempt_and_errors(self):
        r, t = self.ask("CUST-2000", FEE_Q, TIMEOUT)
        attempts = [s for s in t["spans"] if s["name"] == "get_account_state"]
        self.assertEqual([(s["attempt"], s["status"], s["error"]) for s in attempts],
                         [(1, "timeout", "UpstreamTimeout"), (2, "timeout", "UpstreamTimeout")])
        self.assertEqual(len(t["tool_errors"]), 2)
        self.assertEqual(t["outcome"], "unavailable")

    def test_ticket_trace_has_receipt_id_and_queue_only(self):
        r, t = self.ask("CUST-2002", DISPUTE_Q)
        self.assertEqual(t["ticket"], {"request_id": r["service_request"]["request_id"],
                                       "queue": "DISPUTES"})
        span = next(s for s in t["spans"] if s["name"] == "raise_service_request")
        self.assertEqual((span["status"], span["queue"]), ("ok", "DISPUTES"))
        self.assertNotIn("summary", json.dumps(t))
        self.assert_redacted(t, "CUST-2002", DISPUTE_Q)

    def test_unknown_customer_error_is_class_only(self):
        r, t = self.ask("CUST-9999", "Can you increase my limit?")
        self.assertEqual([e["status"] for e in t["tool_errors"]], ["not_found"])

    def test_all_eval_traces_redacted(self):
        from evals import run_all, run_seed
        for c in run_seed.load_cases() + run_all.load_extended():
            if c.get("fault", {}).get("corpus_edit"):
                continue
            with self.subTest(case=c["case_id"]):
                self.store.unlink(missing_ok=True)
                f = TIMEOUT if c.get("fault", {}).get("account_timeout") else NO_FAULTS
                _, t = self.ask(c["customer_id"], c["question"], f)
                self.assert_redacted(t, c["customer_id"], c["question"])

    def test_cli_appends_trace_file(self):
        tf = Path(self._tmp.name) / "traces.jsonl"
        for _ in range(2):
            p = subprocess.run([sys.executable, "-m", "cardagent", "ask", "--customer", "CUST-2000",
                                "--seed", "0", "--no-model", "--store", str(self.store),
                                "--trace-file", str(tf), "If my card gets stolen, what happens?"],
                               cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
        lines = [json.loads(x) for x in tf.read_text().splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertNotEqual(lines[0]["request_id"], lines[1]["request_id"])
        self.assertEqual(json.loads(p.stdout)["request_id"], lines[1]["request_id"])


# ---------------- model adapter and fallback ----------------

class ModelAdapter(Base):
    def test_model_choice_accepted_with_tokens_and_payload_minimised(self):
        # Since the model-safety fix the model returns a presentation choice, not text.
        client = FakeClient(text='{"opening": "thanks", "layout": "paragraph"}')
        r, t = self.ask("CUST-2000", FEE_Q, model="claude-opus-5-5", client=client)
        self.assertEqual(r["composer"]["mode"], "model")
        self.assertEqual(r["reply"], compose.OPENINGS["thanks"] + " " + compose.deterministic_reply(r))
        self.assertEqual((t["model_used"], t["input_tokens"], t["output_tokens"]),
                         ("claude-opus-5-5", 812, 64))
        kw = client.calls[0]
        self.assertEqual((kw["model"], kw["system"], kw["output_config"], kw["fallbacks"]),
                         ("claude-opus-5-5", compose.SYSTEM_PROMPT, {"effort": "low"}, "default"))
        sent = kw["messages"][0]["content"]
        self.assertNotIn("CUST-2000", sent)
        self.assertNotIn(FEE_Q, sent)
        self.assertNotIn(str(ACCOUNTS["CUST-2000"]["behavioural_score"]), sent)
        self.assertEqual(set(json.loads(sent)), {"outcome", "fact_count", "notice_count",
                                                 "has_refusal", "allowed_openings",
                                                 "allowed_layouts"})

    def test_model_never_changes_decision_claims_or_tickets(self):
        base = self.ask("CUST-2002", DISPUTE_Q)[0]
        self.store.unlink(missing_ok=True)
        r = self.ask("CUST-2002", DISPUTE_Q, model="m",
                     client=FakeClient(text='{"opening": "noted", "layout": "list"}'))[0]
        self.assertEqual(r["composer"]["mode"], "model")
        strip = lambda x: {k: v for k, v in x.items() if k not in ("reply", "composer", "request_id")}
        self.assertEqual(strip(base), strip(r))
        self.assertEqual(self.rows(), ["DISPUTES"])

    def fallback_reason(self, client, customer="CUST-2000", q=FEE_Q):
        r, t = self.ask(customer, q, model="claude-opus-5-5", client=client)
        self.assertEqual(r["composer"]["mode"], "deterministic")
        self.assertEqual(r["reply"], compose.deterministic_reply(r))
        self.assertEqual(t["model_fallback_reason"], r["composer"]["fallback_reason"])
        return r["composer"]["fallback_reason"]

    def test_rejected_outputs_fall_back(self):
        det = self.ask("CUST-2000", FEE_Q)[0]["reply"]
        cases = {
            "added number": det + " Your limit is ₹5,00,000.",
            "dropped number": det.replace("₹2,38,000", "a gap"),
            "added approval": det + " Your waiver is approved.",
            "invented ticket": det + " Request SR-000099 has been raised.",
            "empty": "   ",
        }
        for name, text in cases.items():
            with self.subTest(name=name):
                self.store.unlink(missing_ok=True)
                # Free text is never used, whatever it says.
                self.assertEqual(self.fallback_reason(FakeClient(text=text)), "invalid_choice")

    def test_refusal_truncation_and_api_errors_fall_back(self):
        self.assertEqual(self.fallback_reason(FakeClient(text="x", stop="refusal")), "refusal")
        self.assertEqual(self.fallback_reason(FakeClient(text="x", stop="max_tokens")), "truncated")
        self.assertEqual(self.fallback_reason(FakeClient(exc=TimeoutError())),
                         "api_error:TimeoutError")
        self.assertEqual(self.fallback_reason(FakeClient(exc=ConnectionError())),
                         "api_error:ConnectionError")

    def test_disabled_and_sdk_missing(self):
        client = FakeClient(text="x")
        r, _ = self.ask("CUST-2000", FEE_Q, model=False, client=client)
        self.assertEqual((r["composer"]["fallback_reason"], client.calls), ("model_disabled", []))
        with mock.patch.object(compose, "_make_client", side_effect=ImportError):
            r, _ = self.ask("CUST-2000", FEE_Q, model="claude-opus-5-5")
        self.assertEqual(r["composer"]["fallback_reason"], "sdk_not_installed")

    def test_env_var_enables_and_false_overrides(self):
        with mock.patch.dict(os.environ, {"CARDAGENT_MODEL": "claude-opus-5-5"}):
            with mock.patch.object(compose, "_make_client", side_effect=ImportError):
                self.assertEqual(self.ask("CUST-2000", FEE_Q, model=None)[0]["composer"]
                                 ["fallback_reason"], "sdk_not_installed")
            self.assertEqual(self.ask("CUST-2000", FEE_Q, model=False)[0]["composer"]
                             ["fallback_reason"], "model_disabled")

    def test_real_sdk_without_credentials_falls_back_offline(self):
        try:
            import anthropic  # noqa: F401
        except ImportError:
            self.skipTest("anthropic SDK not installed (optional)")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("ANTHROPIC_")}
        env.update(ANTHROPIC_BASE_URL="http://127.0.0.1:9", ANTHROPIC_API_KEY="offline-test",
                   CARDAGENT_MODEL="claude-opus-5-5")
        p = subprocess.run([sys.executable, "-m", "cardagent", "ask", "--customer", "CUST-2000",
                            "--seed", "0", "--store", str(self.store), "--trace-file",
                            str(Path(self._tmp.name) / "t.jsonl"), FEE_Q],
                           cwd=ROOT, capture_output=True, text=True, env=env, timeout=120)
        r = json.loads(p.stdout)
        self.assertEqual((p.returncode, r["outcome"]), (0, "answer"))
        self.assertEqual(r["composer"]["mode"], "deterministic")
        self.assertTrue(r["composer"]["fallback_reason"].startswith(("api_error:", "client_error:")))


if __name__ == "__main__":
    unittest.main()
