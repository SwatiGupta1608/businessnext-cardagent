# cardagent: a grounded card-service agent (CLI)

Answers credit-card questions from an approved policy corpus and an account tool, raises service requests only when explicitly asked, and refuses when evidence is missing. **Code decides and verifies; a model is optional and only picks presentation.** All data is synthetic.

**Measured (eval date 2026-12-13):** 35/37 cases pass (95%): 12/12 seed, 23/25 extended. The two known failures (EX-002 "bump up my limit", EX-010 "can my limit be doubled") are wording gaps that refuse safely, and they stay in the denominator. Zero unintended tickets. 152 unit tests. **Model checks are mocked.** A fake client covers accepted choices, rejected free text (including a "below"→"above" flip), refusal, truncation and API errors, and the real SDK falls back offline against a closed local port. **No live-provider call has been made.**

## Architecture
```mermaid
flowchart LR
  Q[Question + customer id] --> I{Intent rules<br/>intents.py}
  I -->|injection / notes| R[Refuse: no tools]
  I -->|fee, limit, rate, markup,<br/>score, dispute, card block| F[Flow]
  F --> A[get_account_state<br/>1 retry]
  F --> H[Hybrid retrieval<br/>BM25 + bge-small, RRF]
  F --> P[Approved-policy clauses<br/>drafts excluded]
  A & H & P --> V[Typed claims + verifier<br/>re-derives every fact]
  V -->|explicit request only| T[raise_service_request<br/>SQLite, receipt after commit]
  V --> C[Renderer: deterministic text<br/>optional model picks opening/layout]
  C --> S[Schema check: fail closed] --> O[JSON response + redacted trace]
```
**Execution flow:**
1. Intent rules pick a flow, never an answer. A similarity score alone never authorises anything.
2. The flow fetches only the evidence it needs: account fields, the authoritative policy row or clause, and the routing rule.
3. Code computes the result (comparisons, dates, precedence, caps) into typed claims, each with citations of the form `policy:<chunk>`, `account:<field>`, `computed:…` or `tool:…#SR-…`.
4. The verifier re-runs the rules on the cited evidence and rejects any mismatch, missing citation, approval wording or unapproved reason code.
5. A ticket is created only for an explicit request ("block it", a dispute report), never for "how do I…" or "don't…".
6. The reply is rendered, validated against `cardagent/response.schema.json`, and traced.

**Tool design:**
- **`get_account_state`** returns typed errors (timeout, not found) and is retried once. Only the fields a flow cites are returned; the score is never returned.
- **`raise_service_request`** validates the queue against POL-SVC-006 before writing. The insert, read-back and check all happen in one transaction, and the receipt is returned only after commit.

## Key decisions and trade-offs
- **Deterministic rules over a model for decisions.** This makes answers auditable and stops a phrasing change from changing a fact. The cost is that intent and coverage use word lists, so paraphrases can miss, as the 2 known failures show.
- **Model limited to presentation.** It returns `{"opening": <fixed list>, "layout": paragraph|list}` and sees only counts and the outcome, with no customer data. This is safe but adds little value. Free-text rewording was removed after the below/above regression showed that number checks can't catch a flipped relation.
- **Hybrid retrieval with structural checks.** Fusion can't tell the Signature and Classic rows apart (their scores differ by about 1e-5), so flows also match the product label or section. Retrieval finds candidates; code checks them.
- **Policy conflicts follow the stated precedence.** CRD-011 says 3 months, CRD-001 says 6, and CRD-011 itself says CRD-001 prevails. Without a precedence sentence the agent refuses to state a waiting period. The boundary is tested at 12-18, 12-19 and 09-19.

## Limitations
- **Word-list intents:** EX-002 and EX-010 fail (safe, but no answer).
- **Dispute and limit clauses are located by pattern** in approved documents, so a reworded policy leads to a refusal rather than an answer.
- **The retriever is rebuilt on every request.** That's fine at 1×; see the next section for 100×.
- **`customer_ref` in traces is an unsalted hash** of a short id. It's a pseudonym, not anonymisation, so salt it per deployment.
- **Not yet run anywhere real:** no live model run, and CI has only been reproduced locally from a clean checkout, never on GitHub.

## At 100× corpus size (measured on a synthetic 1,200-document / 6,000-chunk copy)
- **Caching:**
  - Building the index takes 57.5 s, almost all embedding. Query latency is p50 75 ms / p95 96 ms (4.5 ms at 1×), and peak memory is about 1.1 GB.
  - The fix: build the index once per corpus version, persist vectors keyed by chunk hash (in-memory today), and share it read-only across requests. Beyond about 100k chunks, move to numpy matrices or an ANN index.
  - Prompt caching doesn't help, because the model prompt is about 200 tokens.
- **Cost per conversation:**
  - The default path makes no model calls, so it costs nothing beyond compute. A cold CLI call takes about 1.4 s: 0.41 s simulated tool latency, 0.95 s model load and index build, 5 ms search.
  - With `claude-opus-5-5` enabled, I *estimate* (not measured) about 200 input and 15–200 output tokens per turn, about $0.001–$0.005, so under $0.02 for a 3-turn conversation. A cheaper model is a `--model` setting.
- **Streaming:** not needed. Replies are short and rendered by code, and the model returns about 15 tokens. A UI could stream the deterministic text immediately.
- **Concurrency:**
  - Today, SQLite `BEGIN IMMEDIATE` serialises ticket writes on one host, and traces are per request (contextvars).
  - At scale, use Postgres with an idempotency key per `request_id` and a shared read-only retriever per worker.
- **Tenant isolation:**
  - Each tenant gets its own corpus, index and ticket store, or a `tenant_id` column enforced by row-level security.
  - Never share a vector index across tenants, use per-tenant trace salts and credentials, and keep a document registry with effective dates, so that pattern lookups can't pick another tenant's or a superseded version.

## Setup and run
```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # fastembed; first run downloads ~64 MB into var/models
.venv/bin/python -m unittest discover -s tests                          # 152 tests
.venv/bin/python -m evals.run_all --gate evals/known_failures.json      # 37 cases + CI gate
.venv/bin/python -m cardagent ask --brief --customer CUST-2000 "My annual fee was charged, I thought it was waived. Can you check?"
.venv/bin/python -m evals.capture_demo                                  # failure-case outputs + example traces in demo/
```
- **Without fastembed:** `CARDAGENT_ALLOW_NO_SEMANTIC=1 python3 -m unittest discover -s tests` runs on Python 3.9+ with the standard library only, and semantic tests skip.
- **Optional model:**
  1. Install it: `.venv/bin/pip install -r requirements-model.txt`.
  2. Sign in: `ant auth login` (or set `ANTHROPIC_API_KEY`).
  3. Run with `--model claude-opus-5-5`.
  
  To see the fallback without credentials, add `ANTHROPIC_BASE_URL=http://127.0.0.1:9 ANTHROPIC_API_KEY=offline` to the same command. The reply is unchanged, with `"fallback_reason": "api_error:APIConnectionError"`.

**Layout:**
- `cardagent/`: agent, flows, tools, schema, tracing.
- `evals/`: runners, 25 extended cases (hashed before their first run), results.
- `demo/`: CLI outputs and traces.
- `docs/DEMO_SCRIPT.md`: recording outline.
- `data/`: the supplied inputs, unchanged and checked against `evals/inputs.sha256`.
