# Cardagent

A Python CLI that answers credit-card questions using approved policies and synthetic account records. It returns cited JSON, refuses unsupported claims, and routes requests for review where policy calls for it.

## Architecture and execution

```mermaid
flowchart LR
  Q["Question + customer ID"] --> I{"Intent rules"}
  I -->|"Injection or draft instructions"| R["Refuse without tool calls"]
  I -->|"Supported intent"| F["Policy and tool orchestration"]
  F --> A["get_account_state<br/>Retry once on timeout"]
  F --> H["Hybrid retrieval<br/>BM25 + BGE, fused with RRF"]
  F --> P["Approved policy clauses<br/>Resolve explicit precedence"]
  F -->|"When routing is warranted"| T["raise_service_request<br/>Validate queue, commit, return receipt"]
  A & H & P & T --> V["Build and verify cited claims"]
  V & R --> C["Deterministic renderer<br/>Optional model chooses presentation"]
  C --> S["Response schema validation"] --> O["Cited JSON + redacted trace"]
```

Intent selects a flow. Code matches policy to the account, checks the cited facts, and refuses if support is missing. Draft notes are excluded. Explicit policy precedence resolves conflicts. An optional model chooses the opening and layout. Code renders the verified content.

- `get_account_state` loads the selected fixture and retries a simulated timeout once.
- `raise_service_request` checks the policy queue and returns a receipt after SQLite commits the write.

## Setup and verification

Run from the repository root with Python 3.12. The first semantic run downloads about 64 MB of model files into `var/models/`.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt -r requirements-model.txt
.venv/bin/python -m cardagent ask --no-model --brief --customer CUST-2000 --seed 0 'Is my annual fee waived?'
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m evals.run_all --gate evals/known_failures.json --no-write
```

**Results:** 152 tests passed. The evaluation passed **35/37**, including all 12 seeds, with zero unintended tickets. Both hosted CI jobs passed. [Evaluation results](evals/results/submission.md) · [GitHub Actions run](https://github.com/SwatiGupta1608/businessnext-cardagent/actions/runs/49100136633)

## Trade-offs and next steps

The build prioritizes auditable answers and safe routing. I left production ticketing, authentication, and live model verification out to focus the time box on verifiable answers and safe routing with the supplied fixtures. The two known paraphrase misses count in the score. Ask “Could you bump up my credit limit?” for `CUST-2001` with `--as-of 2026-12-13` to reproduce an `out_of_scope` refusal on a request that should receive reason code `AA05`. With another day, test intent classification on unseen paraphrases and persist the retrieval index.

[Scale measurements and design notes](docs/SCALE.md) · [Failure demos and traces](demo/)
