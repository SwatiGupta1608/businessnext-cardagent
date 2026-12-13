# Scale and operating notes

## Local measurements

A synthetic 100× corpus of 1,200 documents and 6,000 chunks took 57.5 seconds to index, mostly for embeddings. Query latency was 75 ms at p50 and 96 ms at p95, compared with 4.5 ms at 1×. Peak memory was about 1.1 GB. These are local measurements from the take-home implementation.

A cold CLI call took about 1.4 seconds at 1×. The simulated account lookup used about 0.41 seconds, model and index initialization about 0.95 seconds, and search about 5 ms.

## Caching and retrieval

Build the index once per corpus version and persist document vectors by chunk hash. Share a read-only index across requests within a tenant and invalidate it on policy updates. The prototype only caches passage vectors in memory. At substantially larger chunk counts, benchmark matrix-based scoring or an approximate nearest-neighbor index. The optional model prompt is short, so prompt caching is a lower priority.

## Cost per conversation

The default path makes no provider calls. Its costs are compute, storage, and tool execution. The optional presentation call was estimated at about 200 input and 15–200 output tokens per turn. No live-provider cost was measured. Compute a deployment estimate from the traced token counts and the configured provider's rates per million tokens, then add retrieval and tool costs.

## Streaming and concurrency

The CLI returns a complete response after claim and schema validation. A service could stream progress and emit each factual claim after it passes verification. Ticket confirmations must wait for the write to commit.

SQLite uses `BEGIN IMMEDIATE` to serialize ticket writes on one host. At higher traffic, use a shared read-only retriever per worker, bounded concurrency, and a request store that supports idempotency keys. Measure per-stage tail latency and failure rates under load.

## Tenant isolation

Bind account and ticket operations to the authenticated tenant and customer. Scope retrieval indexes and caches to the tenant and policy version, and enforce tenant filters before ranking. Keep a registry of approved policy versions and effective dates. The prototype has no production authentication or tenant isolation. Its trace customer reference is an unsalted pseudonym. Use a tenant-scoped keyed hash for deployed telemetry.
