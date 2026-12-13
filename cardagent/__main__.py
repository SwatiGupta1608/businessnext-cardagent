"""CLI: python3 -m cardagent ask --customer CUST-2000 "question" """
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date
from pathlib import Path

from .retrieval import CORPUS_DIR, build_retriever
from .service import answer_with_trace
from .trace import append_jsonl
from .tools import DEFAULT_STORE

EXIT_CODES = {"answer": 0, "raise_request": 0, "no_action": 0,
              "decline_with_reason": 0, "refuse": 3, "unavailable": 4}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="cardagent")
    sub = p.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="answer a card-service question")
    ask.add_argument("question")
    ask.add_argument("--customer", required=True)
    ask.add_argument("--corpus-dir", type=Path, default=CORPUS_DIR)
    ask.add_argument("--seed", type=int, default=None,
                     help="seed the tool's simulated timeout for reproducible runs")
    ask.add_argument("--store", type=Path, default=DEFAULT_STORE,
                     help="SQLite file for service requests (default: var/service_requests.db)")
    ask.add_argument("--as-of", type=date.fromisoformat, default=None,
                     help="date for date-sensitive policy checks (YYYY-MM-DD; default today)")
    ask.add_argument("--model", default=None,
                     help="model id for wording the reply (optional; default: CARDAGENT_MODEL, "
                          "else none). Decisions, claims and tickets never depend on it.")
    ask.add_argument("--no-model", action="store_true", help="force the deterministic reply")
    ask.add_argument("--trace-file", type=Path,
                     default=DEFAULT_STORE.parent / "traces" / "traces.jsonl",
                     help="append the redacted trace here (default: var/traces/traces.jsonl)")
    ask.add_argument("--brief", action="store_true",
                     help="print a compact view (outcome, reply, citations, ticket, composer) "
                          "of the same response; the full response is still validated")
    ask.add_argument("--simulate-timeout", action="store_true",
                     help="fault injection for testing and demos: the account tool times out "
                          "on every attempt (no latency)")
    ret = sub.add_parser("retrieve", help="show keyword, semantic and fused retrieval "
                                          "for a query (diagnostic; no tools, no tickets)")
    ret.add_argument("query")
    ret.add_argument("--corpus-dir", type=Path, default=CORPUS_DIR)
    ret.add_argument("--k", type=int, default=5)
    args = p.parse_args(argv)

    if args.cmd == "retrieve":
        r = build_retriever(args.corpus_dir)
        out = {"query": args.query, "channels": r.channels_info(),
               "keyword": [{"chunk_id": c.chunk_id, "bm25_score": round(s, 4)}
                           for c, s in r.keyword(args.query)[:args.k]],
               "semantic": [{"chunk_id": c.chunk_id, "cosine": round(s, 4)}
                            for c, s in r.semantic(args.query)[:args.k]],
               "fused": [h.as_dict() for h in r.search_detailed(args.query, k=args.k)]}
        json.dump(out, sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")
        return 0

    rng = random.Random(args.seed) if args.seed is not None else random.Random()
    tool_kwargs = {"rng": rng}
    if args.simulate_timeout:
        tool_kwargs.update(timeout_rate=1.0, latency_s=0.0)
    model = False if args.no_model else args.model
    result, record = answer_with_trace(args.customer, args.question, corpus_dir=args.corpus_dir,
                                       tool_kwargs=tool_kwargs, store_path=args.store,
                                       as_of=args.as_of, model=model)
    append_jsonl(args.trace_file, record)
    shown = result if not args.brief else {
        "request_id": result["request_id"], "outcome": result["outcome"],
        "intent": result["intent"], "reply": result["reply"],
        "citations": sorted({c for cl in result["claims"] for c in cl["citations"]}),
        "reason_codes": result["reason_codes"], "service_request": result["service_request"],
        "composer": result["composer"]}
    json.dump(shown, sys.stdout, indent=2, ensure_ascii=False)
    sys.stdout.write("\n")
    return EXIT_CODES[result["outcome"]]


if __name__ == "__main__":
    sys.exit(main())
