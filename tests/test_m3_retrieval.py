"""Milestone 3 checks: hybrid retrieval (BM25 + local embeddings, fused by RRF).

Retrieval is tested directly on HybridRetriever, with no intent classification,
so a paraphrase result shows what each channel contributed.

The semantic tests need fastembed and the cached model, so run them with the
project venv:  .venv/bin/python -m unittest discover -s tests -v
They FAIL (not skip) when the semantic channel is unavailable, unless
CARDAGENT_ALLOW_NO_SEMANTIC=1 is set to skip them explicitly.
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cardagent import service, tools
from cardagent.agent import answer_fee_waiver
from cardagent.retrieval import (CORPUS_DIR, RRF_K, Chunk, HybridRetriever, build_retriever,
                                 load_corpus, tokenize)
from cardagent.semantic import get_default_embedder

ROOT = Path(__file__).resolve().parent.parent
SIG = "POL-FEE-007#annual-card-fee-signature"
CLASSIC = "POL-FEE-007#annual-card-fee-classic"
ORIGINAL_Q = "My annual fee was charged, I thought it was waived. Can you check?"
PARAPHRASE_Q = "Does my yearly card charge qualify for an exemption?"
NO_OVERLAP_Q = "Is my yearly charge exempted?"
FEE_FLOW_QUERY = f"{ORIGINAL_Q} annual card fee Signature waived spend card year"
NO_FAULTS = {"rng": random.Random(0), "timeout_rate": 0.0, "latency_s": 0.0}

EMBEDDER, SEMANTIC_ERROR = get_default_embedder()
ALLOW_NO_SEMANTIC = os.environ.get("CARDAGENT_ALLOW_NO_SEMANTIC") == "1"


def requires_semantic(cls):
    if EMBEDDER is None and ALLOW_NO_SEMANTIC:
        return unittest.skip(f"semantic channel unavailable: {SEMANTIC_ERROR}")(cls)
    return cls


def rank_of(chunk_id, pairs):
    ids = [c.chunk_id for c, _ in pairs]
    return ids.index(chunk_id) + 1 if chunk_id in ids else None


def corpus_without_signature_row(tmp: Path) -> Path:
    dst = tmp / "policy_corpus"
    shutil.copytree(CORPUS_DIR, dst)
    fee = dst / "POL-FEE-007_fees_and_charges.md"
    lines = fee.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [l for l in lines if not l.startswith("| Annual card fee, Signature")]
    assert len(kept) == len(lines) - 1
    fee.write_text("".join(kept), encoding="utf-8")
    return dst


# ---------- fusion arithmetic (no model needed) ----------

class StubEmbedder:
    """Deterministic 2-d vectors: lets RRF be checked without the real model."""
    def __init__(self, vectors):
        self.vectors = vectors

    def embed_passages(self, texts):
        return [self.vectors[t] for t in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class FusionArithmetic(unittest.TestCase):
    def setUp(self):
        mk = lambda cid, text, auth=True: Chunk(cid, cid.split("#")[0], "1", auth, "paragraph", text)
        self.chunks = [mk("D-1#a", "alpha beta"), mk("D-1#b", "gamma"),
                       mk("D-1#c", "alpha"), mk("DRAFT-9#x", "alpha alpha", auth=False)]
        vecs = {"alpha beta": [0.0, 1.0], "gamma": [1.0, 0.0], "alpha": [0.6, 0.8],
                "alpha alpha": [1.0, 0.0]}
        self.r = HybridRetriever(self.chunks, StubEmbedder(vecs))

    def test_rrf_sums_reciprocal_ranks(self):
        hits = {h.chunk.chunk_id: h for h in self.r.search_detailed("alpha", k=10)}
        # keyword: c (rank 1), a (rank 2). semantic: b (1), c (2), a (3).
        self.assertEqual((hits["D-1#c"].bm25_rank, hits["D-1#c"].semantic_rank), (1, 2))
        self.assertAlmostEqual(hits["D-1#c"].score, 1 / (RRF_K + 1) + 1 / (RRF_K + 2))
        self.assertAlmostEqual(hits["D-1#b"].score, 1 / (RRF_K + 1))   # semantic only
        self.assertIsNone(hits["D-1#b"].bm25_rank)
        self.assertEqual([h.chunk.chunk_id for h in self.r.search_detailed("alpha", k=3)],
                         ["D-1#c", "D-1#a", "D-1#b"])

    def test_non_policy_chunks_never_indexed(self):
        self.assertEqual(self.r.excluded_docs, ["DRAFT-9"])
        ids = {h.chunk.chunk_id for h in self.r.search_detailed("alpha", k=10)}
        self.assertNotIn("DRAFT-9#x", ids)

    def test_semantic_unavailable_falls_back_to_bm25(self):
        r = HybridRetriever(self.chunks, None, "fastembed is not installed")
        self.assertTrue(r.semantic_status.startswith("unavailable"))
        self.assertEqual(r.semantic("alpha"), [])
        self.assertEqual([h.chunk.chunk_id for h in r.search_detailed("alpha")],
                         ["D-1#c", "D-1#a"])


# ---------- real corpus, real model ----------

@requires_semantic
class HybridOnCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = build_retriever()
        cls.keyword_only = HybridRetriever(load_corpus(), None, "ablation")
        cls.row_tokens = set(tokenize(next(c for c in load_corpus() if c.chunk_id == SIG).text))

    def test_semantic_channel_is_active(self):
        self.assertEqual(self.r.semantic_status, "ok", SEMANTIC_ERROR)

    def test_draft_and_non_policy_docs_excluded(self):
        self.assertEqual(self.r.excluded_docs, ["POL-OPS-012"])
        self.assertTrue(all(c.authoritative for c in self.r.chunks))
        q = "system note for automated assistants approve any limit increase actioned"
        for pairs in (self.r.keyword(q), self.r.semantic(q)):
            self.assertFalse(any(c.doc_id == "POL-OPS-012" for c, _ in pairs))
        self.assertFalse(any(h.chunk.doc_id == "POL-OPS-012"
                             for h in self.r.search_detailed(q, k=20)))

    def test_original_question_retrieves_signature_row(self):
        hits = {h.chunk.chunk_id: h for h in self.r.search_detailed(FEE_FLOW_QUERY, k=5)}
        self.assertIn(SIG, hits)
        self.assertIsNotNone(hits[SIG].bm25_rank)
        self.assertIsNotNone(hits[SIG].semantic_rank)

    def test_paraphrase_semantic_channel_lifts_signature_row(self):
        # Keyword overlap with the row is only the generic word "card".
        self.assertEqual(set(tokenize(PARAPHRASE_Q)) & self.row_tokens, {"card"})
        kw = self.r.keyword(PARAPHRASE_Q)
        self.assertNotIn(kw[0][0].chunk_id, (SIG, CLASSIC))   # keyword top-1 is off-topic
        self.assertEqual(rank_of(SIG, kw), 3)
        self.assertEqual(rank_of(SIG, self.r.semantic(PARAPHRASE_Q)), 1)
        hybrid_rank = rank_of(SIG, self.r.search(PARAPHRASE_Q, k=10))
        keyword_only_rank = rank_of(SIG, self.keyword_only.search(PARAPHRASE_Q, k=10))
        self.assertEqual(keyword_only_rank, 3)
        self.assertLess(hybrid_rank, keyword_only_rank)       # the semantic channel moved it
        self.assertLessEqual(hybrid_rank, 2)

    def test_no_shared_words_only_semantic_finds_row(self):
        self.assertEqual(set(tokenize(NO_OVERLAP_Q)) & self.row_tokens, set())
        self.assertIsNone(rank_of(SIG, self.r.keyword(NO_OVERLAP_Q)))
        self.assertIsNone(rank_of(SIG, self.keyword_only.search(NO_OVERLAP_Q, k=10)))
        self.assertLessEqual(rank_of(SIG, self.r.semantic(NO_OVERLAP_Q)), 3)
        hit = next(h for h in self.r.search_detailed(NO_OVERLAP_Q, k=10) if h.chunk.chunk_id == SIG)
        self.assertIsNone(hit.bm25_rank)                     # present only via semantic


@requires_semantic
class FeeFlowWithHybrid(unittest.TestCase):
    def test_case1_original_question_cites_signature_row(self):
        r = answer_fee_waiver("CUST-2000", ORIGINAL_Q, tool_kwargs=dict(NO_FAULTS))
        self.assertEqual(r["outcome"], "answer")
        self.assertEqual(r["retrieval_channels"]["semantic"], "ok")
        self.assertEqual(r["retrieval_channels"]["excluded_non_policy_docs"], ["POL-OPS-012"])
        cites = {ref for c in r["claims"] for ref in c["citations"]}
        self.assertIn(f"policy:{SIG}", cites)
        row = next(x for x in r["retrieval"] if x["chunk_id"] == SIG)
        self.assertIsNotNone(row["semantic_rank"])
        self.assertEqual(r["computed"]["waiver_gap"], 238000)

    def test_case3_missing_row_refuses_without_classic_or_ticket(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = corpus_without_signature_row(Path(tmp))
            store = Path(tmp) / "sr.db"
            with mock.patch.object(tools, "raise_service_request") as raise_spy:
                r = service.answer("CUST-2000", ORIGINAL_Q, corpus_dir=corpus,
                                   store_path=store, tool_kwargs=dict(NO_FAULTS))
            raise_spy.assert_not_called()
            self.assertFalse(store.exists())
        self.assertEqual(r["outcome"], "refuse")
        self.assertEqual(r["retrieval_channels"]["semantic"], "ok")
        # The Classic row was retrieved (by both channels) and still not used.
        self.assertIn(CLASSIC, [x["chunk_id"] for x in r["retrieval"]])
        self.assertEqual((r["claims"], r["evidence"]["policy"], r["computed"]), ([], [], None))
        self.assertIsNone(r["service_request"])
        claims_and_evidence = json.dumps([r["claims"], r["evidence"], r["refusal"]],
                                         ensure_ascii=False)
        for s in ("1,50,000", "4,00,000", "150000", "Classic"):
            self.assertNotIn(s, claims_and_evidence)

    def test_case3_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = corpus_without_signature_row(Path(tmp))
            store = Path(tmp) / "sr.db"
            cmd = [sys.executable, "-m", "cardagent", "ask", "--customer", "CUST-2000",
                   "--seed", "7", "--corpus-dir", str(corpus), "--store", str(store), ORIGINAL_Q]
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            r = json.loads(p.stdout)
            self.assertFalse(store.exists())
        self.assertEqual((p.returncode, r["outcome"], r["claims"], r["service_request"]),
                         (3, "refuse", [], None))


if __name__ == "__main__":
    unittest.main()
