"""Corpus loading, chunking and lexical (BM25) retrieval.

Each policy table row becomes its own chunk with a stable id such as
POL-FEE-007#annual-card-fee-signature, so an answer can cite the exact row.

Hybrid retrieval (HybridRetriever)
----------------------------------
Two channels over *authoritative* chunks only (drafts and "Not policy" notes,
e.g. POL-OPS-012, are never indexed for answer evidence):
  1. keyword: BM25 (below)
  2. semantic: local sentence embeddings, cosine similarity (semantic.py)
Each channel returns its top CHANNEL_DEPTH chunks. The rankings are combined
with Reciprocal Rank Fusion: score(chunk) = sum over channels of 1/(RRF_K + rank).
RRF uses ranks, not raw scores, so BM25 scores and cosine similarities never
have to be put on one scale. If the semantic channel is unavailable, retrieval
runs on BM25 alone and reports that in `semantic_status`.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "policy_corpus"

_HEADER_RE = re.compile(r"Document ID:\s*(\S+)\s*\|\s*Version\s*([^|]+?)\s*\|")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    version: str
    authoritative: bool          # False for drafts / "Not policy" notes
    kind: str                    # "table_row", "list_item" or "paragraph"
    text: str
    cells: List[str] = field(default_factory=list)
    section: str = ""            # nearest "## " heading, e.g. "Classic Card"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def parse_document(text: str) -> List[Chunk]:
    m = _HEADER_RE.search(text)
    if not m:
        return []  # no governed header: not a policy document, not indexed
    doc_id, version = m.group(1), m.group(2)
    authoritative = "DRAFT" not in version.upper() and "not policy" not in text.lower()

    chunks: List[Chunk] = []
    para: List[str] = []
    item: List[str] = []
    header_seen = False
    used_ids = set()
    section = [""]

    def unique(cid: str) -> str:
        base, n = cid, 2
        while cid in used_ids:
            cid, n = f"{base}-{n}", n + 1
        used_ids.add(cid)
        return cid

    def flush_item() -> None:
        if item:
            body = " ".join(item).strip()
            label = body.split("->")[0] if "->" in body else " ".join(body.split()[:8])
            chunks.append(Chunk(unique(f"{doc_id}#{_slug(label)}"), doc_id, version,
                                authoritative, "list_item", body, section=section[0]))
            item.clear()

    def flush() -> None:
        flush_item()
        if para:
            body = " ".join(para).strip()
            chunks.append(Chunk(unique(f"{doc_id}#p{len(chunks) + 1}"), doc_id, version,
                                authoritative, "paragraph", body, section=section[0]))
            para.clear()

    for line in text.splitlines():
        s = line.strip()
        if s.startswith("- "):          # each bullet is its own citable chunk
            flush()
            item.append(s[2:])
        elif item and s and line[:1].isspace():
            item.append(s)              # wrapped continuation of a bullet
        elif s.startswith("|"):
            flush()
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells):
                continue  # separator row
            if not header_seen:
                header_seen = True  # column header row
                continue
            chunks.append(Chunk(unique(f"{doc_id}#{_slug(cells[0])}"), doc_id, version,
                                authoritative, "table_row", " | ".join(cells), cells,
                                section=section[0]))
        elif not s or s.startswith("#") or s.startswith("Document ID:"):
            flush()
            if s.startswith("## "):
                section[0] = s[3:].strip()
        else:
            flush_item()
            para.append(s)
    flush()
    return chunks


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> List[Chunk]:
    chunks: List[Chunk] = []
    for path in sorted(Path(corpus_dir).glob("*.md")):
        chunks.extend(parse_document(path.read_text(encoding="utf-8")))
    return chunks


class BM25Index:
    def __init__(self, chunks: List[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if chunks else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 5) -> List[Tuple[Chunk, float]]:
        terms = tokenize(query)
        scored = []
        for chunk, tf, length in zip(self.chunks, self.docs, self.lengths):
            score = 0.0
            for t in terms:
                if t in tf:
                    norm = tf[t] + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    score += self.idf[t] * tf[t] * (self.k1 + 1) / norm
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda x: (-x[1], x[0].chunk_id))  # stable, deterministic order
        return scored[:k]


# ---------- hybrid ----------

RRF_K = 60            # standard RRF constant; damps the weight of top ranks
CHANNEL_DEPTH = 10    # candidates taken from each channel before fusion


@dataclass
class Hit:
    chunk: Chunk
    score: float = 0.0                      # fused RRF score
    bm25_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    semantic_rank: Optional[int] = None
    semantic_score: Optional[float] = None

    def as_dict(self) -> dict:
        r = lambda x: None if x is None else round(x, 4)
        return {"chunk_id": self.chunk.chunk_id, "score": r(self.score),
                "bm25_rank": self.bm25_rank, "bm25_score": r(self.bm25_score),
                "semantic_rank": self.semantic_rank, "semantic_score": r(self.semantic_score)}


class HybridRetriever:
    def __init__(self, chunks: List[Chunk], embedder=None, semantic_error: Optional[str] = None,
                 depth: int = CHANNEL_DEPTH, rrf_k: int = RRF_K):
        self.excluded_docs = sorted({c.doc_id for c in chunks if not c.authoritative})
        self.chunks = [c for c in chunks if c.authoritative]
        self.depth, self.rrf_k = depth, rrf_k
        self.bm25 = BM25Index(self.chunks)
        self.embedder, self._vecs = None, []
        self.semantic_status = f"unavailable: {semantic_error or 'no embedder'}"
        if embedder is not None and self.chunks:
            try:
                self._vecs = embedder.embed_passages([c.text for c in self.chunks])
                self.embedder, self.semantic_status = embedder, "ok"
            except Exception as e:
                self.semantic_status = f"unavailable: passage embedding failed ({e.__class__.__name__})"

    def keyword(self, query: str) -> List[Tuple[Chunk, float]]:
        return self.bm25.search(query, k=self.depth)

    def semantic(self, query: str) -> List[Tuple[Chunk, float]]:
        if self.embedder is None:
            return []
        from .semantic import cosine_rank
        try:
            qv = self.embedder.embed_query(query)
        except Exception as e:
            self.semantic_status = f"unavailable: query embedding failed ({e.__class__.__name__})"
            return []
        return [(self.chunks[i], s) for i, s in cosine_rank(qv, self._vecs)[:self.depth]]

    def search_detailed(self, query: str, k: int = 5) -> List[Hit]:
        from . import trace
        with trace.span("retrieval_search", k=k, semantic=self.embedder is not None) as rec:
            hits = self._search_detailed(query, k)
            rec["hits"] = len(hits)
            return hits

    def _search_detailed(self, query: str, k: int = 5) -> List[Hit]:
        hits = {}
        for rank, (c, s) in enumerate(self.keyword(query), 1):
            h = hits.setdefault(c.chunk_id, Hit(c))
            h.bm25_rank, h.bm25_score = rank, s
            h.score += 1 / (self.rrf_k + rank)
        for rank, (c, s) in enumerate(self.semantic(query), 1):
            h = hits.setdefault(c.chunk_id, Hit(c))
            h.semantic_rank, h.semantic_score = rank, s
            h.score += 1 / (self.rrf_k + rank)
        return sorted(hits.values(), key=lambda h: (-h.score, h.chunk.chunk_id))[:k]

    def search(self, query: str, k: int = 5) -> List[Tuple[Chunk, float]]:
        return [(h.chunk, h.score) for h in self.search_detailed(query, k)]

    def channels_info(self) -> dict:
        return {"keyword": "bm25", "semantic": self.semantic_status,
                "fusion": f"rrf(k={self.rrf_k}, depth={self.depth})",
                "excluded_non_policy_docs": self.excluded_docs}


def build_retriever(corpus_dir: Path = CORPUS_DIR) -> HybridRetriever:
    from . import trace
    from .semantic import get_default_embedder
    with trace.span("retrieval_index") as rec:
        embedder, err = get_default_embedder()
        rec["semantic"] = embedder is not None
        return HybridRetriever(load_corpus(corpus_dir), embedder, err)
