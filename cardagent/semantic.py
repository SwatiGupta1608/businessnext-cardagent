"""Semantic (dense) retrieval channel: local sentence embeddings.

Method
------
Each policy chunk and each query is embedded with BAAI/bge-small-en-v1.5
(384-dim, quantised ONNX, CPU) through the `fastembed` package. Vectors are
L2-normalised, so cosine similarity is a dot product. Queries use the model's
query instruction (fastembed's query_embed); chunks use passage_embed.

Dependency and download
-----------------------
- pip: fastembed (pinned in requirements.txt), which brings onnxruntime,
  tokenizers and numpy. Installed in the project .venv, not system Python.
- model: ~64 MB, downloaded once from Hugging Face into var/models/
  (gitignored). After that, embedding is fully local: no query or policy
  text leaves the machine.

If fastembed or the model is unavailable, get_default_embedder() returns None
with a reason, and retrieval runs on BM25 alone and says so in its output.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_CACHE = ROOT / "var" / "models"

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


class SemanticUnavailable(Exception):
    pass


class FastEmbedEmbedder:
    name = MODEL_NAME

    def __init__(self, model_name: str = MODEL_NAME, cache_dir: Path = MODEL_CACHE):
        try:
            from fastembed import TextEmbedding
        except ImportError as e:
            raise SemanticUnavailable("fastembed is not installed") from e
        try:
            self._model = TextEmbedding(model_name, cache_dir=str(cache_dir))
        except Exception as e:  # download or load failure
            raise SemanticUnavailable(f"model {model_name} could not be loaded: "
                                      f"{e.__class__.__name__}") from e
        self.name = model_name
        self._passage_cache: Dict[str, List[float]] = {}

    @staticmethod
    def _unit(v) -> List[float]:
        vals = [float(x) for x in v]          # numpy float32 -> plain float (JSON-safe)
        norm = sum(x * x for x in vals) ** 0.5 or 1.0
        return [x / norm for x in vals]

    def embed_passages(self, texts: Sequence[str]) -> List[List[float]]:
        keys = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        missing = [(k, t) for k, t in zip(keys, texts) if k not in self._passage_cache]
        if missing:
            vecs = self._model.passage_embed([t for _, t in missing])
            for (k, _), v in zip(missing, vecs):
                self._passage_cache[k] = self._unit(v)
        return [self._passage_cache[k] for k in keys]

    def embed_query(self, text: str) -> List[float]:
        return self._unit(next(iter(self._model.query_embed([text]))))


_DEFAULT: Optional[FastEmbedEmbedder] = None
_DEFAULT_ERROR: Optional[str] = None


def get_default_embedder() -> Tuple[Optional[FastEmbedEmbedder], Optional[str]]:
    """(embedder, None) or (None, reason). Loaded once per process."""
    global _DEFAULT, _DEFAULT_ERROR
    if _DEFAULT is None and _DEFAULT_ERROR is None:
        if os.environ.get("CARDAGENT_DISABLE_SEMANTIC") == "1":
            _DEFAULT_ERROR = "disabled by CARDAGENT_DISABLE_SEMANTIC=1"
        else:
            try:
                _DEFAULT = FastEmbedEmbedder()
            except SemanticUnavailable as e:
                _DEFAULT_ERROR = str(e)
    return _DEFAULT, _DEFAULT_ERROR


def cosine_rank(query_vec: List[float], passage_vecs: List[List[float]]) -> List[Tuple[int, float]]:
    """Indices sorted by cosine similarity (vectors are unit length)."""
    sims = [(i, sum(q * p for q, p in zip(query_vec, v))) for i, v in enumerate(passage_vecs)]
    sims.sort(key=lambda x: (-x[1], x[0]))
    return sims
