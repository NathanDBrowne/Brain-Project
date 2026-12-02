"""The shared representation: every service reads the same sentence vectors.

The default is a small sentence-embedding model (bge-small, 384 dimensions)
run locally with ONNX through fastembed. If it can't load (for example on a
first run with no network), the brain falls back to trigram hashing.

Each embedder also carries the similarity levels that mean something for it.
Real embeddings put unrelated sentences around 0.4, not 0.
"""

from __future__ import annotations

import hashlib
import math
import os
import warnings
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    tag: str  # short id, used in storage names so vectors of different sizes never mix
    dim: int
    recall_min: float  # similarity a memory needs before it counts as a match
    familiar: tuple[
        float, float
    ]  # (unfamiliar below, fully familiar above), for perception
    relevant: tuple[
        float, float
    ]  # (irrelevant below, fully relevant above), for goals and self

    def embed(self, text: str) -> np.ndarray: ...
    def embed_many(self, texts: Iterable[str]) -> np.ndarray: ...


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b)  # vectors are unit length


def ramp(x: float, lo: float, hi: float) -> float:
    """0 at or below lo, 1 at or above hi, linear in between."""
    return max(0.0, min(1.0, (x - lo) / (hi - lo)))


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    out = v / n if n > 0 else v
    out.setflags(write=False)
    return out


class FastEmbedder:
    tag = "bge384"
    dim = 384
    recall_min = 0.62
    familiar = (0.5, 0.95)
    relevant = (0.6, 0.8)

    def __init__(
        self, model: str = "BAAI/bge-small-en-v1.5", cache_dir: str | None = None
    ) -> None:
        from fastembed import TextEmbedding

        self.name = f"{model.split('/')[-1]} via fastembed"
        cache_dir = cache_dir or os.environ.get(
            "BRAIN_MODEL_CACHE", str(Path.home() / ".cache" / "fastembed")
        )
        self._model = TextEmbedding(model, cache_dir=cache_dir)
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        return self.embed_many([text])[0]

    def embed_many(self, texts: Iterable[str]) -> np.ndarray:
        texts = list(texts)
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            if len(self._cache) > 8192:
                self._cache.clear()
            for text, vec in zip(missing, self._model.embed(missing)):
                self._cache[text] = _unit(vec)
        return np.stack([self._cache[t] for t in texts])


class HashingEmbedder:
    """Character-trigram hashing. No model, catches shared spelling, knows nothing about meaning."""

    name = "trigram hashing (fallback)"
    tag = "hash256"
    recall_min = 0.2
    familiar = (0.1, 0.9)
    relevant = (0.1, 0.5)

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _word(self, word: str) -> list[float]:
        vec = [0.0] * self.dim
        padded = f"#{word}#"
        for i in range(len(padded) - 2):
            h = int.from_bytes(
                hashlib.blake2b(padded[i : i + 3].encode(), digest_size=8).digest(),
                "little",
            )
            vec[h % self.dim] += -1.0 if h >> 63 else 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed(self, text: str) -> np.ndarray:
        total = np.zeros(self.dim, dtype=np.float32)
        for word in text.lower().split():
            total += np.asarray(self._word(word.strip(".,!?;:'\"")), dtype=np.float32)
        return _unit(total)

    def embed_many(self, texts: Iterable[str]) -> np.ndarray:
        return np.stack([self.embed(t) for t in texts])


@cache
def default_embedder(kind: str | None = None) -> Embedder:
    """The shared embedder. $BRAIN_EMBEDDER picks fastembed (default) or hashing."""
    kind = kind or os.environ.get("BRAIN_EMBEDDER", "fastembed")
    if kind == "hashing":
        return HashingEmbedder()
    try:
        return FastEmbedder()
    except (
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:  # no network on first run, missing runtime
        warnings.warn(
            f"Couldn't load the embedding model ({exc}); using trigram hashing instead."
        )
        return HashingEmbedder()
