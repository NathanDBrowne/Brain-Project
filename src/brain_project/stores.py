"""Storage behind the memory services.

- Episodic memory: a Redis Stream, an append-only log capped in length and
  expired if not touched, so it behaves like a cache in front of the knowledge store.
- Knowledge store: a Qdrant collection with one point per consolidated concept set.

Both fall back to in-process versions when the Docker services aren't running:
a plain dict for the log, and Qdrant's own in-memory mode for the vectors (so
the knowledge store runs the same code either way).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from dataclasses import dataclass
from typing import Iterable, Protocol

import redis
from qdrant_client import QdrantClient, models

EPISODE_CAP = 10_000  # newest entries kept in the log
EPISODE_TTL = 7 * 24 * 3600  # the whole log expires after a week without new episodes


@dataclass
class Episode:
    tick: int
    topic: str
    content: str
    concepts: tuple[str, ...]
    salience: float
    id: str | None = None  # assigned by the log on append


class EpisodicLog(Protocol):
    def append(self, episode: Episode) -> str: ...
    def all(self) -> list[Episode]: ...
    def remove(self, ids: Iterable[str]) -> None: ...
    def clear(self) -> None: ...


class MemoryEpisodicLog:
    def __init__(self, cap: int = EPISODE_CAP) -> None:
        self.cap = cap
        self._episodes: dict[str, Episode] = {}
        self._next = 0

    def append(self, episode: Episode) -> str:
        self._next += 1
        episode.id = str(self._next)
        self._episodes[episode.id] = episode
        while len(self._episodes) > self.cap:
            del self._episodes[next(iter(self._episodes))]
        return episode.id

    def all(self) -> list[Episode]:
        return list(self._episodes.values())

    def remove(self, ids: Iterable[str]) -> None:
        for i in ids:
            self._episodes.pop(i, None)

    def clear(self) -> None:
        self._episodes.clear()


class RedisEpisodicLog:
    def __init__(self, client: redis.Redis, key: str, cap: int = EPISODE_CAP, ttl: int = EPISODE_TTL) -> None:
        self.client = client  # created with decode_responses=True
        self.key = key
        self.cap = cap
        self.ttl = ttl

    def append(self, episode: Episode) -> str:
        fields = {
            "tick": episode.tick,
            "topic": episode.topic,
            "content": episode.content,
            "concepts": json.dumps(list(episode.concepts)),
            "salience": episode.salience,
        }
        with self.client.pipeline() as pipe:
            pipe.xadd(self.key, fields, maxlen=self.cap, approximate=True)
            pipe.expire(self.key, self.ttl)
            episode.id = pipe.execute()[0]
        return episode.id

    def all(self) -> list[Episode]:
        return [
            Episode(int(f["tick"]), f["topic"], f["content"], tuple(json.loads(f["concepts"])),
                    float(f["salience"]), id=entry_id)
            for entry_id, f in self.client.xrange(self.key)
        ]

    def remove(self, ids: Iterable[str]) -> None:
        if ids := list(ids):
            self.client.xdel(self.key, *ids)

    def clear(self) -> None:
        self.client.delete(self.key)


class HashingEmbedder:
    """Character-trigram hashing into a fixed-size vector.

    It needs no model download, and words that share spelling land close
    together ("annoyed", "annoying"). It knows nothing about meaning, so swap
    in a real embedding model when synonyms matter.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _word(self, word: str) -> list[float]:
        vec = [0.0] * self.dim
        padded = f"#{word}#"
        for i in range(len(padded) - 2):
            h = int.from_bytes(hashlib.blake2b(padded[i:i + 3].encode(), digest_size=8).digest(), "little")
            vec[h % self.dim] += -1.0 if h >> 63 else 1.0
        return _normalize(vec)

    def embed(self, concepts: Iterable[str]) -> list[float]:
        total = [0.0] * self.dim
        for word in concepts:
            for i, x in enumerate(self._word(word)):
                total[i] += x
        return _normalize(total)


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


_ID_NAMESPACE = uuid.UUID("6f1c2a52-9a0e-4d8e-9a54-1b0a7c3e2f10")


class ConceptIndex:
    """One Qdrant point per concept set. Learning the same set again adds to its weight."""

    def __init__(self, client: QdrantClient, collection: str, embedder: HashingEmbedder | None = None) -> None:
        self.client = client
        self.collection = collection
        self.embedder = embedder or HashingEmbedder()
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE),
            )

    def add(self, concepts: Iterable[str], weight: float) -> None:
        concepts = sorted(set(concepts))
        if not concepts:
            return
        point_id = str(uuid.uuid5(_ID_NAMESPACE, " ".join(concepts)))
        existing = self.client.retrieve(self.collection, [point_id], with_payload=True)
        total = weight + (existing[0].payload["weight"] if existing else 0.0)
        self.client.upsert(self.collection, [models.PointStruct(
            id=point_id, vector=self.embedder.embed(concepts),
            payload={"concepts": concepts, "weight": total},
        )])

    def search(self, concepts: Iterable[str], limit: int = 5,
               min_score: float = 0.35) -> list[tuple[list[str], float, float]]:
        """Concept sets similar to these, as (concepts, weight, similarity)."""
        concepts = list(concepts)
        if not concepts:
            return []
        points = self.client.query_points(
            self.collection, query=self.embedder.embed(concepts),
            limit=limit, score_threshold=min_score, with_payload=True,
        ).points
        return [(p.payload["concepts"], p.payload["weight"], p.score) for p in points]

    def prune(self, min_weight: float) -> int:
        weak = models.Filter(must=[models.FieldCondition(key="weight", range=models.Range(lt=min_weight))])
        count = self.client.count(self.collection, count_filter=weak, exact=True).count
        if count:
            self.client.delete(self.collection, points_selector=models.FilterSelector(filter=weak))
        return count

    def __len__(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def clear(self) -> None:
        self.client.delete_collection(self.collection)
        self._ensure_collection()


@dataclass
class Stores:
    episodic: EpisodicLog
    knowledge: ConceptIndex
    where: str  # human-readable description of the backends in use

    def clear(self) -> None:
        self.episodic.clear()
        self.knowledge.clear()


def open_stores(name: str = "default", mode: str | None = None) -> Stores:
    """Connect to Redis and Qdrant, or fall back to in-process stores.

    mode: "docker" (require the containers), "memory" (never use them) or
    "auto" (use them if reachable). Defaults to $BRAIN_STORES, then "auto".
    `name` namespaces the data so several brains can share the containers.
    """
    mode = mode or os.environ.get("BRAIN_STORES", "auto")
    if mode not in ("auto", "docker", "memory"):
        raise ValueError(f"BRAIN_STORES must be auto, docker or memory, not {mode!r}")
    redis_url = os.environ.get("BRAIN_REDIS_URL", "redis://localhost:6379/0")
    qdrant_url = os.environ.get("BRAIN_QDRANT_URL", "http://localhost:6333")

    if mode != "memory":
        try:
            r = redis.Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=1)
            r.ping()
            q = QdrantClient(url=qdrant_url, timeout=2)
            q.get_collections()
            return Stores(RedisEpisodicLog(r, f"brain:{name}:episodic"),
                          ConceptIndex(q, f"brain_{name}_knowledge"),
                          f"Redis at {redis_url}, Qdrant at {qdrant_url}")
        except Exception as exc:
            if mode == "docker":
                raise RuntimeError(
                    f"Can't reach Redis ({redis_url}) and Qdrant ({qdrant_url}). "
                    "Start them with `docker compose up -d`."
                ) from exc

    return Stores(MemoryEpisodicLog(), ConceptIndex(QdrantClient(":memory:"), f"brain_{name}_knowledge"),
                  "in-process memory (run `docker compose up -d` to use Redis and Qdrant)")
