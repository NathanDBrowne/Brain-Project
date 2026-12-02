"""Storage behind the memory services.

- Episodic memory: a Redis Stream, an append-only log capped in length and
  expired if not touched, so it behaves like a cache in front of the knowledge store.
- Knowledge store: a Qdrant collection with one point per consolidated concept set,
  embedded with the brain's shared embedder.

Both fall back to in-process versions when the Docker services aren't running:
a plain dict for the log, and Qdrant's own in-memory mode for the vectors (so
the knowledge store runs the same code either way).
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import redis
from qdrant_client import QdrantClient, models

from .models.embedding import Embedder, default_embedder

EPISODE_CAP = 10_000  # newest entries kept in the log
EPISODE_TTL = 7 * 24 * 3600  # the whole log expires after a week without new episodes


@dataclass
class Episode:
    tick: int
    topic: str
    content: str
    concepts: tuple[str, ...]
    salience: float
    source: str = ""  # heard, seen, said, imagined, felt, thought ("" for entries from before sources)
    at: float = 0.0  # wall-clock time it happened (ticks restart with each brain)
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
    def __init__(
        self,
        client: redis.Redis,
        key: str,
        cap: int = EPISODE_CAP,
        ttl: int = EPISODE_TTL,
    ) -> None:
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
            "source": episode.source,
            "at": episode.at,
        }
        with self.client.pipeline() as pipe:
            pipe.xadd(self.key, fields, maxlen=self.cap, approximate=True)
            pipe.expire(self.key, self.ttl)
            episode.id = pipe.execute()[0]
        return episode.id

    def all(self) -> list[Episode]:
        return [
            Episode(
                int(f["tick"]),
                f["topic"],
                f["content"],
                tuple(json.loads(f["concepts"])),
                float(f["salience"]),
                f.get("source", ""),
                float(f.get("at", 0.0)),
                id=entry_id,
            )
            for entry_id, f in self.client.xrange(self.key)
        ]

    def remove(self, ids: Iterable[str]) -> None:
        if ids := list(ids):
            self.client.xdel(self.key, *ids)

    def clear(self) -> None:
        self.client.delete(self.key)


_ID_NAMESPACE = uuid.UUID("6f1c2a52-9a0e-4d8e-9a54-1b0a7c3e2f10")


@dataclass
class Memory:
    concepts: list[str]
    weight: float
    score: float  # similarity to the query
    text: str
    source: str = ""  # where the experience came from: heard, seen, said, imagined
    # What the brain answered, when the experience was something said to it
    reply: str = ""
    at: float = 0.0  # when it last happened
    partition: str = ""  # for facts: "self", "person:<Name>", ...
    topic: str = ""  # for facts: what it's about, e.g. "name"


class ConceptIndex:
    """One Qdrant point per concept set, embedded from the sentence it came from.

    Learning the same set again adds to its weight. The collection name
    includes the embedder's tag, so switching embedders starts a new collection.
    """

    def __init__(
        self, client: QdrantClient, collection: str, embedder: Embedder
    ) -> None:
        self.client = client
        self.embedder = embedder
        self.collection = f"{collection}_{embedder.tag}"
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(
                    size=self.embedder.dim, distance=models.Distance.COSINE
                ),
            )

    def add(
        self,
        concepts: Iterable[str],
        weight: float,
        text: str,
        source: str = "",
        reply: str = "",
        at: float = 0.0,
    ) -> None:
        """Store or strengthen a memory. It's found by what happened (text); the reply rides along."""
        concepts = sorted(set(concepts))
        if not concepts:
            return
        point_id = str(uuid.uuid5(_ID_NAMESPACE, " ".join(concepts)))
        existing = self.client.retrieve(self.collection, [point_id], with_payload=True)
        total = weight + (existing[0].payload["weight"] if existing else 0.0)
        self.client.upsert(
            self.collection,
            [
                models.PointStruct(
                    id=point_id,
                    vector=self.embedder.embed(text).tolist(),
                    payload={
                        "concepts": concepts,
                        "weight": total,
                        "text": text,
                        "source": source,
                        "reply": reply
                        or (existing[0].payload.get("reply", "") if existing else ""),
                        "at": max(
                            at, existing[0].payload.get("at", 0.0) if existing else 0.0
                        ),
                    },
                )
            ],
        )

    # Episodes and facts share the collection. Facts carry kind="fact" and a
    # partition ("self", "person:<Name>", ...); episode recall never sees them.
    _NOT_FACT = models.FieldCondition(key="kind", match=models.MatchValue(value="fact"))

    @staticmethod
    def _memory(p, score: float = 1.0) -> Memory:
        pl = p.payload
        return Memory(
            pl.get("concepts", []),
            pl.get("weight", 1.0),
            score,
            pl.get("text", ""),
            pl.get("source", ""),
            pl.get("reply", ""),
            pl.get("at", 0.0),
            pl.get("partition", ""),
            pl.get("topic", ""),
        )

    def search(
        self, vector: np.ndarray, limit: int = 5, min_score: float | None = None
    ) -> list[Memory]:
        """Stored experiences (not facts) similar to this vector, best first."""
        points = self.client.query_points(
            self.collection,
            query=np.asarray(vector).tolist(),
            limit=limit,
            with_payload=True,
            query_filter=models.Filter(must_not=[self._NOT_FACT]),
            score_threshold=self.embedder.recall_min
            if min_score is None
            else min_score,
        ).points
        return [self._memory(p, p.score) for p in points]

    def strongest(self, n: int = 20) -> list[Memory]:
        """The n most heavily weighted experiences."""
        points, _ = self.client.scroll(
            self.collection,
            limit=1000,
            with_payload=True,
            scroll_filter=models.Filter(must_not=[self._NOT_FACT]),
        )
        best = sorted(points, key=lambda p: p.payload["weight"], reverse=True)[:n]
        return [self._memory(p) for p in best]

    def prune(self, min_weight: float) -> int:
        weak = models.Filter(
            must=[
                models.FieldCondition(key="weight", range=models.Range(lt=min_weight))
            ],
            must_not=[self._NOT_FACT],  # facts are kept until replaced
        )
        count = self.client.count(self.collection, count_filter=weak, exact=True).count
        if count:
            self.client.delete(
                self.collection, points_selector=models.FilterSelector(filter=weak)
            )
        return count

    def __len__(self) -> int:
        """How many experiences are stored (facts are counted by partitions())."""
        not_fact = models.Filter(must_not=[self._NOT_FACT])
        return self.client.count(
            self.collection, count_filter=not_fact, exact=True
        ).count

    # ---- partitions of facts ---------------------------------------------

    def put_fact(
        self, partition: str, topic: str, text: str, source: str = "", at: float = 0.0
    ) -> bool:
        """Store a fact in a partition. A fact on the same topic replaces the old one.
        Returns True if this is new or different from what was stored."""
        topic = topic.strip().lower()
        point_id = str(uuid.uuid5(_ID_NAMESPACE, f"fact|{partition}|{topic}"))
        existing = self.client.retrieve(self.collection, [point_id], with_payload=True)
        changed = not existing or existing[0].payload.get("text") != text
        self.client.upsert(
            self.collection,
            [
                models.PointStruct(
                    id=point_id,
                    vector=self.embedder.embed(text).tolist(),
                    payload={
                        "kind": "fact",
                        "partition": partition,
                        "topic": topic,
                        "text": text,
                        "source": source,
                        "at": at,
                        "weight": 1.0,
                        "concepts": [],
                    },
                )
            ],
        )
        return changed

    def facts(self, partition: str, limit: int = 8) -> list[Memory]:
        """The facts in a partition, most recently learned first."""
        points, _ = self.client.scroll(
            self.collection,
            limit=1000,
            with_payload=True,
            scroll_filter=models.Filter(
                must=[
                    self._NOT_FACT,
                    models.FieldCondition(
                        key="partition", match=models.MatchValue(value=partition)
                    ),
                ]
            ),
        )
        return [
            self._memory(p)
            for p in sorted(points, key=lambda p: -p.payload.get("at", 0.0))[:limit]
        ]

    def partitions(self) -> dict[str, int]:
        """Every partition and how many facts it holds."""
        points, _ = self.client.scroll(
            self.collection,
            limit=10000,
            with_payload=True,
            scroll_filter=models.Filter(must=[self._NOT_FACT]),
        )
        counts: dict[str, int] = {}
        for p in points:
            counts[p.payload["partition"]] = counts.get(p.payload["partition"], 0) + 1
        return counts

    def move_partition(self, old: str, new: str) -> int:
        """Move every fact from one partition into another (e.g. once a person's name is known).
        A fact already in the new partition on the same topic wins if it's more recent."""
        moving = self.facts(old, limit=10000)
        current = {m.topic: m.at for m in self.facts(new, limit=10000)}
        for m in moving:
            if m.at >= current.get(m.topic, -1.0):
                self.put_fact(new, m.topic, m.text, m.source, m.at)
        if moving:
            ids = [
                str(uuid.uuid5(_ID_NAMESPACE, f"fact|{old}|{m.topic}")) for m in moving
            ]
            self.client.delete(
                self.collection, points_selector=models.PointIdsList(points=ids)
            )
        return len(moving)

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


def open_stores(
    name: str = "default", mode: str | None = None, embedder: Embedder | None = None
) -> Stores:
    """Connect to Redis and Qdrant, or fall back to in-process stores.

    mode: "docker" (require the containers), "memory" (never use them) or
    "auto" (use them if reachable). Defaults to $BRAIN_STORES, then "auto".
    `name` namespaces the data so several brains can share the containers.
    `embedder` must be the one the brain uses (default: the shared one).
    """
    embedder = embedder or default_embedder()
    mode = mode or os.environ.get("BRAIN_STORES", "auto")
    if mode not in ("auto", "docker", "memory"):
        raise ValueError(f"BRAIN_STORES must be auto, docker or memory, not {mode!r}")
    redis_url = os.environ.get("BRAIN_REDIS_URL", "redis://localhost:6379/0")
    qdrant_url = os.environ.get("BRAIN_QDRANT_URL", "http://localhost:6333")

    if mode != "memory":
        try:
            r = redis.Redis.from_url(
                redis_url, decode_responses=True, socket_connect_timeout=1
            )
            r.ping()
            q = QdrantClient(url=qdrant_url, timeout=2)
            q.get_collections()
            return Stores(
                RedisEpisodicLog(r, f"brain:{name}:episodic"),
                ConceptIndex(q, f"brain_{name}_knowledge", embedder),
                f"Redis at {redis_url}, Qdrant at {qdrant_url}",
            )
        except Exception as exc:
            if mode == "docker":
                raise RuntimeError(
                    f"Can't reach Redis ({redis_url}) and Qdrant ({qdrant_url}). "
                    "Start them with `docker compose up -d`."
                ) from exc

    return Stores(
        MemoryEpisodicLog(),
        ConceptIndex(QdrantClient(":memory:"), f"brain_{name}_knowledge", embedder),
        "in-process memory (run `docker compose up -d` to use Redis and Qdrant)",
    )
