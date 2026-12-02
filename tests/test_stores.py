import os
import unittest
import uuid

from support import embedder

from brain_project.models.embedding import HashingEmbedder
from brain_project.stores import (
    ConceptIndex,
    Episode,
    MemoryEpisodicLog,
    RedisEpisodicLog,
    open_stores,
)


class EmbedderTests(unittest.TestCase):
    def test_hashing_fallback_matches_shared_spelling(self):
        e = HashingEmbedder()
        annoyed, annoying, window = (
            e.embed("annoyed"),
            e.embed("annoying"),
            e.embed("window"),
        )
        self.assertGreater(annoyed @ annoying, annoyed @ window + 0.3)

    def test_real_embeddings_match_meaning(self):
        e = embedder()
        boss, manager, bird = e.embed_many(
            ["my boss is angry", "the manager is furious", "a bird sings"]
        )
        self.assertGreater(boss @ manager, boss @ bird + 0.2)


class ConceptIndexTests(unittest.TestCase):
    def setUp(self):
        self.index = open_stores(
            f"t{uuid.uuid4().hex[:8]}", mode="memory", embedder=embedder()
        ).knowledge

    def test_repeat_learning_adds_weight_to_one_point(self):
        self.index.add(
            ["sam", "annoyed", "deadline"], 0.5, "Sam is annoyed about the deadline"
        )
        self.index.add(
            ["deadline", "sam", "annoyed"], 0.25, "Sam is annoyed about the deadline"
        )
        self.assertEqual(len(self.index), 1)
        (memory,) = self.index.search(
            embedder().embed("Sam is annoyed about the deadline")
        )
        self.assertEqual(memory.concepts, ["annoyed", "deadline", "sam"])
        self.assertAlmostEqual(memory.weight, 0.75)

    def test_search_finds_related_meaning_and_ignores_unrelated(self):
        self.index.add(
            ["boss", "annoyed", "deadline"],
            1.0,
            "The deadline moved up and the boss is annoyed",
        )
        self.index.add(["bird", "window"], 1.0, "Look, a bird outside the window")
        hits = self.index.search(embedder().embed("The boss wants to talk"))
        self.assertEqual(
            [h.text for h in hits], ["The deadline moved up and the boss is annoyed"]
        )
        self.assertEqual(
            self.index.search(embedder().embed("What is your favourite colour?")), []
        )

    def test_prune_removes_weak_memories(self):
        self.index.add(["sam", "coffee"], 0.1, "Sam has coffee")
        self.index.add(["sam", "report"], 0.9, "Sam reads the report")
        self.assertEqual(self.index.prune(0.3), 1)
        self.assertEqual(len(self.index), 1)


class MemoryLogTests(unittest.TestCase):
    def test_cap_drops_oldest(self):
        log = MemoryEpisodicLog(cap=2)
        for t in range(3):
            log.append(Episode(t, "percept", f"e{t}", ("x",), 0.5))
        self.assertEqual([e.content for e in log.all()], ["e1", "e2"])


@unittest.skipUnless(
    os.environ.get("BRAIN_STORES") == "docker",
    "set BRAIN_STORES=docker with `docker compose up -d` running",
)
class DockerStoreTests(unittest.TestCase):
    def setUp(self):
        self.stores = open_stores(
            f"test_{uuid.uuid4().hex[:8]}", mode="docker", embedder=embedder()
        )
        self.addCleanup(self.stores.clear)

    def test_redis_log_round_trip_and_remove(self):
        log = self.stores.episodic
        self.assertIsInstance(log, RedisEpisodicLog)
        a = log.append(Episode(1, "percept", "Sam walks in", ("sam", "walks"), 0.41))
        log.append(Episode(2, "feeling", "uneasy", ("annoyed",), 0.9))
        self.assertEqual([e.content for e in log.all()], ["Sam walks in", "uneasy"])
        self.assertEqual(log.all()[0].concepts, ("sam", "walks"))
        log.remove([a])
        self.assertEqual([e.content for e in log.all()], ["uneasy"])
        self.assertGreater(log.client.ttl(log.key), 0)

    def test_qdrant_index_round_trip(self):
        index = self.stores.knowledge
        self.assertIsInstance(index, ConceptIndex)
        index.add(
            ["sam", "annoyed", "deadline"], 1.0, "Sam is annoyed about the deadline"
        )
        self.assertEqual(
            index.search(embedder().embed("Sam seems annoyed"))[0].concepts,
            ["annoyed", "deadline", "sam"],
        )


if __name__ == "__main__":
    unittest.main()
