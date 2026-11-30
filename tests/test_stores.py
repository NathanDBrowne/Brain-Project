import os
import unittest
import uuid

from brain_project.stores import (ConceptIndex, Episode, HashingEmbedder, MemoryEpisodicLog,
                                  RedisEpisodicLog, open_stores)


class EmbedderTests(unittest.TestCase):
    def test_shared_spelling_is_closer_than_unrelated_words(self):
        e = HashingEmbedder()
        dot = lambda a, b: sum(x * y for x, y in zip(a, b))
        annoyed, annoying, window = e.embed(["annoyed"]), e.embed(["annoying"]), e.embed(["window"])
        self.assertGreater(dot(annoyed, annoying), dot(annoyed, window) + 0.3)


class ConceptIndexTests(unittest.TestCase):
    def setUp(self):
        self.index = open_stores(f"t{uuid.uuid4().hex[:8]}", mode="memory").knowledge

    def test_repeat_learning_adds_weight_to_one_point(self):
        self.index.add(["sam", "annoyed", "deadline"], 0.5)
        self.index.add(["deadline", "sam", "annoyed"], 0.25)
        self.assertEqual(len(self.index), 1)
        (concepts, weight, _), = self.index.search(["sam", "annoyed", "deadline"])
        self.assertEqual(concepts, ["annoyed", "deadline", "sam"])
        self.assertAlmostEqual(weight, 0.75)

    def test_search_finds_overlap_and_ignores_unrelated(self):
        self.index.add(["sam", "annoyed", "report", "deadline"], 1.0)
        self.index.add(["bird", "lands", "outside", "window"], 1.0)
        hits = self.index.search(["sam", "walks"])
        self.assertEqual([h[0] for h in hits], [["annoyed", "deadline", "report", "sam"]])

    def test_prune_removes_weak_sets(self):
        self.index.add(["sam", "coffee"], 0.1)
        self.index.add(["sam", "report"], 0.9)
        self.assertEqual(self.index.prune(0.3), 1)
        self.assertEqual(len(self.index), 1)


class MemoryLogTests(unittest.TestCase):
    def test_cap_drops_oldest(self):
        log = MemoryEpisodicLog(cap=2)
        for t in range(3):
            log.append(Episode(t, "percept", f"e{t}", ("x",), 0.5))
        self.assertEqual([e.content for e in log.all()], ["e1", "e2"])


@unittest.skipUnless(os.environ.get("BRAIN_STORES") == "docker",
                     "set BRAIN_STORES=docker with `docker compose up -d` running")
class DockerStoreTests(unittest.TestCase):
    def setUp(self):
        self.stores = open_stores(f"test_{uuid.uuid4().hex[:8]}", mode="docker")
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
        index.add(["sam", "annoyed", "deadline"], 1.0)
        self.assertEqual(index.search(["sam"])[0][0], ["annoyed", "deadline", "sam"])


if __name__ == "__main__":
    unittest.main()
