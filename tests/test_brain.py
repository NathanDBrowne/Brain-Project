import unittest

from brain_project import Brain, Event
from brain_project.neuromod import Neuromodulators
from brain_project.stores import open_stores
from brain_project.workspace import GlobalWorkspace


class WorkspaceTests(unittest.TestCase):
    def test_broadcasts_at_most_capacity_events(self):
        ws = GlobalWorkspace(Neuromodulators(), capacity=4)
        ws.submit(Event("percept", f"thing {i}", "test", 0.5 + i / 100) for i in range(10))
        chosen = ws.gate()
        self.assertEqual(len(chosen), 4)
        self.assertEqual([e.content for e in chosen], ["thing 9", "thing 8", "thing 7", "thing 6"])

    def test_alertness_lets_weaker_events_through(self):
        mods = Neuromodulators()
        ws = GlobalWorkspace(mods)
        ws.submit([Event("percept", "faint noise", "test", 0.25)])
        self.assertEqual(ws.gate(), [])
        mods.noradrenaline = 1.0
        self.assertEqual(len(ws.gate()), 1)  # it was still waiting, and now clears the bar

    def test_ignored_events_fade(self):
        mods = Neuromodulators(serotonin=0.0)  # patience of one tick
        ws = GlobalWorkspace(mods)
        ws.submit([Event("percept", "faint noise", "test", 0.1)])
        ws.gate()
        self.assertEqual(ws.pending, [])


class BrainTests(unittest.TestCase):
    def test_threat_raises_alertness_and_takes_the_bus(self):
        brain = Brain(stores=open_stores(mode="memory"))
        brain.sense("Sam walks in annoyed about the report deadline", 0.6)
        first = brain.step()
        self.assertEqual(first[0].topic, "percept")
        topics = [e.topic for e in brain.step()]
        self.assertIn("feeling", topics)
        self.assertGreater(brain.mods.noradrenaline, 0.6)

    def test_sleep_turns_episodes_into_recall(self):
        brain = Brain(stores=open_stores(mode="memory"))
        brain.sense("Sam walks in annoyed about the report deadline", 0.6)
        for _ in range(4):
            brain.step()
        brain.sleep()
        brain.sense("Sam walks in", 0.5)
        brain.step()
        recalls = [e for e in brain.step() if e.topic == "recall"]
        self.assertTrue(recalls)
        self.assertIn("annoyed", recalls[0].concepts)


if __name__ == "__main__":
    unittest.main()
