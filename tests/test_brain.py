import unittest

from support import make_brain, speech

from brain_project import Event
from brain_project.core.neuromod import Neuromodulators
from brain_project.core.workspace import GlobalWorkspace


class WorkspaceTests(unittest.TestCase):
    def test_broadcasts_at_most_capacity_events(self):
        ws = GlobalWorkspace(Neuromodulators(), capacity=4)
        ws.submit(
            Event("percept", f"thing {i}", "test", 0.5 + i / 100) for i in range(10)
        )
        chosen = ws.gate()
        self.assertEqual(
            [e.content for e in chosen], ["thing 9", "thing 8", "thing 7", "thing 6"]
        )

    def test_alertness_lets_weaker_events_through(self):
        mods = Neuromodulators()
        ws = GlobalWorkspace(mods)
        ws.submit([Event("percept", "faint noise", "test", 0.25)])
        self.assertEqual(ws.gate(), [])
        mods.noradrenaline = 1.0
        self.assertEqual(
            len(ws.gate()), 1
        )  # it was still waiting, and now clears the bar

    def test_ignored_events_fade(self):
        ws = GlobalWorkspace(Neuromodulators(serotonin=0.0))  # patience of one tick
        ws.submit([Event("percept", "faint noise", "test", 0.1)])
        ws.gate()
        self.assertEqual(ws.pending, [])


class BrainTests(unittest.TestCase):
    def test_threat_raises_alertness_and_takes_the_bus(self):
        brain = make_brain()
        brain.sense("Sam walks in annoyed about the report deadline", 0.6)
        self.assertEqual(brain.step()[0].topic, "percept")
        self.assertIn("feeling", [e.topic for e in brain.step()])
        self.assertGreater(brain.mods.noradrenaline, 0.6)

    def test_sleep_turns_episodes_into_recall_by_meaning(self):
        brain = make_brain()
        brain.sense("Sam walks in annoyed about the report deadline", 0.6)
        for _ in range(4):
            brain.step()
        brain.sleep()
        brain.sense("Sam walks in", 0.5)
        brain.step()
        recalls = [e for e in brain.step() if e.topic == "recall"]
        self.assertTrue(recalls)
        self.assertIn("annoyed", recalls[0].data["memory"])


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.brain = make_brain()

    def reply(self, text):
        said = speech(self.brain.hear(text))
        self.assertEqual(len(said), 1)
        return said[0].content

    def test_threatening_news_gets_an_uneasy_answer(self):
        answer = self.reply("The deadline moved up and the boss is annoyed")
        self.assertIn("uneasy", answer)
        self.assertIn("deal with this first", answer)
        self.assertEqual(self.brain.executive.goal.kind, "resolve")

    def test_thanks_is_a_pleasant_surprise(self):
        self.assertIn("nicer than I expected", self.reply("Thanks for the coffee"))

    def test_threat_without_trigger_words(self):
        self.assertIn("uneasy", self.reply("The client hated the draft"))

    def test_remembers_after_sleep(self):
        self.reply("The deadline moved up and the boss is annoyed")
        self.brain.sleep()
        self.assertIn("reminds me of", self.reply("The boss wants to talk"))


if __name__ == "__main__":
    unittest.main()
