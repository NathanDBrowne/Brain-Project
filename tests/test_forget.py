import asyncio
import unittest

import numpy as np
from support import embedder, make_brain
from test_export import FakePage, chat_session

from brain_project.services import Valuation


class ForgetEverythingTests(unittest.TestCase):
    def lived_in_brain(self):
        brain = make_brain()
        for text in (
            "My name is Nate. I created you",
            "The client hated the draft",
            "Thanks for the coffee",
        ):
            brain.hear(text)
        brain.sleep()
        brain.hear("Hello again")
        brain.mods.set("dopamine", 0.9)
        brain.mods.frozen = True
        return brain

    def test_erases_memories_and_learning(self):
        brain = self.lived_in_brain()
        self.assertTrue(brain.episodic.log.all())
        self.assertGreater(len(brain.knowledge.index), 0)
        brain.forget_everything()
        self.assertEqual(brain.episodic.log.all(), [])
        self.assertEqual(len(brain.knowledge.index), 0)
        self.assertEqual(brain.executive.goals, [])
        self.assertEqual(list(brain.language.dialogue), [])
        self.assertIsNone(brain.self_model.self_vector)
        self.assertEqual(brain.tick, 0)
        self.assertFalse(brain.mods.frozen)
        self.assertEqual(brain.mods.dopamine, 0.5)
        self.assertFalse(np.any(brain.valuation.critic.w))

    def test_keeps_the_seed_reactions(self):
        brain = self.lived_in_brain()
        brain.forget_everything()
        fresh = Valuation(embedder())
        v = embedder().embed("Thanks for the coffee")
        np.testing.assert_allclose(
            brain.valuation.amygdala.predict(v), fresh.amygdala.predict(v)
        )
        threat, _ = brain.valuation.read(embedder().embed("The building is on fire"))
        self.assertGreater(threat, 0.6)

    def test_it_no_longer_recalls_what_it_was_told(self):
        brain = self.lived_in_brain()
        brain.forget_everything()
        ticks = brain.hear("What is my name?")
        self.assertFalse([e for _, es in ticks for e in es if e.topic == "recall"])


class FakeDialogPage(FakePage):
    def __init__(self):
        super().__init__()
        self.popped = 0

    def pop_dialog(self):
        self.popped += 1


class ForgetButtonTests(unittest.TestCase):
    def session(self):
        app = chat_session()
        app.page = FakeDialogPage()
        return app

    def test_cancel_keeps_everything(self):
        app = self.session()
        before = len(app.brain.episodic.log.all())
        app.ask_forget(None)
        self.assertEqual(app.page.dialogs[-1].title.value, "Erase its memory?")
        app.cancel_forget(None)
        self.assertEqual(len(app.brain.episodic.log.all()), before)
        self.assertEqual(app.page.popped, 1)

    def test_a_double_click_opens_one_dialog(self):
        app = self.session()
        app.ask_forget(None)
        app.ask_forget(None)
        self.assertEqual(len(app.page.dialogs), 1)
        asyncio.run(app.forget(None))
        self.assertEqual(
            sum("You erased its memory" in e.get("text", "") for e in app.log), 1
        )

    def test_confirm_erases_and_notes_it(self):
        app = self.session()
        app.ask_forget(None)
        asyncio.run(app.forget(None))
        self.assertEqual(app.brain.episodic.log.all(), [])
        self.assertIn("You erased its memory", app.log[-1]["text"])
        self.assertEqual(app.goal_text.value, "Nothing yet")
        self.assertFalse(app.freeze.value)
        asyncio.run(app.export(None))  # the conversation on screen can still be copied
        self.assertIn("**You:** The client hated the draft", app.clipboard.text)


if __name__ == "__main__":
    unittest.main()
