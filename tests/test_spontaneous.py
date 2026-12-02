import asyncio
import unittest

from support import embedder, make_brain, speech
from test_models import FakeLM

from brain_project.app.life import Life
from brain_project.core.events import Event
from brain_project.services import Context
from brain_project.services.language import language_prompt


def quiet(brain, ticks):
    """Its own time: attention released, ticking with nothing to answer."""
    brain.release_attention()
    return [(brain.tick, brain.step()) for _ in range(ticks)]


def unprompted(ticks):
    return [
        e
        for _, es in ticks
        for e in es
        if e.topic == "speech" and e.data.get("spontaneous")
    ]


class SpeakingUpTests(unittest.TestCase):
    def test_shares_a_new_idea_in_quiet_time(self):
        lm = FakeLM(
            [
                "Let's talk names.",
                "I'd like to be called Wren.",
                "Wren feels right to me.",
            ]
        )
        brain = make_brain(lm=lm)
        brain.hear("Shall we come up with a name for you?")
        said = unprompted(quiet(brain, 30))
        self.assertTrue(said)
        self.assertEqual(said[0].data["voice"], "lm")
        prompt = next(p for p in lm.prompts if "unprompted" in p)
        self.assertIn("- an idea you just had:", prompt)
        self.assertIn(
            '(about what the person said: "Shall we come up with a name for you?")',
            prompt,
        )

    def test_without_a_language_model_it_says_the_idea_itself(self):
        brain = make_brain()
        brain.language.on_broadcast(
            Event(
                "idea",
                "I'd like to be called Wren.",
                "deliberation",
                data={"problem": "a name?"},
            ),
            Context(brain.tick, brain.mods, True),
        )
        said = unprompted(quiet(brain, 2))
        self.assertEqual(said[0].content, "I'd like to be called Wren.")
        self.assertEqual(said[0].data["answered"], "a name?")

    def test_prefers_to_wait_for_an_answer_to_its_own_question(self):
        brain = make_brain()
        lang, ctx = brain.language, Context(brain.tick, brain.mods, True)
        lang.say("What should I call you?", "lm", tick=-100)
        self.assertTrue(lang.awaiting_reply)
        lang.on_broadcast(Event("idea", "Maybe Wren.", "deliberation"), ctx)
        self.assertEqual(unprompted(quiet(brain, 3)), [])  # an ordinary urge waits

    def test_a_strong_enough_urge_still_speaks_while_waiting(self):
        brain = make_brain()
        lang, ctx = brain.language, Context(brain.tick, brain.mods, True)
        lang.say("What should I call you?", "lm", tick=-100)
        fire = Event(
            "feeling",
            "uneasy about: the building is on fire",
            "valuation",
            data={
                "threat": 0.97,
                "memory": "The building is on fire",
                "source": "seen",
            },
        )
        lang.on_broadcast(fire, ctx)
        self.assertTrue(unprompted(quiet(brain, 2)))

    def test_your_reply_ends_the_wait(self):
        brain = make_brain()
        brain.language.say("What should I call you?", "lm", tick=-100)
        brain.hear("Call me Nate")
        self.assertFalse(brain.language.awaiting_reply)

    def test_leaves_a_pause_between_unprompted_remarks(self):
        brain = make_brain()
        lang = brain.language
        for idea in ("Maybe Wren.", "Or Juniper."):
            lang.on_broadcast(
                Event("idea", idea, "deliberation"),
                Context(brain.tick, brain.mods, True),
            )
            said = unprompted(quiet(brain, 3))
            if idea == "Maybe Wren.":
                self.assertEqual(len(said), 1)
            else:
                self.assertEqual(said, [])  # too soon after the first

    def test_what_it_was_about_to_say_is_dropped_when_you_speak(self):
        brain = make_brain(lm=FakeLM("I was going to say Wren."))
        lang = brain.language
        lang.on_broadcast(
            Event("idea", "Maybe Wren.", "deliberation"),
            Context(brain.tick, brain.mods, True),
        )
        quiet(brain, 1)  # it starts composing
        self.assertTrue(lang._spontaneous)
        ticks = brain.hear("Hello")
        self.assertEqual(unprompted(ticks), [])
        self.assertEqual(len(speech(ticks)), 1)

    def test_life_shows_unprompted_speech_and_resets_the_quiet_timer(self):
        clock = [1000.0]
        changes = []
        brain = make_brain(
            lm=FakeLM(["Hmm.", "I'd like to be called Wren.", "Wren, I think."])
        )
        life = Life(
            brain,
            tick_seconds=0,
            sleep_after=60,
            clock=lambda: clock[0],
            on_change=lambda k, p: changes.append((k, p)),
        )
        asyncio.run(life.hear("Shall we come up with a name for you?"))
        clock[0] += 30
        for _ in range(30):
            asyncio.run(life.beat())
        spoken = [
            e
            for k, p in changes
            if k == "thoughts"
            for e in p[1]
            if e.topic == "speech"
        ]
        self.assertTrue(spoken)
        self.assertEqual(life.last_answered, 1030.0)


class LogFixTests(unittest.TestCase):
    def test_familiar_speech_still_reaches_the_bus(self):
        brain = make_brain()
        brain.hear("What's your name?")
        brain.hear("That's correct - what's your name?")
        ticks = brain.hear("What's your name?")
        self.assertTrue([e for _, es in ticks for e in es if e.topic == "percept"])
        self.assertTrue(speech(ticks))

    def test_its_own_words_dont_become_worries(self):
        brain = make_brain()
        ex = brain.executive
        own = Event(
            "feeling",
            "uneasy remembering: I'm sorry to have been curt",
            "valuation",
            data={
                "threat": 0.77,
                "memory": "I'm sorry to have been curt",
                "source": "said",
                "remembered": True,
            },
            vector=embedder().embed("I'm sorry to have been curt"),
        )
        ex.on_broadcast(own, Context(0, brain.mods, True))
        ex.on_broadcast(own, Context(1, brain.mods, True))
        self.assertIsNone(ex.goal)

    def test_prompts_say_a_person_not_someone_and_dont_say_nothing_came_to_mind(self):
        heard = Event("percept", "hello", "perception", data={"modality": "speech"})
        recall = Event(
            "recall",
            "x",
            "knowledge",
            data={"memory": "My name is Nate", "source": "heard"},
        )
        empty = language_prompt(heard, [])
        self.assertNotIn("nothing came to mind", empty)
        self.assertIn('Now the person says to you: "hello"', empty)
        self.assertIn(
            'a person said to you: "My name is Nate"', language_prompt(heard, [recall])
        )
        self.assertNotIn("someone", language_prompt(heard, [recall]).lower())


if __name__ == "__main__":
    unittest.main()
