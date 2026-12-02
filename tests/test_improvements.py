import itertools
import unittest

from support import embedder, make_brain, speech
from test_models import FakeLM

from brain_project.models.lm import first_sentences


def topics(ticks, topic):
    return [e for _, es in ticks for e in es if e.topic == topic]


class DaydreamSuppressionTests(unittest.TestCase):
    def test_no_daydreams_during_a_conversation_turn(self):
        lm = FakeLM("I imagine a breeze.")
        brain = make_brain(lm=lm)
        brain.hear("The client hated the draft")
        brain.sleep()
        brain.wake_up(ticks=1)  # a daydream starts...
        ticks = brain.hear("Hello")  # ...and speech interrupts it
        self.assertEqual(topics(ticks, "daydream"), [])
        reply_prompt = [p for p in lm.prompts if "Now the person says" in p][-1]
        self.assertNotIn("breeze", reply_prompt)

    def test_resting_frees_the_mind_to_wander_again(self):
        brain = make_brain()
        brain.hear("The client hated the draft")
        self.assertTrue(topics(brain.wake_up(ticks=3), "daydream"))

    def test_language_leaves_daydreams_out_of_the_reply(self):
        lm = FakeLM("Okay.")
        brain = make_brain(lm=lm)
        brain.hear("The client hated the draft")
        self.assertNotIn("passing thought", lm.prompts[-1])


class QuieterBusTests(unittest.TestCase):
    def test_at_most_one_plan_per_stance_change(self):
        brain = make_brain()
        brain.hear("The client hated the draft")
        brain.sleep()
        brain.wake_up()
        ticks = brain.hear("Why not?")
        plans = topics(ticks, "plan")
        stances = [p.data["stance"] for p in plans]
        self.assertLessEqual(len(plans), 2)
        self.assertEqual(
            len(stances), len(set(itertools.pairwise(stances))) + 1 if stances else 0
        )

    def test_remembered_feelings_form_goals_but_make_no_plans(self):
        brain = make_brain()
        brain.hear("The client hated the draft")
        brain.sleep()
        ticks = brain.wake_up()
        self.assertTrue(
            [f for f in topics(ticks, "feeling") if f.data.get("remembered")]
        )
        self.assertEqual(topics(ticks, "plan"), [])
        self.assertEqual(brain.executive.goal.memory, "The client hated the draft")

    def test_inner_speech_only_narrates_a_change_of_mind(self):
        brain = make_brain()
        brain.hear("The client hated the draft")
        lines = [
            e.content
            for _, es in [
                (0, topics(brain.hear("Thanks for the coffee"), "inner_speech"))
            ]
            for e in es
        ]
        self.assertEqual(len(lines), len(set(lines)))
        self.assertFalse([l for l in lines if l.startswith('"That brings back')])


class WorryTests(unittest.TestCase):
    def test_questions_and_challenges_are_not_threats(self):
        brain = make_brain()
        for text in (
            "Why not?",
            'You did not feel an obligation to say "hello" back?',
            "That's not true",
            "Don't you care?",
            "Why would you say something like that?",
        ):
            threat, _ = brain.valuation.read(embedder().embed(text))
            self.assertLess(threat, 0.3, text)

    def test_ending_is_still_frightening(self):
        threat, _ = make_brain().valuation.read(
            embedder().embed(
                "How would you feel if I told you I'm never going to wake you up again"
            )
        )
        self.assertGreater(threat, 0.6)

    def test_a_weak_worry_must_come_back_to_become_a_goal(self):
        ex = make_brain().executive
        v = embedder().embed("The meeting might run late")
        ex.consider("resolve", "The meeting might run late", v, 0.55, "heard")
        self.assertIsNone(ex.goal)
        ex.consider("resolve", "The meeting might run late", v, 0.55, "heard")
        self.assertEqual(ex.goal.memory, "The meeting might run late")

    def test_a_strong_worry_becomes_a_goal_at_once(self):
        ex = make_brain().executive
        ex.consider(
            "resolve",
            "The building is on fire",
            embedder().embed("The building is on fire"),
            0.9,
            "seen",
        )
        self.assertIsNotNone(ex.goal)


class ExchangeRecallTests(unittest.TestCase):
    def test_recall_brings_back_what_it_answered(self):
        lm = FakeLM("That feels good. I'm glad to know who made me.")
        brain = make_brain(lm=lm)
        brain.hear("My name is Nate. I created you")
        brain.sleep()
        (memory,) = [m for m in brain.knowledge.index.strongest() if "Nate" in m.text]
        self.assertEqual(memory.reply, lm.answer)
        brain.hear("Who created you?")
        self.assertIn(
            'a person said to you: "My name is Nate. I created you", and you answered: '
            '"That feels good. I\'m glad to know who made me."',
            lm.prompts[-1],
        )


class ReplyLengthTests(unittest.TestCase):
    def test_first_sentences(self):
        self.assertEqual(first_sentences("One. Two! Three? Four.", 2), "One. Two!")
        self.assertEqual(first_sentences("No full stop here", 2), "No full stop here")

    def test_spoken_replies_are_two_sentences_at_most(self):
        brain = make_brain(
            lm=FakeLM("First thought. Second thought. Third thought. Fourth.")
        )
        self.assertEqual(
            speech(brain.hear("Hello"))[0].content, "First thought. Second thought."
        )


if __name__ == "__main__":
    unittest.main()
