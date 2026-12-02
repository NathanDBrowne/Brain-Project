import unittest

from support import make_brain, speech
from test_models import FakeLM

from brain_project.services import KnowledgeStore
from brain_project.services.speech import speech_act
from brain_project.stores import Memory


def topics(ticks, topic):
    return [e for _, es in ticks for e in es if e.topic == topic]


class SleepConsolidatesOnceTests(unittest.TestCase):
    def test_sleep_clears_the_log(self):
        brain = make_brain()
        brain.hear("My name is Nate")
        self.assertTrue(brain.episodic.log.all())
        brain.sleep()
        self.assertEqual(brain.episodic.log.all(), [])

    def test_a_memory_isnt_strengthened_by_every_sleep(self):
        brain = make_brain()
        brain.hear("My name is Nate")
        brain.sleep()
        weight = next(
            m.weight
            for m in brain.knowledge.index.strongest()
            if m.text == "My name is Nate"
        )
        brain.sleep()
        brain.sleep()
        again = next(
            m.weight
            for m in brain.knowledge.index.strongest()
            if m.text == "My name is Nate"
        )
        self.assertEqual(weight, again)


class RecallTests(unittest.TestCase):
    def test_speech_acts(self):
        cases = {
            "What is your name": "question",
            "Have you got a name?": "question",
            "Do you like it": "question",
            "Go on then": "request",
            "Let's pick a name": "request",
            "Tell me your current name": "request",
            'Okay, your name is now "Number 3"': "statement",
            "I'm Nate": "statement",
        }
        for text, act in cases.items():
            self.assertEqual(speech_act(text), act, text)

    def test_a_statement_outranks_a_slightly_closer_question(self):
        question = Memory(["name"], 7.0, 0.84, "What's your name?")
        answer = Memory(
            ["name", "number"], 1.5, 0.76, 'Okay, your name is now "Number 3"'
        )
        self.assertGreater(KnowledgeStore.rank(answer), KnowledgeStore.rank(question))

    def test_recall_brings_back_the_fact_not_just_the_old_question(self):
        brain = make_brain()
        for text in (
            "What's your name?",
            "Have you got a name?",
            'Okay, your name is now "Number 3"',
        ):
            brain.hear(text)
        brain.sleep()
        recall = topics(brain.hear("What is your name"), "recall")[0]
        texts = [m["text"] for m in recall.data["memories"]]
        self.assertIn('Okay, your name is now "Number 3"', texts)
        self.assertLessEqual(len(texts), 3)


class WorkingOutTests(unittest.TestCase):
    def test_a_question_becomes_something_to_work_out(self):
        brain = make_brain()
        ticks = brain.hear("Shall we come up with a name for you?")
        self.assertTrue(topics(ticks, "goal"))
        self.assertEqual(
            brain.executive.goal.describe(),
            "work out: Shall we come up with a name for you?",
        )

    def test_a_short_follow_up_renews_the_same_problem(self):
        brain = make_brain()
        brain.hear("Shall we come up with a name for you?")
        brain.hear("Go on then")
        self.assertEqual(
            [g.memory for g in brain.executive.goals if g.kind == "work_out"],
            ["Shall we come up with a name for you?"],
        )

    def test_deliberation_comes_up_with_an_idea_and_language_says_it(self):
        lm = FakeLM("I'd like to be called Wren.")
        brain = make_brain(lm=lm)
        ticks = brain.hear("Shall we come up with a name for you?")
        ideas = topics(ticks, "idea")
        self.assertEqual(ideas[0].content, "I'd like to be called Wren.")
        self.assertIn(
            "What you're working out: a person said to you",
            next(p for p in lm.prompts if "working out" in p),
        )
        reply_prompt = [p for p in lm.prompts if "Now the person says" in p][-1]
        self.assertIn(
            "- an idea you had just now: I'd like to be called Wren.", reply_prompt
        )
        self.assertTrue(speech(ticks)[0].data["used_idea"])

    def test_saying_the_idea_eases_the_question(self):
        brain = make_brain(lm=FakeLM("I'd like to be called Wren."))
        brain.hear("Shall we come up with a name for you?")
        goal = next(g for g in brain.executive.goals if g.kind == "work_out")
        self.assertLess(goal.urgency, 0.4)

    def test_it_keeps_thinking_when_the_mind_wanders(self):
        lm = FakeLM(["Maybe Wren.", "Or Juniper.", "Perhaps Sol."])
        brain = make_brain(lm=lm)
        brain.hear("Shall we come up with a name for you?")
        before = len(brain.deliberation.ideas)
        brain.wake_up(ticks=3)
        self.assertGreater(len(brain.deliberation.ideas), before)
        self.assertIn(
            "Ideas you already had", [p for p in lm.prompts if "working out" in p][-1]
        )

    def test_statements_and_greetings_set_no_problem(self):
        brain = make_brain()
        self.assertFalse(topics(brain.hear("I'm Nate"), "goal"))
        self.assertIsNone(brain.deliberation.problem)

    def test_long_shot_stances_are_not_announced(self):
        brain = make_brain()
        for text in (
            "Shall we come up with a name for you?",
            "What about Proteus?",
            "Go on then",
        ):
            for p in topics(brain.hear(text), "plan"):
                self.assertGreaterEqual(p.data["confidence"], 0.2)


if __name__ == "__main__":
    unittest.main()
