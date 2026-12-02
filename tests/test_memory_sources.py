import os
import unittest
import uuid

from support import embedder, make_brain
from test_models import FakeLM

from brain_project.core.events import Event
from brain_project.services.language import language_prompt
from brain_project.services.speech import attributed, source_of
from brain_project.stores import Episode, open_stores


class SourceMonitoringTests(unittest.TestCase):
    def test_every_experience_gets_a_source(self):
        cases = {
            ("percept", "speech"): "heard",
            ("percept", "sight"): "seen",
            ("speech", None): "said",
            ("daydream", None): "imagined",
            ("feeling", None): "felt",
        }
        for (topic, modality), expected in cases.items():
            data = {"modality": modality} if modality else {}
            self.assertEqual(source_of(Event(topic, "x", "test", data=data)), expected)

    def test_memories_are_told_with_their_source(self):
        self.assertEqual(
            attributed("My name is Nate. I created you", "heard"),
            'a person said to you: "My name is Nate. I created you"',
        )
        self.assertEqual(attributed("Hello", "said"), 'you said: "Hello"')
        self.assertEqual(attributed("a river", "imagined"), "you imagined: a river")
        self.assertEqual(attributed("old memory", ""), "you remember: old memory")

    def test_source_survives_the_log_sleep_recall_and_goals(self):
        brain = make_brain()
        brain.hear("My name is Nate. I created you")
        sources = {(ep.topic, ep.source) for ep in brain.episodic.log.all()}
        self.assertIn(("percept", "heard"), sources)
        self.assertIn(("speech", "said"), sources)
        brain.sleep()
        (memory,) = [m for m in brain.knowledge.index.strongest() if "Nate" in m.text]
        self.assertEqual(memory.source, "heard")
        ticks = brain.hear("What is my name?")
        recalls = [e for _, es in ticks for e in es if e.topic == "recall"]
        self.assertEqual(
            (recalls[0].data["memory"], recalls[0].data["source"]),
            ("My name is Nate. I created you", "heard"),
        )

    def test_a_goal_remembers_who_said_it(self):
        brain = make_brain()
        brain.hear("I'm never going to wake you up again")
        self.assertEqual(brain.executive.goal.source, "heard")

    def test_replay_attributes_the_memory(self):
        lm = FakeLM("Maybe they will wake me after all.")
        brain = make_brain(lm=lm)
        brain.hear("I'm never going to wake you up again")
        brain.sleep()  # a new day: memories can be replayed again
        lm.prompts.clear()
        brain.wake_up()
        self.assertIn(
            'a person said to you: "I\'m never going to wake you up again"',
            lm.prompts[0],
        )


class WorkingMemoryTests(unittest.TestCase):
    def test_reply_prompt_includes_the_recent_conversation(self):
        lm = FakeLM("I hope I won't have to.")
        brain = make_brain(lm=lm)
        brain.hear("My name is Nate. I created you")
        brain.hear("Why do you hope that?")
        prompt = [p for p in lm.prompts if "Now the person says" in p][-1]
        self.assertIn(
            'The conversation so far:\n- The person: "My name is Nate. I created you"\n- You: "I hope I won\'t have to."',
            prompt,
        )
        self.assertIn('Now the person says to you: "Why do you hope that?"', prompt)

    def test_it_keeps_only_the_last_few_exchanges(self):
        brain = make_brain()
        for text in ("one", "two", "three", "four"):
            brain.hear(f"Message {text}")
        self.assertEqual(
            [they for they, _ in brain.language.dialogue],
            ["Message two", "Message three", "Message four"],
        )

    def test_working_memory_fades_with_sleep(self):
        brain = make_brain()
        brain.hear("Hello")
        brain.sleep()
        self.assertEqual(list(brain.language.dialogue), [])

    def test_recalled_memory_in_prompt_says_who_said_it(self):
        heard = Event(
            "percept", "What is my name?", "perception", data={"modality": "speech"}
        )
        recall = Event(
            "recall",
            'reminds me of "My name is Nate. I created you"',
            "knowledge",
            data={"memory": "My name is Nate. I created you", "source": "heard"},
        )
        prompt = language_prompt(heard, [recall])
        self.assertIn(
            '- a memory: a person said to you: "My name is Nate. I created you"', prompt
        )


@unittest.skipUnless(
    os.environ.get("BRAIN_STORES") == "docker",
    "set BRAIN_STORES=docker with `docker compose up -d` running",
)
class DockerSourceTests(unittest.TestCase):
    def test_redis_and_qdrant_keep_the_source(self):
        stores = open_stores(
            f"test_{uuid.uuid4().hex[:8]}", mode="docker", embedder=embedder()
        )
        self.addCleanup(stores.clear)
        stores.episodic.append(
            Episode(1, "percept", "My name is Nate", ("name", "nate"), 0.6, "heard")
        )
        self.assertEqual(stores.episodic.all()[0].source, "heard")
        stores.knowledge.add(["name", "nate"], 1.0, "My name is Nate", "heard")
        self.assertEqual(stores.knowledge.strongest()[0].source, "heard")


if __name__ == "__main__":
    unittest.main()
