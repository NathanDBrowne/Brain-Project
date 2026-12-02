import json
import os
import unittest
import uuid
from concurrent.futures import Future

from support import embedder, make_brain

from brain_project.models.lm import SlowThought
from brain_project.services.memory.long_term.explicit.semantic import FACTS_SYSTEM, heuristic_facts, parse_facts
from brain_project.stores import open_stores


class RoutingLM:
    """A fake model: JSON facts for the semantic memory, a fixed line for everything else."""

    def __init__(self, facts=None, reply="Okay."):
        self.facts, self.reply, self.prompts = facts or {}, reply, []

    def describe(self):
        return "routing fake"

    def answer(self, system, prompt):
        self.prompts.append((system, prompt))
        if system == FACTS_SYSTEM:
            for needle, facts in self.facts.items():
                if needle in prompt:
                    return json.dumps(facts)
            return "[]"
        return self.reply

    def chat(self, system, prompt, max_tokens=90):
        return self.answer(system, prompt)

    def think(self, system, prompt, ready_at, fallback, max_tokens=90):
        f = Future()
        f.set_result(self.answer(system, prompt))
        return SlowThought(f, ready_at, fallback)


def quiet(brain, n=4):
    brain.release_attention()
    return [(brain.tick, brain.step()) for _ in range(n)]


def facts_of(brain, partition):
    return [m.text for m in brain.knowledge.index.facts(partition)]


class HeuristicFactTests(unittest.TestCase):
    def test_word_patterns(self):
        self.assertEqual(heuristic_facts("I'm Nate", "Hi Nate.")[0]["value"], "Nate")
        self.assertEqual(
            heuristic_facts('Okay, your name is now "Number 3"', "Fine.")[0]["fact"],
            "Your name is Number 3.",
        )
        self.assertEqual(
            heuristic_facts("I created you", "Oh.")[0]["topic"], "created you"
        )
        self.assertEqual(
            heuristic_facts(None, "I'll call myself Wren.")[0]["fact"],
            "Your name is Wren.",
        )
        self.assertEqual(heuristic_facts("Hello there", "Hi."), [])

    def test_parse_facts_ignores_junk(self):
        text = 'Sure! [{"about": "self", "topic": "name", "fact": "Your name is Echo."}, {"oops": 1}] done'
        self.assertEqual(
            parse_facts(text),
            [
                {
                    "about": "self",
                    "topic": "name",
                    "fact": "Your name is Echo.",
                    "value": "",
                }
            ],
        )
        self.assertEqual(parse_facts("no json here"), [])


class PartitionTests(unittest.TestCase):
    def test_self_partition_and_newer_facts_replace_older(self):
        brain = make_brain()
        brain.hear("Your name is Echo.")
        brain.hear('Okay, your name is now "Number 3"')
        self.assertEqual(facts_of(brain, "self"), ["Your name is Number 3."])

    def test_a_persons_partition_is_set_up_when_first_needed(self):
        brain = make_brain()
        self.assertEqual(brain.knowledge.index.partitions(), {})
        brain.hear("I'm Nate")
        self.assertEqual(brain.semantic.speaker, "Nate")
        self.assertEqual(facts_of(brain, "person:Nate"), ["The person's name is Nate."])
        learned = [
            e for e in brain.step() if e.topic == "fact"
        ]  # announced the tick after the reply
        self.assertIn("about Nate", learned[0].content)

    def test_facts_about_an_unnamed_person_move_under_their_name(self):
        brain = make_brain()
        brain.hear("I created you")
        self.assertIn("person:unnamed", brain.knowledge.index.partitions())
        brain.hear("I'm Nate")
        parts = brain.knowledge.index.partitions()
        self.assertNotIn("person:unnamed", parts)
        self.assertEqual(
            sorted(facts_of(brain, "person:Nate")),
            ["The person created you.", "The person's name is Nate."],
        )

    def test_what_it_knows_reaches_the_reply_as_reliable(self):
        lm = RoutingLM(reply="My name is Number 3.")
        brain = make_brain()
        brain.hear("I'm Nate")
        brain.hear('Okay, your name is now "Number 3"')
        brain.language.lm = lm  # from here on, replies come from the fake model
        ticks = brain.hear("What's your name?")
        facts_event = next(e for _, es in ticks for e in es if e.topic == "facts")
        self.assertEqual(facts_event.data["about_self"], ["Your name is Number 3."])
        prompt = next(p for s, p in lm.prompts if "Now the person says" in p)
        self.assertIn("Your own name is Number 3.", prompt)
        self.assertIn(
            "The person you're talking with is Nate (not Number 3: that's you).", prompt
        )
        self.assertIn(
            "What you know about yourself (reliable):\n- Your name is Number 3.", prompt
        )
        self.assertIn(
            "What you know about Nate (reliable):\n- The person's name is Nate.", prompt
        )

    def test_facts_stay_out_of_episode_recall_and_pruning(self):
        brain = make_brain()
        index = brain.knowledge.index
        index.put_fact("self", "name", "Your name is Echo.")
        self.assertEqual(
            index.search(embedder().embed("Your name is Echo."), min_score=0.0), []
        )
        self.assertEqual(len(index), 0)
        index.prune(10.0)
        self.assertEqual(facts_of(brain, "self"), ["Your name is Echo."])

    def test_forget_everything_clears_the_partitions_too(self):
        brain = make_brain()
        brain.hear("I'm Nate")
        brain.forget_everything()
        self.assertEqual(brain.knowledge.index.partitions(), {})
        self.assertIsNone(brain.semantic.speaker)


class ModelDecidesPartitionsTests(unittest.TestCase):
    def test_it_sets_up_a_partition_for_someone_else_mentioned(self):
        lm = RoutingLM(
            facts={
                "My friend Sam": [
                    {
                        "about": "person",
                        "topic": "name",
                        "fact": "The person's name is Nate.",
                        "value": "Nate",
                    },
                    {"about": "Sam", "topic": "likes", "fact": "Sam likes chess."},
                ]
            }
        )
        brain = make_brain(lm=lm)
        brain.hear("I'm Nate. My friend Sam likes chess.")
        brain.hear("Hi")  # no facts in this one
        quiet(brain, 6)  # facts are worked out in quiet time
        self.assertEqual(facts_of(brain, "person:Sam"), ["Sam likes chess."])
        self.assertEqual(brain.semantic.speaker, "Nate")
        ticks = brain.hear("What does Sam enjoy?")
        known = next(e for _, es in ticks for e in es if e.topic == "facts").data
        self.assertEqual(known["others"], {"Sam": ["Sam likes chess."]})

    def test_waiting_exchanges_are_learned_before_sleep(self):
        lm = RoutingLM(
            facts={
                "call you Wren": [
                    {"about": "self", "topic": "name", "fact": "Your name is Wren."}
                ]
            }
        )
        brain = make_brain(lm=lm)
        brain.hear("I'll call you Wren")
        self.assertEqual(
            facts_of(brain, "self"), []
        )  # not yet: it hasn't had a quiet moment
        brain.sleep()
        self.assertEqual(facts_of(brain, "self"), ["Your name is Wren."])


class SpeakerIdentityTests(unittest.TestCase):
    """The bug: the brain named itself Nova, then filed "The person's name is Nova" from its
    own unprompted words and decided it was talking to Nova instead of Nate."""

    def nova_brain(self, facts=None):
        brain = make_brain(lm=RoutingLM(facts=facts or {}))
        brain.semantic.learn(heuristic_facts("I'm Nate", "Hi."), ("I'm Nate", "Hi."))
        brain.semantic.learn(
            [
                {
                    "about": "self",
                    "topic": "name",
                    "fact": "The brain's name is Nova.",
                    "value": "Nova",
                }
            ],
            (None, "My name would be Nova."),
        )
        return brain

    def test_self_facts_are_told_in_the_second_person(self):
        self.assertEqual(facts_of(self.nova_brain(), "self"), ["Your name is Nova."])
        from brain_project.services.memory.long_term.explicit.semantic import in_second_person

        self.assertEqual(in_second_person("My name is Nova."), "Your name is Nova.")
        self.assertEqual(
            in_second_person("I am curious about names."),
            "You are curious about names.",
        )
        self.assertEqual(in_second_person("Your name is Nova."), "Your name is Nova.")

    def test_its_own_unprompted_words_say_nothing_about_the_person(self):
        brain = self.nova_brain()
        said = "Nova, it's interesting how our conversation keeps circling back to your name."
        brain.semantic.learn(
            [
                {
                    "about": "person",
                    "topic": "name",
                    "fact": "The person's name is Nova.",
                    "value": "Nova",
                }
            ],
            (None, said),
        )
        self.assertEqual(brain.semantic.speaker, "Nate")
        self.assertNotIn("person:Nova", brain.knowledge.index.partitions())

    def test_the_brains_own_name_is_never_the_speakers(self):
        brain = self.nova_brain()
        brain.semantic.learn(
            [
                {
                    "about": "person",
                    "topic": "name",
                    "fact": "The person's name is Nova.",
                    "value": "Nova",
                }
            ],
            ("Nice to meet you Nova", "Great, it's nice to finally have a name."),
        )
        self.assertEqual(brain.semantic.speaker, "Nate")
        self.assertIsNone(brain.knowledge.index.partitions().get("person:Nova"))

    def test_only_an_introduction_changes_who_is_talking(self):
        brain = self.nova_brain()
        guess = [
            {
                "about": "person",
                "topic": "name",
                "fact": "The person's name is Ana.",
                "value": "Ana",
            }
        ]
        brain.semantic.learn(guess, ("Ana says hi", "Hello to Ana."))
        self.assertEqual(brain.semantic.speaker, "Nate")
        brain.semantic.learn(
            guess, ("Actually, I'm Ana, Nate's sister", "Oh, hello Ana.")
        )
        self.assertEqual(brain.semantic.speaker, "Ana")

    def test_the_speakers_name_is_never_the_brains(self):
        brain = self.nova_brain()
        brain.semantic.learn(
            [
                {
                    "about": "self",
                    "topic": "name",
                    "fact": "Your name remains as Nate.",
                    "value": "Nate",
                }
            ],
            ("Nice to meet you Nova", "I know for sure my name remains as Nate."),
        )
        self.assertEqual(facts_of(brain, "self"), ["Your name is Nova."])

    def test_a_former_name_still_counts_as_its_own(self):
        brain = self.nova_brain()
        brain.semantic.learn(
            heuristic_facts("Your name is now Wren.", "Okay."),
            ("Your name is now Wren.", "Okay."),
        )
        self.assertEqual(brain.semantic.partition_for("Nova"), "self")
        self.assertEqual(brain.semantic.own_name(), "Wren")

    def test_without_a_name_it_is_told_it_has_none(self):
        from brain_project.services.memory.long_term.explicit.semantic import facts_lines

        lines = facts_lines(
            {
                "speaker": "Nate",
                "own_name": None,
                "about_self": [],
                "person": [],
                "others": {},
            }
        )
        self.assertEqual(
            lines[:2],
            ["You don't have a name yet.", "The person you're talking with is Nate."],
        )

    def test_the_model_is_told_both_names_apart(self):
        brain = self.nova_brain()
        known = brain.semantic.known("What's your name?")
        self.assertEqual((known["own_name"], known["speaker"]), ("Nova", "Nate"))

    def test_a_remark_that_coincides_with_your_message_is_shown(self):
        import asyncio

        from test_export import FakePage

        from brain_project.app.chat import ChatApp
        from brain_project.core.events import Event

        app = ChatApp(FakePage(), make_brain())

        async def no_focus():
            pass

        async def fake_hear(text):
            remark = Event(
                "speech",
                "I was just thinking about names.",
                "language",
                data={"spontaneous": True},
            )
            reply = Event("speech", "Hello.", "language", data={"voice": "template"})
            return [(5, [remark]), (6, []), (7, [reply])]

        app.input.focus = no_focus
        app.life.hear = fake_hear
        app.build()
        app.input.value = "Hi"
        asyncio.run(app.send(None))
        kinds = [
            (e["kind"], e.get("spontaneous", False), e.get("speech")) for e in app.log
        ]
        self.assertIn(("brain", True, "I was just thinking about names."), kinds)
        self.assertIn(("brain", False, "Hello."), kinds)


@unittest.skipUnless(
    os.environ.get("BRAIN_STORES") == "docker",
    "set BRAIN_STORES=docker with `docker compose up -d` running",
)
class DockerPartitionTests(unittest.TestCase):
    def test_partitions_in_qdrant(self):
        stores = open_stores(
            f"test_{uuid.uuid4().hex[:8]}", mode="docker", embedder=embedder()
        )
        self.addCleanup(stores.clear)
        k = stores.knowledge
        k.add(["boss", "annoyed"], 1.0, "The boss is annoyed", "heard")
        k.put_fact("person:unnamed", "created you", "The person created you.", at=1.0)
        k.put_fact("self", "name", "Your name is Echo.", at=1.0)
        k.put_fact("self", "name", "Your name is Number 3.", at=2.0)
        self.assertEqual(k.move_partition("person:unnamed", "person:Nate"), 1)
        self.assertEqual(k.partitions(), {"self": 1, "person:Nate": 1})
        self.assertEqual([m.text for m in k.facts("self")], ["Your name is Number 3."])
        self.assertEqual(len(k), 1)
        self.assertEqual(
            [
                m.text
                for m in k.search(
                    embedder().embed("Your name is Number 3."), min_score=0.0
                )
            ],
            ["The boss is annoyed"],
        )


if __name__ == "__main__":
    unittest.main()
