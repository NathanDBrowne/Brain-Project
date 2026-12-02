import json
import threading
import unittest
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
from support import embedder, make_brain, speech

from brain_project.core.events import Event
from brain_project.core.neuromod import Neuromodulators
from brain_project.models.lm import LocalLM, SlowThought, open_lm
from brain_project.services import Context, Valuation


class PerceptionTests(unittest.TestCase):
    def test_repeats_are_less_salient(self):
        brain = make_brain()
        brain.sense("a bird lands outside the window", 0.5)
        first = brain.step()[0].salience
        brain.sense("a bird lands outside the window", 0.5)
        second = brain.perception.tick(Context(brain.tick, brain.mods, False))[0]
        self.assertLess(second.salience, first * 0.6)
        self.assertLess(second.data["surprise"], 0.1)


class ValuationTests(unittest.TestCase):
    def setUp(self):
        self.v = Valuation(embedder())

    def read(self, text):
        return self.v.read(embedder().embed(text))

    def test_amygdala_generalises_beyond_its_seed_sentences(self):
        for text in ("The building is on fire", "The client hated the draft"):
            self.assertGreater(self.read(text)[0], 0.6, text)
        for text in ("Pizza for everyone!", "Nice work today, really"):
            self.assertGreater(self.read(text)[1], 0.6, text)
        for text in ("Let's schedule a call", "Sam walks in"):
            threat, reward = self.read(text)
            self.assertLess(max(threat, reward), 0.4, text)

    def test_critic_learns_that_a_cue_predicts_reward(self):
        e = embedder()
        cue, treat = e.embed("Sam walks in"), e.embed("Sam brings coffee")
        ctx = Context(0, Neuromodulators(), False)
        from brain_project.core.events import Event

        deltas = []
        for _ in range(8):
            self.v.wake()
            self.v.on_broadcast(
                Event("percept", "Sam walks in", "test", vector=cue), ctx
            )
            out = self.v.on_broadcast(
                Event(
                    "percept",
                    "Sam brings coffee",
                    "test",
                    vector=treat,
                    data={"reward": 0.8},
                ),
                ctx,
            )
            deltas.append(
                next((x.data["delta"] for x in out if x.topic == "surprise"), 0.0)
            )
        self.assertGreater(
            self.v.critic.value(cue), 0.3
        )  # the cue itself now promises reward
        self.assertLess(deltas[-1], deltas[0] * 0.75)  # the reward surprises less...
        self.v.wake()
        out = self.v.on_broadcast(
            Event("percept", "Sam walks in", "test", vector=cue), ctx
        )
        burst = [x.data["delta"] for x in out if x.topic == "surprise"]
        self.assertTrue(
            burst and burst[0] > 0.15
        )  # ...and dopamine now fires at the cue


class ExecutiveTests(unittest.TestCase):
    def test_starts_with_no_goals(self):
        self.assertIsNone(make_brain().executive.goal)

    def test_starts_with_sensible_stances(self):
        brain = make_brain()
        ex, mods, e = brain.executive, brain.mods, embedder()
        ex.consider("seek", "Sam brings coffee", e.embed("Sam brings coffee"), 0.8)
        on_goal = Event(
            "percept", "coffee", "test", vector=e.embed("Sam brings us coffee")
        )
        threat = Event(
            "feeling",
            "uneasy",
            "test",
            vector=e.embed("the boss is furious"),
            data={"threat": 0.9},
        )
        self.assertEqual(ex.policy.probs(ex.features(on_goal, mods)).argmax(), 1)  # use
        self.assertEqual(
            ex.policy.probs(ex.features(threat, mods)).argmax(), 0
        )  # pause

    def test_good_outcomes_reinforce_the_choice(self):
        ex = make_brain().executive
        x = np.array([0.0, 0.0, 0.5, 0.5, 1.0])
        before = ex.policy.probs(x)[2]
        for _ in range(5):
            ex.policy.learn(x, 2, ex.policy.probs(x), delta=0.8, lr=0.3)
        self.assertGreater(ex.policy.probs(x)[2], before)


class GoalsFromMemoryTests(unittest.TestCase):
    def test_a_threat_becomes_something_to_sort_out(self):
        brain = make_brain()
        brain.sense("The client hated the draft", 0.6)
        for _ in range(3):
            brain.step()
        goal = brain.executive.goal
        self.assertEqual(
            (goal.kind, goal.memory), ("resolve", "The client hated the draft")
        )

    def test_a_reward_becomes_something_to_seek(self):
        brain = make_brain()
        brain.sense("Sam brings coffee and says thanks", 0.6, reward=0.8)
        for _ in range(3):
            brain.step()
        goal = brain.executive.goal
        self.assertEqual(
            (goal.kind, goal.memory), ("seek", "Sam brings coffee and says thanks")
        )

    def test_goals_fade_without_reminders(self):
        brain = make_brain()
        brain.sense("The client hated the draft", 0.6)
        for _ in range(120):
            brain.step()
        self.assertIsNone(brain.executive.goal)

    def test_a_new_brain_recovers_goals_from_stored_memories(self):
        first = make_brain()
        first.sense("The client hated the draft", 0.6)
        for _ in range(4):
            first.step()
        first.sleep()
        later = make_brain(stores=first.stores)  # same memories, fresh mind
        self.assertIsNone(later.executive.goal)
        later.wake_up()
        self.assertEqual(later.executive.goal.memory, "The client hated the draft")


class FakeLM:
    """Answers every prompt with `answer`, or cycles through a list of answers."""

    def __init__(self, answer="Oh no, let's sort that out first.", fail=False):
        self.answers = answer if isinstance(answer, list) else [answer]
        self.answer, self.fail, self.prompts = self.answers[0], fail, []

    def describe(self):
        return "fake"

    def chat(self, system, prompt, max_tokens=90):
        self.prompts.append(prompt)
        if self.fail:
            raise TimeoutError()
        return self.answers[(len(self.prompts) - 1) % len(self.answers)]

    def think(self, system, prompt, ready_at, fallback, max_tokens=90):
        self.prompts.append(prompt)
        f = Future()
        answer = self.answers[(len(self.prompts) - 1) % len(self.answers)]
        f.set_exception(TimeoutError()) if self.fail else f.set_result(answer)
        return SlowThought(f, ready_at, fallback)


class LanguageModelTests(unittest.TestCase):
    def test_reply_comes_from_the_model_and_only_sees_the_bus(self):
        lm = FakeLM()
        brain = make_brain(lm=lm)
        ticks = brain.hear("The deadline moved up and the boss is annoyed")
        said = speech(ticks)[0]
        self.assertEqual(said.content, lm.answer)
        self.assertEqual(said.data["voice"], "lm")
        self.assertGreaterEqual(len(ticks), 5)  # listened 3 ticks, then thought for 2
        self.assertIn("a feeling: uneasy", lm.prompts[0])
        self.assertIn("your intention: deal with this right away", lm.prompts[0])

    def test_falls_back_to_template_when_the_model_fails(self):
        brain = make_brain(lm=FakeLM(fail=True))
        said = speech(brain.hear("Thanks for the coffee"))[0]
        self.assertEqual(said.data["voice"], "template")
        self.assertIn("nicer than I expected", said.content)

    def test_daydreams_recombine_memories(self):
        lm = FakeLM("Maybe Sam will bring coffee again.")
        brain = make_brain(lm=lm)
        brain.sense("Sam brings coffee and says thanks for the report", 0.6)
        events = [
            e for _ in range(14) for e in brain.step()
        ]  # quiet while engaged, then it wanders
        dreams = [e for e in events if e.topic == "daydream"]
        self.assertEqual(dreams[0].content, lm.answer)
        self.assertIn("Sam brings coffee", lm.prompts[-1])


class StubOllama(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"models": [{"name": "qwen2.5:1.5b"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(req)
        self._send(
            {"message": {"role": "assistant", "content": '  "Hello   there."  '}}
        )


class OllamaClientTests(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), StubOllama)
        self.server.requests = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def test_chat_request_and_cleanup(self):
        lm = LocalLM(self.url, "qwen2.5:1.5b")
        self.assertEqual(
            lm.chat("system text", "user text", max_tokens=20), "Hello there."
        )
        req = self.server.requests[0]
        self.assertEqual(req["model"], "qwen2.5:1.5b")
        self.assertFalse(req["stream"])
        self.assertEqual([m["role"] for m in req["messages"]], ["system", "user"])
        self.assertEqual(req["options"]["num_predict"], 20)

    def test_open_lm_checks_the_model_is_pulled(self):
        import os
        from unittest import mock

        with mock.patch.dict(
            os.environ, {"BRAIN_OLLAMA_URL": self.url, "BRAIN_LM_MODEL": "qwen2.5:1.5b"}
        ):
            self.assertIsInstance(open_lm("ollama"), LocalLM)
        with mock.patch.dict(
            os.environ, {"BRAIN_OLLAMA_URL": self.url, "BRAIN_LM_MODEL": "llama3.2:1b"}
        ):
            self.assertIsNone(open_lm("auto"))
            with self.assertRaises(RuntimeError):
                open_lm("ollama")


if __name__ == "__main__":
    unittest.main()
