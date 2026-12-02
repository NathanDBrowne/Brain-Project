import asyncio
import unittest

from support import make_brain, speech
from test_export import FakePage
from test_models import FakeLM

from brain_project.app.life import ANSWERING, ASLEEP, AWAKE, Life


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def make_life(lm=None, sleep_after=10.0):
    clock = FakeClock()
    changes = []
    life = Life(
        make_brain(lm=lm),
        tick_seconds=0,
        sleep_after=sleep_after,
        clock=clock,
        on_change=lambda kind, payload: changes.append((kind, payload)),
    )
    return life, clock, changes


def beats(life, n):
    for _ in range(n):
        asyncio.run(life.beat())


class LifeTests(unittest.TestCase):
    def test_answers_and_reports_its_state(self):
        life, _clock, changes = make_life()
        ticks = asyncio.run(life.hear("The client hated the draft"))
        self.assertTrue(speech(ticks))
        self.assertEqual([p for k, p in changes if k == "state"], [ANSWERING, AWAKE])
        self.assertEqual(life.state, AWAKE)

    def test_mind_wanders_between_messages(self):
        life, clock, changes = make_life()
        asyncio.run(life.hear("The client hated the draft"))
        clock.now += 2
        beats(life, 6)
        thoughts = [
            e for k, (t, es) in [c for c in changes if c[0] == "thoughts"] for e in es
        ]
        self.assertIn("daydream", [e.topic for e in thoughts])
        self.assertEqual(life.state, AWAKE)

    def test_keeps_working_on_an_open_question_in_quiet_time(self):
        lm = FakeLM(["Maybe Wren.", "Or Juniper.", "Perhaps Sol."])
        life, _clock, _changes = make_life(lm=lm)
        asyncio.run(life.hear("Shall we come up with a name for you?"))
        before = len(life.brain.deliberation.ideas)
        beats(life, 4)
        self.assertGreater(len(life.brain.deliberation.ideas), before)

    def test_falls_asleep_after_a_quiet_spell_then_stops_ticking(self):
        life, clock, changes = make_life(sleep_after=10)
        asyncio.run(life.hear("The client hated the draft"))
        clock.now += 9.9
        beats(life, 1)
        self.assertEqual(life.state, AWAKE)
        clock.now += 0.2
        beats(life, 1)
        self.assertEqual(life.state, ASLEEP)
        self.assertEqual(life.brain.episodic.log.all(), [])  # the day was consolidated
        tick = life.brain.tick
        beats(life, 5)
        self.assertEqual(life.brain.tick, tick)  # asleep: no wandering
        self.assertEqual(sum(1 for k, _ in changes if k == "slept"), 1)

    def test_a_message_wakes_it(self):
        life, clock, changes = make_life(sleep_after=10)
        clock.now += 11
        beats(life, 1)
        self.assertEqual(life.state, ASLEEP)
        ticks = asyncio.run(life.hear("Hello"))
        self.assertTrue(speech(ticks))
        self.assertIn(("woke", None), changes)
        self.assertEqual(life.state, AWAKE)

    def test_a_background_beat_never_overlaps_an_answer(self):
        life, _clock, _changes = make_life()
        life._lock.acquire()  # as if it were in the middle of answering
        try:
            tick = life.brain.tick
            beats(life, 3)
            self.assertEqual(life.brain.tick, tick)
        finally:
            life._lock.release()

    def test_run_loop_ticks_on_its_own_and_stops(self):
        life, _clock, _changes = make_life()

        async def scenario():
            task = asyncio.create_task(life.run())
            await asyncio.sleep(0.2)
            life.stop()
            await task

        start = life.brain.tick
        asyncio.run(scenario())
        self.assertGreater(life.brain.tick, start)


class InnerLifePaneTests(unittest.TestCase):
    def test_pane_shows_thoughts_sleep_and_waking(self):
        from brain_project.app.chat import ChatApp

        clock = FakeClock()
        brain = make_brain()
        app = ChatApp(
            FakePage(),
            brain,
            life=Life(brain, tick_seconds=0, sleep_after=10, clock=clock),
        )

        async def no_focus():
            pass

        app.input.focus = no_focus
        app.build()
        app.input.value = "The client hated the draft"
        asyncio.run(app.send(None))
        clock.now += 2
        beats(app.life, 6)
        clock.now += 20
        beats(app.life, 1)
        self.assertEqual(app.state_text.value, "Asleep · a message will wake it")
        app.input.value = "Hello"
        asyncio.run(app.send(None))
        texts = [c.controls[1].value for c in app.inner.controls]
        self.assertTrue(any(t.startswith("Fell asleep") for t in texts))
        self.assertIn("Woke up to answer you.", texts)
        self.assertEqual(app.state_text.value, "Awake · its mind is free")
        kinds = [entry["kind"] for entry in app.log]
        self.assertIn("thoughts", kinds)
        self.assertTrue(
            any("It fell asleep" in entry.get("text", "") for entry in app.log)
        )


if __name__ == "__main__":
    unittest.main()
