import unittest

from support import make_brain

from brain_project.core.neuromod import Neuromodulators


class NeuromodulatorTests(unittest.TestCase):
    def test_relaxes_toward_baseline_when_not_frozen(self):
        mods = Neuromodulators(noradrenaline=0.9)
        mods.relax()
        self.assertLess(mods.noradrenaline, 0.9)

    def test_frozen_levels_ignore_the_brain(self):
        mods = Neuromodulators(dopamine=0.8)
        mods.frozen = True
        mods.relax()
        mods.dopamine = 0.1
        self.assertEqual(mods.dopamine, 0.8)

    def test_manual_set_works_frozen_or_not_and_clamps(self):
        mods = Neuromodulators()
        mods.set("serotonin", 0.2)
        mods.frozen = True
        mods.set("noradrenaline", 1.7)
        self.assertEqual((mods.serotonin, mods.noradrenaline), (0.2, 1.0))
        with self.assertRaises(ValueError):
            mods.set("frozen", 1)

    def test_unfreezing_lets_the_brain_modulate_again(self):
        mods = Neuromodulators(frozen=True)
        mods.frozen = False
        mods.dopamine = 0.9
        self.assertEqual(mods.dopamine, 0.9)


class FrozenBrainTests(unittest.TestCase):
    def test_a_threat_cant_raise_alertness_while_frozen(self):
        brain = make_brain()
        brain.mods.set("noradrenaline", 0.3)
        brain.mods.frozen = True
        brain.sense("The building is on fire", 0.7)
        for _ in range(4):
            brain.step()
        self.assertEqual(brain.mods.noradrenaline, 0.3)

    def test_manual_alertness_changes_what_gets_through(self):
        def broadcast_count(level):
            brain = make_brain()
            brain.mods.set("noradrenaline", level)
            brain.mods.frozen = True
            brain.sense("a leaf moves slightly", 0.25)
            return len(brain.step())

        self.assertEqual(broadcast_count(0.0), 0)
        self.assertEqual(broadcast_count(1.0), 1)


if __name__ == "__main__":
    unittest.main()
