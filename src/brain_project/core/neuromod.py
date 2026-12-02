"""Neuromodulators: settings broadcast to every service at once (hot-reloaded config)."""

from dataclasses import dataclass

LEVELS = ("dopamine", "noradrenaline", "serotonin")


def clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


@dataclass
class Neuromodulators:
    dopamine: float = 0.5  # learning rate: how hard surprises rewrite expectations
    noradrenaline: float = 0.5  # alertness: lowers the bar for getting onto the bus
    serotonin: float = 0.5  # patience: how long ignored events keep waiting
    # When True, the brain can't change the levels; set() still can.
    frozen: bool = False

    def __setattr__(self, name: str, value) -> None:
        if name in LEVELS and getattr(self, "frozen", False):
            return  # self-modulation is switched off; the level stays put
        object.__setattr__(self, name, value)

    def set(self, name: str, value: float) -> None:
        """Set a level from outside the brain (the chat's sliders). Works even when frozen."""
        if name not in LEVELS:
            raise ValueError(f"unknown neuromodulator {name!r}")
        object.__setattr__(self, name, clamp(float(value)))

    def relax(self, rate: float = 0.15) -> None:
        """Drift every level back toward baseline (0.5) each tick."""
        for name in LEVELS:
            level = getattr(self, name)
            setattr(self, name, level + (0.5 - level) * rate)

    def __str__(self) -> str:
        lock = " (frozen)" if self.frozen else ""
        return f"DA {self.dopamine:.2f} NA {self.noradrenaline:.2f} 5HT {self.serotonin:.2f}{lock}"
