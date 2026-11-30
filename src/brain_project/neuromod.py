"""Neuromodulators: settings broadcast to every service at once (hot-reloaded config)."""

from dataclasses import dataclass


def clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


@dataclass
class Neuromodulators:
    dopamine: float = 0.5  # learning rate: how hard surprises rewrite expectations
    noradrenaline: float = 0.5  # alertness: lowers the bar for getting onto the bus
    serotonin: float = 0.5  # patience: how long ignored events keep waiting

    def relax(self, rate: float = 0.15) -> None:
        """Drift every level back toward baseline (0.5) each tick."""
        for name in ("dopamine", "noradrenaline", "serotonin"):
            level = getattr(self, name)
            setattr(self, name, level + (0.5 - level) * rate)

    def __str__(self) -> str:
        return f"DA {self.dopamine:.2f} NA {self.noradrenaline:.2f} 5HT {self.serotonin:.2f}"
