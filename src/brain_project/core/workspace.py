"""The global workspace bus and its attention gate.

Services submit candidate events. Each tick the gate scores them, and at most
`capacity` (about four) clear the threshold and get broadcast to every service.
Everything else waits a few ticks, then fades. Being broadcast is this model's
stand-in for being conscious.
"""

from collections.abc import Iterable
from dataclasses import replace
from typing import Protocol

from .events import Event
from .neuromod import Neuromodulators


class Appraiser(Protocol):
    def appraise(self, event: Event) -> float: ...


class GlobalWorkspace:
    def __init__(self, mods: Neuromodulators, capacity: int = 4):
        self.mods = mods
        self.capacity = capacity
        self.appraisers: list[
            Appraiser
        ] = []  # the salience network: valuation, executive
        self.pending: list[Event] = []
        self._waited: dict[int, int] = {}

    def submit(self, events: Iterable[Event]) -> None:
        for event in events:
            self.pending.append(event)
            self._waited.setdefault(event.id, 0)

    def threshold(self) -> float:
        # More noradrenaline means more alert, so weaker signals get through.
        return 0.3 - 0.2 * (self.mods.noradrenaline - 0.5)

    def patience(self) -> int:
        # More serotonin means ignored events wait longer before fading.
        return 1 + round(self.mods.serotonin * 4)

    def score(self, event: Event) -> float:
        return event.salience + sum(a.appraise(event) for a in self.appraisers)

    def gate(self) -> list[Event]:
        """Pick what gets broadcast this tick. The rest wait or fade."""
        scored = sorted(
            ((self.score(e), e) for e in self.pending), key=lambda p: p[0], reverse=True
        )
        chosen: list[Event] = []
        waiting: list[Event] = []
        for score, event in scored:
            if len(chosen) < self.capacity and score >= self.threshold():
                chosen.append(replace(event, salience=round(score, 2)))
                self._waited.pop(event.id, None)
                continue
            self._waited[event.id] += 1
            if self._waited[event.id] < self.patience():
                waiting.append(event)
            else:
                self._waited.pop(event.id)
        self.pending = waiting
        return chosen
