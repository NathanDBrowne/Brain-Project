"""The service base class and the per-tick context every service sees."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ..core.events import Event
from ..core.neuromod import Neuromodulators
from ..models.lm import SlowThought


@dataclass
class Context:
    tick: int
    mods: Neuromodulators
    idle: bool  # nothing was broadcast last tick


class Service:
    name = "service"

    def tick(self, ctx: Context) -> Iterable[Event]:
        """Work done without any broadcast (unconscious, parallel)."""
        return ()

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        """React to whatever made it onto the bus."""
        return ()

    def pending(self) -> list[SlowThought]:
        """Language-model calls still in flight. The brain waits for them when they fall due."""
        return []

    def wake(self) -> None:
        """Called after sleep: forget the short-term sequence, keep what was learned."""

    def emit(
        self,
        topic: str,
        content: str,
        salience: float,
        vector: np.ndarray | None = None,
        **data,
    ) -> Event:
        return Event(topic, content, self.name, salience, data, vector)
