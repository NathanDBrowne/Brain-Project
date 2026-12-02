from __future__ import annotations

import time
from collections.abc import Iterable

from .....core.events import Event
from .....stores import Episode, EpisodicLog
from ....base import Context, Service
from ....speech import source_of


class EpisodicMemory(Service):
    """Hippocampus: an append-only log of everything that was broadcast (a Redis Stream)."""

    name = "episodic"

    def __init__(self, log: EpisodicLog) -> None:
        self.log = log

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        self.log.append(
            Episode(
                ctx.tick,
                event.topic,
                event.content,
                tuple(event.concepts),
                event.salience,
                source_of(event),
                at=time.time(),
            )
        )
        return []
