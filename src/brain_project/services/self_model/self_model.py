from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ...core.events import Event
from ...models.embedding import Embedder, cosine, ramp
from ...models.lm import LocalLM, SlowThought, first_sentences
from ...stores import ConceptIndex, EpisodicLog
from ..base import Context, Service
from ..speech import attributed

SELF_SYSTEM = (
    'You are the daydreaming part of a small artificial brain. "You" means the brain and "a '
    'person" means someone who talked to it. Given one or two memories, write one short '
    'sentence, in the first person ("I"), of what the brain imagines could happen next or '
    "wonders about. Use only people, things and events that appear in the memories: no new "
    "places, objects, faces or names, and no story about anyone else."
)


class SelfModel(Service):
    """Default mode network: a sense of self, and simulation when nothing is going on.

    It keeps a running "self" vector from what is addressed to the brain and
    how it feels, and boosts events that resemble it. When the bus goes quiet
    it replays the strongest memories: recent ones from the episodic log and
    consolidated ones from the knowledge store. The small language model
    recombines them into an imagined next step. A replay carries the memory's
    vector, so Valuation can feel it again and Executive can form goals from it.
    """

    name = "self_model"

    def __init__(
        self,
        embedder: Embedder,
        log: EpisodicLog,
        knowledge: ConceptIndex | None = None,
        lm: LocalLM | None = None,
        think_ticks: int = 2,
    ) -> None:
        self.embedder = embedder
        self.log = log
        self.knowledge = knowledge
        self.lm = lm
        self.think_ticks = think_ticks
        self.self_vector: np.ndarray | None = None
        self._replayed: set[str] = set()
        self._thought: SlowThought | None = None
        self._thought_memory: tuple[str, str] | None = None  # (text, source)
        self._engaged_until = -1  # no daydreaming before this tick
        self._last_daydream = -(10**9)

    def appraise(self, event: Event) -> float:  # consulted by the attention gate
        if event.vector is None or self.self_vector is None or event.topic != "percept":
            return 0.0
        return 0.1 * ramp(
            cosine(event.vector, self.self_vector), *self.embedder.relevant
        )

    ENGAGED_TICKS = 8  # about one conversation turn: listening, then answering

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        if event.topic == "percept":
            # Attention turns outward: the default mode network goes quiet, and a
            # half-finished daydream is dropped (its memory can come back later).
            self._engaged_until = ctx.tick + self.ENGAGED_TICKS
            if self._thought_memory:
                self._replayed.discard(self._thought_memory[0])
            self._thought = self._thought_memory = None
        addressed = event.topic == "percept" and event.data.get("modality") == "speech"
        if (addressed or event.topic == "feeling") and event.vector is not None:
            v = (
                event.vector
                if self.self_vector is None
                else 0.9 * self.self_vector + 0.1 * event.vector
            )
            self.self_vector = v / np.linalg.norm(v)
        return []

    def memories(self) -> list[tuple[float, str, str]]:
        """(strength, text, source) for everything it could replay, strongest first."""
        found: dict[str, tuple[float, str]] = {}
        for ep in self.log.all():
            if ep.topic in ("percept", "speech"):
                strength = max(found.get(ep.content, (0.0, ""))[0], ep.salience)
                found[ep.content] = (strength, ep.source)
        if self.knowledge is not None:
            for m in self.knowledge.strongest(20):
                strength, source = found.get(m.text, (0.0, m.source))
                found[m.text] = (
                    max(strength, min(1.0, m.weight / 2)),
                    source or m.source,
                )
        return sorted(
            (
                (st, t, src)
                for t, (st, src) in found.items()
                if t and t not in self._replayed
            ),
            reverse=True,
        )

    DAYDREAM_EVERY = 8  # ticks between replays

    def daydream(self, text: str, memory: str, source: str, voice: str) -> Event:
        return self.emit(
            "daydream",
            text,
            0.4,
            vector=self.embedder.embed(memory),
            memory=memory,
            source=source,
            voice=voice,
        )

    def tick(self, ctx: Context) -> Iterable[Event]:
        if self._thought:
            if not self._thought.ready(ctx.tick):
                return []
            (text, voice), (memory, source) = self._thought.text(), self._thought_memory
            text = first_sentences(text, 1) if voice == "lm" else text
            self._thought = self._thought_memory = None
            return [self.daydream(text, memory, source, voice)]
        if not ctx.idle or ctx.tick < self._engaged_until:
            return []
        if ctx.tick - self._last_daydream < self.DAYDREAM_EVERY:
            return []  # one replay at a time, with room in between
        picked = [(text, source) for _, text, source in self.memories()[:2]]
        if not picked:
            return []
        self._last_daydream = ctx.tick
        memory, source = picked[0]
        self._replayed.add(memory)
        if self.lm is None:
            return [self.daydream(f"replaying: {memory}", memory, source, "template")]
        prompt = (
            "Memories:\n"
            + "\n".join(f"- {attributed(t, src)}" for t, src in picked)
            + "\n\nImagine:"
        )
        self._thought = self.lm.think(
            SELF_SYSTEM,
            prompt,
            ready_at=ctx.tick + self.think_ticks,
            fallback=f"replaying: {memory}",
            max_tokens=60,
        )
        self._thought_memory = (memory, source)
        return []

    def pending(self) -> list[SlowThought]:
        return [self._thought] if self._thought else []

    def disengage(self) -> None:
        """Attention is released (resting, waking up): the mind is free to wander."""
        self._engaged_until = -1

    def wake(self) -> None:
        self._replayed.clear()  # a new day: old memories can come back
        # A half-finished daydream doesn't survive sleep
        self._thought = self._thought_memory = None
        self._engaged_until = -1
