from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ...core.events import Event
from ...core.neuromod import clamp
from ...models.embedding import Embedder
from ...models.learning import (
    LinearCritic,
    SoftmaxClassifier,
)
from ...models.seeds import NEUTRAL, REWARD, THREAT
from ..base import Context, Service
from ..speech import source_of


class Valuation(Service):
    """Amygdala, OFC and striatum: how good or bad is this, and was it expected?

    The amygdala is a 3-way classifier (neutral, threat, reward) trained on
    seed sentences at start-up. The critic learns how much reward each
    situation predicts. Its temporal-difference error is the dopamine signal,
    and a big error conditions the amygdala on whatever came just before it.

    Remembering also stirs feelings: a recalled or replayed memory is read by
    the amygdala too, more weakly than a real percept, and doesn't train the critic.
    """

    name = "valuation"
    NEUTRAL, THREAT, REWARD = 0, 1, 2

    def __init__(self, embedder: Embedder, gamma: float = 0.9) -> None:
        self.embedder = embedder
        self.gamma = gamma
        self.amygdala = SoftmaxClassifier(3, embedder.dim)
        self.amygdala.fit(
            embedder.embed_many(NEUTRAL + THREAT + REWARD),
            [0] * len(NEUTRAL) + [1] * len(THREAT) + [2] * len(REWARD),
        )
        self.critic = LinearCritic(embedder.dim, center=self.amygdala.center)
        self._prev: np.ndarray | None = None

    def read(self, v: np.ndarray) -> tuple[float, float]:
        """(threat, reward) probabilities from the amygdala."""
        p = self.amygdala.predict(v)
        return float(p[self.THREAT]), float(p[self.REWARD])

    def appraise(self, event: Event) -> float:  # consulted by the attention gate
        if event.vector is None or event.topic not in ("percept", "daydream", "recall"):
            return 0.0
        threat, reward = self.read(event.vector)
        scale = 1.0 if event.topic == "percept" else 0.5
        return scale * (0.6 * threat + 0.25 * reward)

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        if event.vector is None:
            return []
        if event.topic in ("daydream", "recall"):
            return self._remember(event, ctx)
        if event.topic != "percept":
            return []
        v = event.vector
        threat, pleasant = self.read(v)
        out = []
        if threat > 0.5:
            ctx.mods.noradrenaline = clamp(ctx.mods.noradrenaline + 0.25 * threat)
            ctx.mods.serotonin = clamp(ctx.mods.serotonin - 0.15 * threat)
            out.append(
                self.emit(
                    "feeling",
                    f"uneasy about: {event.content}",
                    0.3 + 0.4 * threat,
                    vector=v,
                    concepts=event.concepts,
                    threat=round(threat, 2),
                    memory=event.content,
                    source=source_of(event),
                    about=event.id,
                )
            )

        # Primary reward comes from the body when it says so, otherwise from
        # what the amygdala reads as rewarding (thanks, food, praise).
        reward = event.data.get("reward") or (0.8 * pleasant if pleasant > 0.5 else 0.0)
        # TD error: what happened, plus what this situation now promises, minus what the last one promised.
        before = self.critic.value(self._prev) if self._prev is not None else 0.0
        delta = reward + self.gamma * self.critic.value(v) - before
        if self._prev is not None:
            self.critic.learn(self._prev, delta, lr=0.05 + 0.3 * ctx.mods.dopamine)
            if (
                abs(delta) > 0.3
            ):  # conditioning: what came just before a big surprise now matters
                label = self.REWARD if delta > 0 else self.THREAT
                self.amygdala.partial_fit(self._prev, label, lr=0.3 * abs(delta))
        self._prev = v

        if abs(delta) > 0.15:
            ctx.mods.dopamine = clamp(0.5 + delta / 2)
            verdict = "better" if delta > 0 else "worse"
            out.append(
                self.emit(
                    "surprise",
                    f"{verdict} than expected (RPE {delta:+.2f})",
                    0.3 + abs(delta) / 2,
                    vector=v,
                    concepts=event.concepts,
                    delta=round(delta, 3),
                    memory=event.content,
                    source=source_of(event),
                    about=event.id,
                )
            )
        return out

    def _remember(self, event: Event, ctx: Context) -> list[Event]:
        memory, source = event.data.get("memory"), event.data.get("source", "")
        if not memory:
            return []
        threat, pleasant = self.read(event.vector)
        if threat > 0.5:
            ctx.mods.noradrenaline = clamp(ctx.mods.noradrenaline + 0.1 * threat)
            return [
                self.emit(
                    "feeling",
                    f"uneasy remembering: {memory}",
                    0.2 + 0.3 * threat,
                    vector=event.vector,
                    concepts=event.concepts,
                    threat=round(threat, 2),
                    memory=memory,
                    source=source,
                    remembered=True,
                    about=event.id,
                )
            ]
        if pleasant > 0.5:
            return [
                self.emit(
                    "feeling",
                    f"glad remembering: {memory}",
                    0.2 + 0.3 * pleasant,
                    vector=event.vector,
                    concepts=event.concepts,
                    pleasure=round(pleasant, 2),
                    memory=memory,
                    source=source,
                    remembered=True,
                    about=event.id,
                )
            ]
        return []

    def wake(self) -> None:
        self._prev = None
