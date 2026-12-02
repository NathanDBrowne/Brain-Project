from __future__ import annotations

from collections import deque
from collections.abc import Iterable

import numpy as np

from ...core.events import Event
from ...models.embedding import Embedder, cosine, ramp
from ...models.learning import (
    SequencePredictor,
)
from ..base import Context, Service
from ..speech import concepts


class Perception(Service):
    """Association cortex: embeds raw input and reports how unexpected it was.

    Two things set the expectation: what it has perceived recently
    (familiarity) and a small predictor of the next input from the last one.
    Salience follows the prediction error, so repeats fade by themselves.
    """

    name = "perception"

    def __init__(self, embedder: Embedder, memory: int = 64) -> None:
        self.embedder = embedder
        self.inbox: list[tuple[str, float, float, str]] = []
        self.recent: deque[np.ndarray] = deque(maxlen=memory)
        self.predictor = SequencePredictor(embedder.dim)
        self._last: np.ndarray | None = None

    def sense(
        self,
        text: str,
        intensity: float = 0.5,
        reward: float = 0.0,
        modality: str = "sight",
    ) -> None:
        """Called by the body gateway, the one system outside the mind."""
        self.inbox.append((text, intensity, reward, modality))

    def surprise(self, v: np.ndarray) -> float:
        expectations = list(self.recent)
        if self._last is not None:
            guess = self.predictor.predict(self._last)
            if (norm := float(np.linalg.norm(guess))) > 1e-6:
                expectations.append(guess / norm)
        if not expectations:
            return 1.0
        best = max(cosine(v, e) for e in expectations)
        return 1.0 - ramp(best, *self.embedder.familiar)

    def tick(self, ctx: Context) -> Iterable[Event]:
        out = []
        for text, intensity, reward, modality in self.inbox:
            v = self.embedder.embed(text)
            surprise = self.surprise(v)
            alertness = 0.8 + 0.4 * ctx.mods.noradrenaline
            if self._last is not None:
                self.predictor.learn(self._last, v, lr=0.1 * (0.5 + ctx.mods.dopamine))
            self._last = v
            self.recent.append(v)
            salience = intensity * (0.4 + 0.6 * surprise) * alertness
            if modality == "speech":
                # Being spoken to captures attention however familiar the words are
                # (the cocktail-party effect), so speech never falls under the gate.
                salience = max(salience, 0.5)
            out.append(
                self.emit(
                    "percept",
                    text,
                    salience,
                    vector=v,
                    concepts=concepts(text),
                    reward=reward,
                    modality=modality,
                    surprise=round(surprise, 2),
                )
            )
        self.inbox.clear()
        return out

    def wake(self) -> None:
        self._last = None
