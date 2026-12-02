from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ...core.events import Event
from ...stores import ConceptIndex
from ..base import Context, Service
from ..speech import speech_act


class KnowledgeStore(Service):
    """Temporal cortex: past experiences in a vector database, recalled by meaning."""

    name = "knowledge"

    def __init__(self, index: ConceptIndex) -> None:
        self.index = index

    def learn(
        self,
        cs: Iterable[str],
        weight: float,
        text: str,
        source: str = "",
        reply: str = "",
        at: float = 0.0,
    ) -> None:
        self.index.add(cs, weight, text, source, reply, at)

    def prune(self, min_weight: float) -> int:
        return self.index.prune(min_weight)

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        if event.topic != "percept" or event.vector is None:
            return []
        hits = [
            m
            for m in self.index.search(event.vector, limit=10)
            if m.text != event.content
        ]
        if not hits:
            return []
        ranked = sorted(hits, key=self.rank, reverse=True)[: self.TOP]
        best = ranked[0]
        in_order = sorted(
            ranked, key=lambda m: m.at
        )  # oldest first: later memories replace earlier ones
        more = f" (and {len(ranked) - 1} more)" if len(ranked) > 1 else ""
        return [
            self.emit(
                "recall",
                f'reminds me of "{best.text}"{more}',
                0.3 + 0.3 * best.score,
                vector=self.index.embedder.embed(best.text),
                concepts=best.concepts,
                memory=best.text,
                source=best.source,
                reply=best.reply,
                similarity=round(best.score, 2),
                memories=[
                    {"text": m.text, "source": m.source, "reply": m.reply, "at": m.at}
                    for m in in_order
                ],
            )
        ]

    TOP = 3  # memories brought back per recall

    @staticmethod
    def rank(m) -> float:
        """Mostly how similar it is. Weight only breaks near-ties, and a question,
        which carries no information of its own, counts for less than a statement."""
        informative = 0.85 if speech_act(m.text) == "question" else 1.0
        return m.score * (1 + 0.05 * float(np.log1p(m.weight))) * informative
