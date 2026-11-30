"""The one message type every service publishes and subscribes to."""

from dataclasses import dataclass, field
from itertools import count

_ids = count(1)


@dataclass(frozen=True, eq=False)
class Event:
    topic: str  # percept, feeling, surprise, plan, inner_speech, recall, daydream
    content: str  # human-readable description
    source: str  # name of the service that published it
    salience: float = 0.5  # the publisher's own bid for attention, 0..1
    data: dict = field(default_factory=dict)  # e.g. {"concepts": [...], "reward": 0.8}
    id: int = field(default_factory=lambda: next(_ids))

    @property
    def concepts(self) -> list[str]:
        return list(self.data.get("concepts", ()))
