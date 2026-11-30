"""Wires the services to the bus and runs the tick loop."""

from collections.abc import Iterable

from .events import Event
from .neuromod import Neuromodulators
from .services import (Context, EpisodicMemory, Executive, KnowledgeStore, Language,
                       Perception, SelfModel, SleepJobs, Valuation)
from .stores import Stores, open_stores
from .workspace import GlobalWorkspace


class Brain:
    def __init__(self, goals: Iterable[str] = ("finish the quarterly report",),
                 stores: Stores | None = None, name: str = "default") -> None:
        """`stores` defaults to Redis and Qdrant when they're running, else in-process ones."""
        self.stores = stores or open_stores(name)
        self.mods = Neuromodulators()
        self.workspace = GlobalWorkspace(self.mods)

        self.perception = Perception()
        self.executive = Executive(goals)
        self.language = Language()
        self.self_model = SelfModel()
        self.episodic = EpisodicMemory(self.stores.episodic)
        self.knowledge = KnowledgeStore(self.stores.knowledge)
        self.valuation = Valuation()
        self.sleep_jobs = SleepJobs(self.episodic, self.knowledge)

        self.services = [self.perception, self.executive, self.language, self.self_model,
                         self.episodic, self.knowledge, self.valuation]
        self.workspace.appraisers = [self.valuation, self.executive]
        self.tick = 0
        self._last: list[Event] = []

    def sense(self, text: str, intensity: float = 0.5, reward: float = 0.0) -> None:
        """The body gateway: the only way the outside world gets in."""
        self.perception.sense(text, intensity, reward)

    def step(self) -> list[Event]:
        """One tick: unconscious work, then the gate, then broadcast to everyone."""
        ctx = Context(self.tick, self.mods, idle=not self._last)
        for service in self.services:
            self.workspace.submit(service.tick(ctx))
        broadcast = self.workspace.gate()
        for event in broadcast:
            for service in self.services:
                self.workspace.submit(service.on_broadcast(event, ctx))
        self.mods.relax()
        self._last = broadcast
        self.tick += 1
        return broadcast

    def sleep(self) -> str:
        self._last = []
        self.workspace.pending.clear()
        return self.sleep_jobs.run(self.mods)
