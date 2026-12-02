"""Wires the services to the bus and runs the tick loop."""

from __future__ import annotations

from typing import Literal

from .core.events import Event
from .core.neuromod import Neuromodulators
from .core.workspace import GlobalWorkspace
from .models.embedding import Embedder, default_embedder
from .models.lm import LocalLM, open_lm
from .services import (
    Context,
    Deliberation,
    EpisodicMemory,
    Executive,
    KnowledgeStore,
    Language,
    Perception,
    SelfModel,
    SemanticMemory,
    SleepJobs,
    Valuation,
)
from .stores import Stores, open_stores


class Brain:
    def __init__(
        self,
        stores: Stores | None = None,
        name: str = "default",
        embedder: Embedder | None = None,
        lm: LocalLM | None | Literal["auto"] = "auto",
        lm_timeout: float = 60.0,
    ) -> None:
        """The brain starts with no goals and no context. Everything it thinks about
        comes from what it perceives and remembers.

        Defaults: the shared embedder; Redis and Qdrant if running, else in-process
        stores; the Ollama model if it's running and pulled, else templated speech."""
        self.embedder = embedder or default_embedder()
        self.stores = stores or open_stores(name, embedder=self.embedder)
        self.lm = open_lm() if lm == "auto" else lm
        self.lm_timeout = lm_timeout
        self.mods = Neuromodulators()
        self.workspace = GlobalWorkspace(self.mods)

        self.perception = Perception(self.embedder)
        self.executive = Executive(self.embedder)
        self.deliberation = Deliberation(self.embedder, self.lm)
        self.semantic = SemanticMemory(self.stores.knowledge, self.lm)
        self.language = Language(self.lm)
        self.self_model = SelfModel(
            self.embedder, self.stores.episodic, self.stores.knowledge, self.lm
        )
        self.episodic = EpisodicMemory(self.stores.episodic)
        self.knowledge = KnowledgeStore(self.stores.knowledge)
        self.valuation = Valuation(self.embedder)
        self.sleep_jobs = SleepJobs(self.episodic, self.knowledge)

        self.services = [
            self.perception,
            self.executive,
            self.deliberation,
            self.language,
            self.self_model,
            self.episodic,
            self.knowledge,
            self.semantic,
            self.valuation,
        ]
        self.workspace.appraisers = [self.valuation, self.executive, self.self_model]
        self.tick = 0
        self._last: list[Event] = []

    def describe(self) -> str:
        voice = (
            self.lm.describe() if self.lm else "no language model (templated speech)"
        )
        return f"Embeddings: {self.embedder.name}. Language: {voice}. Memory: {self.stores.where}."

    def sense(self, text: str, intensity: float = 0.5, reward: float = 0.0) -> None:
        """The body gateway: the only way the outside world gets in."""
        self.perception.sense(text, intensity, reward)

    def hear(self, text: str, max_ticks: int = 10) -> list[tuple[int, list[Event]]]:
        """Someone speaks to the brain. Runs ticks until it answers out loud.

        Returns what was broadcast on each tick, as (tick, events). The answer
        is the event with topic "speech"; it's missing if the words never made
        it onto the bus or nothing came of them within max_ticks.
        """
        self.perception.sense(text, intensity=0.7, modality="speech")
        ticks = []
        for _ in range(max_ticks):
            events = self.step()
            ticks.append((self.tick - 1, events))
            if any(
                e.topic == "speech" and not e.data.get("spontaneous") for e in events
            ):
                break
        return ticks

    def step(self) -> list[Event]:
        """One tick: due slow thoughts land, unconscious work, the gate, then broadcast."""
        for service in self.services:
            for thought in service.pending():
                if thought.ready_at <= self.tick:
                    thought.wait(self.lm_timeout)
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

    def wake_up(self, ticks: int = 6) -> list[tuple[int, list[Event]]]:
        """Let the mind wander for a few ticks with no input.

        Self-model replays the strongest memories, Valuation feels them again,
        and Executive forms goals from them. A brain with existing memories
        uses this to pick up where it left off.
        """
        self._last = []
        self.release_attention()
        return [(self.tick, self.step()) for _ in range(ticks)]

    def release_attention(self) -> None:
        """Nothing to attend to outside: the default mode network and open problems take over."""
        self.self_model.disengage()
        self.deliberation.disengage()

    def forget_everything(self) -> None:
        """Erase all memory and everything learned; keep only what it's born with.

        Clears the episodic log and the knowledge store (this brain's namespace
        only), then rebuilds every service. The amygdala is retrained from its
        seed sentences, and the critic, policy, predictor, goals, self vector,
        working memory and neuromodulators (unfrozen, at baseline) start fresh.
        The embedder, stores and language model connections are kept.
        """
        self.stores.clear()
        self.__init__(
            stores=self.stores,
            embedder=self.embedder,
            lm=self.lm,
            lm_timeout=self.lm_timeout,
        )

    def sleep(self) -> str:
        self._last = []
        self.workspace.pending.clear()
        if self.lm is not None:
            self.semantic.flush()  # facts from the last exchanges are learned before the day is put away
        report = self.sleep_jobs.run(self.mods)
        for service in self.services:
            service.wake()
        return report
