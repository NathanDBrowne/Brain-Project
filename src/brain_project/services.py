"""The mind-level services. Each one only reacts to events and publishes new ones.

Nothing calls another service and waits for a reply. The two exceptions are
deliberate and marked: appraisers that the attention gate consults, and the
offline sleep job, which works directly on the memory stores like a batch job.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

from .events import Event
from .neuromod import Neuromodulators, clamp
from .stores import ConceptIndex, Episode, EpisodicLog

STOPWORDS = {
    "the", "and", "for", "with", "about", "into", "from", "this", "that", "are",
    "was", "his", "her", "its", "out", "says", "is", "on", "in", "a", "an", "of", "to",
}


def concepts(text: str) -> list[str]:
    words = re.findall(r"[a-z']+", text.lower())
    return list(dict.fromkeys(w for w in words if len(w) > 2 and w not in STOPWORDS))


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

    def emit(self, topic: str, content: str, salience: float, **data) -> Event:
        return Event(topic, content, self.name, salience, data)


class Perception(Service):
    """Association cortex: raw input from the body gateway into meaningful events."""

    name = "perception"

    def __init__(self) -> None:
        self.inbox: list[tuple[str, float, float]] = []
        self.seen: Counter[str] = Counter()

    def sense(self, text: str, intensity: float = 0.5, reward: float = 0.0) -> None:
        """Called by the body gateway, the one system outside the mind."""
        self.inbox.append((text, intensity, reward))

    def tick(self, ctx: Context) -> Iterable[Event]:
        out = []
        for text, intensity, reward in self.inbox:
            novelty = 1 / (1 + self.seen[text])  # habituation: repeats get duller
            self.seen[text] += 1
            out.append(self.emit("percept", text, intensity * (0.5 + 0.5 * novelty),
                                 concepts=concepts(text), reward=reward))
        self.inbox.clear()
        return out


THREAT = {"angry", "annoyed", "alarm", "fire", "smoke", "shouting", "deadline", "late"}
REWARD = {"coffee", "thanks", "praise", "cake", "done", "finished"}


class Valuation(Service):
    """Amygdala, OFC and dopamine: scores events and learns from surprise."""

    name = "valuation"

    def __init__(self) -> None:
        self.expected: defaultdict[str, float] = defaultdict(float)

    def appraise(self, event: Event) -> float:  # consulted by the attention gate
        c = set(event.concepts)
        return 0.3 * len(c & THREAT) + 0.15 * len(c & REWARD)

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        if event.topic != "percept":
            return []
        c = event.concepts
        out = []
        if threats := set(c) & THREAT:
            ctx.mods.noradrenaline = clamp(ctx.mods.noradrenaline + 0.25)
            ctx.mods.serotonin = clamp(ctx.mods.serotonin - 0.15)
            out.append(self.emit("feeling", f"uneasy ({', '.join(sorted(threats))})", 0.6, concepts=c))

        # Reward prediction error: what we got minus what these concepts led us to expect.
        if c:
            expected = sum(self.expected[k] for k in c) / len(c)
            rpe = event.data.get("reward", 0.0) - expected
            if abs(rpe) > 0.1:
                ctx.mods.dopamine = clamp(0.5 + rpe / 2)
                learning_rate = 0.2 + 0.6 * ctx.mods.dopamine
                for k in c:
                    self.expected[k] += learning_rate * rpe
                verdict = "better" if rpe > 0 else "worse"
                out.append(self.emit("surprise", f"{verdict} than expected (RPE {rpe:+.2f})",
                                     0.3 + abs(rpe) / 2, concepts=c))
        return out


class Executive(Service):
    """Prefrontal cortex: holds goals, adds weight and makes plans, never commands."""

    name = "executive"

    def __init__(self, goals: Iterable[str]) -> None:
        self.goals = list(goals)
        self._mods: Neuromodulators | None = None

    @property
    def goal(self) -> str | None:
        return self.goals[0] if self.goals else None

    def appraise(self, event: Event) -> float:  # consulted by the attention gate
        if event.topic != "percept" or not self.goal:
            return 0.0
        if set(event.concepts) & set(concepts(self.goal)):
            return 0.15
        patience = self._mods.serotonin if self._mods else 0.5
        return -0.2 * patience  # top-down suppression of distractions

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        self._mods = ctx.mods
        if not self.goal or event.topic not in ("percept", "feeling"):
            return []
        related = set(event.concepts) & set(concepts(self.goal))
        if event.topic == "feeling":
            return [self.emit("plan", f"pause '{self.goal}' and deal with this", 0.7,
                              concepts=event.concepts)]
        if related:
            return [self.emit("plan", f"use this for '{self.goal}'", 0.5, concepts=sorted(related))]
        return [self.emit("plan", f"ignore it, stay on '{self.goal}'", 0.2 + 0.3 * ctx.mods.serotonin)]


class Language(Service):
    """Broca's and Wernicke's areas: puts plans into words. Its output is the inner voice."""

    name = "language"

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        if event.topic == "plan":
            return [self.emit("inner_speech", f'"Okay, {event.content}."', 0.35, concepts=event.concepts)]
        if event.topic == "recall":
            return [self.emit("inner_speech", f'"Last time: {event.content}."', 0.3, concepts=event.concepts)]
        return []


class EpisodicMemory(Service):
    """Hippocampus: an append-only log of everything that was broadcast (a Redis Stream)."""

    name = "episodic"

    def __init__(self, log: EpisodicLog) -> None:
        self.log = log

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        self.log.append(Episode(ctx.tick, event.topic, event.content, tuple(event.concepts), event.salience))
        return []


class KnowledgeStore(Service):
    """Temporal cortex: concept sets in a vector database, recalled by similarity."""

    name = "knowledge"

    def __init__(self, index: ConceptIndex) -> None:
        self.index = index

    def learn(self, cs: Iterable[str], weight: float) -> None:
        self.index.add(cs, weight)

    def prune(self, min_weight: float) -> int:
        return self.index.prune(min_weight)

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        if event.topic != "percept":
            return []
        c = event.concepts
        strength: Counter[str] = Counter()
        for stored, weight, similarity in self.index.search(c):
            for concept in stored:
                if concept not in c:
                    strength[concept] += weight * similarity
        hits = [concept for concept, s in strength.most_common(4) if s >= 0.25]
        if not hits:
            return []
        return [self.emit("recall", f"{c[0]} goes with {', '.join(hits)}", 0.45, concepts=hits)]


class SelfModel(Service):
    """Default mode network: when nothing is going on, replays and simulates."""

    name = "self_model"

    def __init__(self) -> None:
        self.recent: list[Event] = []
        self._replayed: set[int] = set()

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        if event.topic in ("percept", "feeling", "surprise"):
            self.recent = (self.recent + [event])[-20:]
        return []

    def tick(self, ctx: Context) -> Iterable[Event]:
        if not ctx.idle:
            return []
        fresh = [e for e in self.recent if e.id not in self._replayed]
        if not fresh:
            return []
        memory = max(fresh, key=lambda e: e.salience)
        self._replayed.add(memory.id)
        return [self.emit("daydream", f"replaying: {memory.content}", 0.4, concepts=memory.concepts)]


class SleepJobs:
    """Offline batch job: replay the episodic log into knowledge, then prune both stores."""

    name = "sleep"

    def __init__(self, episodic: EpisodicMemory, knowledge: KnowledgeStore) -> None:
        self.episodic = episodic
        self.knowledge = knowledge

    def run(self, mods: Neuromodulators, keep_above: float = 0.5) -> str:
        episodes = self.episodic.log.all()
        replayed = 0
        for ep in sorted(episodes, key=lambda e: e.salience, reverse=True):
            if ep.salience >= 0.4 and len(ep.concepts) > 1:
                self.knowledge.learn(ep.concepts, weight=ep.salience * (0.5 + mods.dopamine))
                replayed += 1
        dropped = [ep.id for ep in episodes if ep.salience < keep_above]
        self.episodic.log.remove(dropped)
        sets_pruned = self.knowledge.prune(0.3)
        return (f"replayed {replayed} episodes into knowledge, "
                f"kept {len(episodes) - len(dropped)}/{len(episodes)} episodes, "
                f"pruned {sets_pruned} weak concept sets")
