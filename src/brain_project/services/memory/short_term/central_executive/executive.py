from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .....core.events import Event
from .....core.neuromod import Neuromodulators
from .....models.embedding import Embedder, cosine, ramp
from .....models.learning import (
    SoftmaxPolicy,
)
from ....base import Context, Service
from ....speech import speech_act


@dataclass
class Goal:
    """Something the brain wants, formed from a remembered experience."""

    kind: str  # "resolve" (it went badly), "seek" (it went well) or "work_out" (a question or request)
    memory: str  # the experience it came from
    vector: np.ndarray
    urgency: float
    source: str = ""  # heard, seen, said, imagined

    def describe(self) -> str:
        return {"resolve": "sort out", "seek": "more of", "work_out": "work out"}[
            self.kind
        ] + f": {self.memory}"


STANCES = ("pause", "use", "ignore")
# Starting weights over the features [goal relevance, threat, alertness, patience, bias].
# They encode sensible defaults; the critic's errors reshape them with experience.
STANCE_PRIORS = np.array(
    [
        [0.0, 4.0, 1.0, -1.0, -1.5],  # drop what's on its mind and deal with this
        [4.0, 0.0, 0.0, 0.0, -1.0],  # this connects to what's on its mind
        [0.0, -2.0, 0.0, 1.0, 0.5],  # ignore it
    ]
)


class Executive(Service):
    """Prefrontal cortex and basal ganglia: forms goals and picks a stance toward each event.

    Nobody gives it goals. They form from experience as it crosses the bus:
    a threat, felt now or remembered, becomes something to sort out, and a
    reward (a good surprise, or a fond memory) becomes something to seek.
    Urgency fades unless the memory keeps coming back, and a good outcome
    close to a worry eases it. The current goal is the most urgent one.

    The stance comes from a small softmax policy (the actor). When a later
    surprise comes in, the critic's error reinforces or weakens the last
    choice. It only adds weight and makes plans; it never commands.
    """

    name = "executive"

    STRONG = 0.65  # a feeling this strong forms a goal at once; weaker ones must come back first

    def __init__(self, embedder: Embedder, seed: int = 0, max_goals: int = 5) -> None:
        self.embedder = embedder
        self.max_goals = max_goals
        self.goals: list[Goal] = []
        self._candidates: list[
            tuple[str, np.ndarray]
        ] = []  # (kind, vector) of weak feelings seen once
        self._stances: dict[int, str] = {}  # event id -> the stance taken toward it
        self.policy = SoftmaxPolicy(STANCE_PRIORS, seed=seed)
        # X, action, probs, event id
        self._last_choice: tuple[np.ndarray, int, np.ndarray, int] | None = None
        self._mods: Neuromodulators | None = None

    @property
    def goal(self) -> Goal | None:
        return max(self.goals, key=lambda g: g.urgency, default=None)

    def relevance(self, v: np.ndarray, goal: Goal | None = None) -> float:
        goal = goal or self.goal
        if goal is None:
            return 0.0
        return ramp(cosine(v, goal.vector), *self.embedder.relevant)

    def features(self, event: Event, mods: Neuromodulators) -> np.ndarray:
        return np.array(
            [
                self.relevance(event.vector),
                event.data.get("threat", 0.0),
                mods.noradrenaline,
                mods.serotonin,
                1.0,
            ]
        )

    def appraise(self, event: Event) -> float:  # consulted by the attention gate
        if event.topic != "percept" or event.vector is None or self.goal is None:
            return 0.0
        rel = self.relevance(event.vector)
        patience = self._mods.serotonin if self._mods else 0.5
        return 0.15 * rel - 0.2 * patience * (1 - rel)  # top-down boost and suppression

    def consider(
        self,
        kind: str,
        memory: str,
        vector: np.ndarray,
        urgency: float,
        source: str = "",
        immediate: bool = False,
    ) -> Goal | None:
        """Renew a goal about this experience, or form one if the feeling is strong or keeps coming back."""
        for g in self.goals:
            if g.kind == kind and cosine(g.vector, vector) > 0.9:
                g.urgency = max(g.urgency, urgency)
                return g
        if urgency < self.STRONG and not immediate:
            seen_before = any(
                k == kind and cosine(v, vector) > 0.9 for k, v in self._candidates
            )
            if not seen_before:
                self._candidates = (self._candidates + [(kind, vector)])[-20:]
                return None
        goal = Goal(kind, memory, vector, urgency, source)
        self.goals.append(goal)
        self.goals = sorted(self.goals, key=lambda g: g.urgency, reverse=True)[
            : self.max_goals
        ]
        return goal

    def tick(self, ctx: Context) -> Iterable[Event]:
        for g in self.goals:
            g.urgency *= 0.97
        self.goals = [g for g in self.goals if g.urgency > 0.1]
        return []

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        self._mods = ctx.mods
        if event.topic == "surprise":
            self._learn_from(event, ctx)
            return []
        if event.topic == "speech" and event.data.get("used_idea"):
            for g in self.goals:  # it said what it came up with: the question eases
                if g.kind == "work_out" and g.memory == event.data.get("answered"):
                    g.urgency *= 0.4
            return []
        if event.topic not in ("percept", "feeling") or event.vector is None:
            return []
        announced = self._take_on(event) if event.topic == "percept" else []
        # One stance per thing that happened, judged against what was on its mind before
        # it. Feelings stirred by memories form and renew goals but don't make plans.
        plans = [] if event.data.get("remembered") else self._plan(event, ctx)
        if event.topic == "feeling" and event.data.get("memory"):
            source = event.data.get("source", "")
            if source in ("said", "imagined", "thought"):
                pass  # its own words and imaginings stir feelings, but don't become goals
            elif threat := event.data.get("threat"):
                self.consider(
                    "resolve", event.data["memory"], event.vector, threat, source
                )
            elif pleasure := event.data.get("pleasure"):
                self.consider(
                    "seek", event.data["memory"], event.vector, 0.8 * pleasure, source
                )
        return announced + plans

    def _take_on(self, event: Event) -> list[Event]:
        """A question or request put to the brain becomes something to work out."""
        if (
            event.data.get("modality") != "speech"
            or (act := speech_act(event.content)) == "statement"
        ):
            return []
        current = next(
            (
                g
                for g in sorted(self.goals, key=lambda g: -g.urgency)
                if g.kind == "work_out"
            ),
            None,
        )
        if act == "request" and current and len(event.content.split()) <= 5:
            current.urgency = max(
                current.urgency, 0.7
            )  # "go on", "tell me": the same problem again
            goal = current
        else:
            goal = self.consider(
                "work_out",
                event.content,
                event.vector,
                0.7 if act == "request" else 0.55,
                source="heard",
                immediate=True,
            )
        return [
            self.emit(
                "goal",
                f"work out: {goal.memory}",
                0.55,
                vector=goal.vector,
                kind="work_out",
                memory=goal.memory,
                source=goal.source,
            )
        ]

    def _plan(self, event: Event, ctx: Context) -> list[Event]:
        goal = self.goal
        x = self.features(event, ctx.mods)
        action, probs = self.policy.choose(x)
        about = (
            event.id if event.topic == "percept" else event.data.get("about", event.id)
        )
        self._last_choice = (x, action, probs, about)
        stance = STANCES[action]
        if probs[action] < 0.2:
            return []  # a long shot the policy sampled: not worth announcing
        previous = self._stances.get(about)
        self._stances[about] = stance
        if len(self._stances) > 50:
            self._stances.pop(next(iter(self._stances)))
        if stance == previous:
            return []  # same stance as before: nothing new to say
        if stance == "ignore" and goal is None:
            return []  # nothing on its mind to stay with
        on_mind = f"'{goal.describe()}'" if goal else ""
        same_thing = goal is not None and self.relevance(event.vector) > 0.8
        content, salience = {
            "pause": (
                f"set aside {on_mind} and deal with this"
                if goal and not same_thing
                else "deal with this now",
                0.7,
            ),
            "use": (
                f"this connects to {on_mind}" if goal else "pay attention to this",
                0.5,
            ),
            "ignore": (
                f"ignore it, keep thinking about {on_mind}",
                0.2 + 0.3 * ctx.mods.serotonin,
            ),
        }[stance]
        return [
            self.emit(
                "plan",
                content,
                salience,
                concepts=event.concepts,
                stance=stance,
                goal=goal.describe() if goal else None,
                goal_memory=goal.memory if goal else None,
                goal_kind=goal.kind if goal else None,
                goal_source=goal.source if goal else None,
                confidence=round(float(probs[action]), 2),
            )
        ]

    def _learn_from(self, surprise: Event, ctx: Context) -> None:
        delta = surprise.data["delta"]
        if delta > 0.3 and surprise.vector is not None and surprise.data.get("memory"):
            self.consider(
                "seek",
                surprise.data["memory"],
                surprise.vector,
                min(1.0, delta),
                surprise.data.get("source", ""),
            )
            for g in self.goals:  # a good outcome close to a worry eases it
                if g.kind == "resolve" and self.relevance(surprise.vector, g) > 0.5:
                    g.urgency *= 0.5
        elif (
            delta < -0.3 and surprise.vector is not None and surprise.data.get("memory")
        ):
            self.consider(
                "resolve",
                surprise.data["memory"],
                surprise.vector,
                min(1.0, -delta),
                surprise.data.get("source", ""),
            )
        if self._last_choice:
            x, action, probs, about = self._last_choice
            if (
                surprise.data.get("about") != about
            ):  # the outcome of the choice, not of the event itself
                self.policy.learn(
                    x, action, probs, delta, lr=0.3 * (0.5 + ctx.mods.dopamine)
                )
                self._last_choice = None
