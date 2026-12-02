from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from ...core.events import Event
from ...models.embedding import Embedder
from ...models.lm import LocalLM, SlowThought, first_sentences
from ..base import Context, Service
from ..memory.long_term.explicit.semantic import facts_lines
from ..speech import attributed

DELIBERATION_SYSTEM = (
    'You are the deliberate thinking of a small artificial brain. "You" means the brain and '
    '"a person" means someone talking to it. Given what it is trying to work out and what it '
    "remembers, come up with one concrete answer, choice or idea, in one short first-person "
    "sentence. If a memory already answers it, use that; where memories disagree, the most "
    "recent one holds. Otherwise think of something specific and new instead of saying you'll "
    "think about it. The brain is not an assistant and has no role. Don't invent facts about the past."
)


class Deliberation(Service):
    """Frontoparietal control network: works on an open problem.

    When Executive announces something to work out (a question or request put
    to the brain), it waits a tick for related memories to surface, then asks
    the small language model for one concrete answer or idea and puts it on
    the bus as the brain's own thought. A follow-up ("go on") or a quiet
    moment makes it think again, up to a few ideas per problem.
    """

    name = "deliberation"

    def __init__(
        self,
        embedder: Embedder,
        lm: LocalLM | None = None,
        think_ticks: int = 1,
        max_ideas: int = 3,
    ) -> None:
        self.embedder = embedder
        self.lm = lm
        self.think_ticks = think_ticks
        self.max_ideas = max_ideas
        self.problem: Event | None = None
        self.ideas: list[str] = []
        self._memories: deque[dict] = deque(maxlen=6)
        self._start_at: int | None = None
        self._thought: SlowThought | None = None
        self._engaged = False
        self._facts: dict | None = (
            None  # what it knows about itself and people, from the bus
        )

    def disengage(self) -> None:
        """Attention is released (resting, waking up): it may keep working on the problem."""
        self._engaged = False

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        if event.topic == "percept":
            # A conversation turn: think when asked, not in every pause
            self._engaged = True
        if event.topic == "facts":
            self._facts = event.data
        if event.topic == "goal" and event.data.get("kind") == "work_out":
            if self.problem is None or event.data.get(
                "memory"
            ) != self.problem.data.get("memory"):
                self.problem, self.ideas = event, []
            self._start_at = ctx.tick + 1  # give related memories a tick to surface
        elif event.topic == "recall":
            for m in event.data.get("memories") or [
                {
                    "text": event.data.get("memory", ""),
                    "source": event.data.get("source", ""),
                    "reply": event.data.get("reply", ""),
                }
            ]:
                if m["text"] and m not in self._memories:
                    self._memories.append(m)
        return []

    def tick(self, ctx: Context) -> Iterable[Event]:
        if self._thought:
            if not self._thought.ready(ctx.tick):
                return []
            text, voice = self._thought.text()
            self._thought = None
            if voice != "lm" or not text:
                return []
            idea = first_sentences(text, 1)
            if idea in self.ideas:
                return []  # the same idea again: nothing new
            self.ideas.append(idea)
            return [
                self.emit(
                    "idea",
                    idea,
                    0.6,
                    vector=self.embedder.embed(idea),
                    source="thought",
                    problem=self.problem.data.get("memory"),
                )
            ]
        if self.lm is None or self.problem is None or len(self.ideas) >= self.max_ideas:
            return []
        due = self._start_at is not None and ctx.tick >= self._start_at
        if not due and not (
            ctx.idle and self.ideas and not self._engaged
        ):  # and when the mind is free
            return []
        self._start_at = None
        self._thought = self.lm.think(
            DELIBERATION_SYSTEM,
            self.prompt(),
            ready_at=ctx.tick + self.think_ticks,
            fallback="",
            max_tokens=50,
        )
        return []

    def prompt(self) -> str:
        problem = self.problem.data.get("memory", "")
        lines = facts_lines(self._facts) + [
            f"What you're working out: {attributed(problem, self.problem.data.get('source', 'heard'))}"
        ]
        if self._memories:
            lines += [
                "",
                "What you remember, oldest first (where they disagree, the later one holds):",
            ]
            for m in sorted(self._memories, key=lambda m: m.get("at", 0.0)):
                memory = attributed(m["text"], m.get("source", ""))
                if m.get("reply"):
                    memory += f', and you answered: "{m["reply"]}"'
                lines.append(f"- {memory}")
        if self.ideas:
            lines += ["", "Ideas you already had (think of a different one):"] + [
                f"- {i}" for i in self.ideas
            ]
        lines += ["", "Your answer or idea:"]
        return "\n".join(lines)

    def pending(self) -> list[SlowThought]:
        return [self._thought] if self._thought else []

    def wake(self) -> None:
        self.problem, self.ideas, self._start_at, self._thought = None, [], None, None
        self._memories.clear()
