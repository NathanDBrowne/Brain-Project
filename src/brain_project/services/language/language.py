from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from ...core.events import Event
from ...models.lm import LocalLM, SlowThought, first_sentences
from ..base import Context, Service
from ..memory.long_term.explicit.semantic import facts_lines
from ..speech import attributed, recollection, speech_act

LANGUAGE_SYSTEM = (
    "You write the spoken words of a small artificial brain in a conversation. You are not "
    "talking to anyone yourself. The brain is not an assistant and has no role, name or job; "
    "it knows nothing except what reached its awareness, which the notes list. In the notes, "
    '"you" means the brain and "the person" or "a person" means whoever talks with it; the '
    "brain doesn't know anyone's name unless the notes say so. Keep track of who said what. "
    "Write only what the brain says next: one or two short, natural sentences in the first "
    "person, coloured by its feelings and what is on its mind. When the person has just "
    "spoken, respond directly to it; if nothing in particular came to mind, respond naturally "
    "and kindly, never dismissively. It never offers help or asks how it can assist. "
    "Intentions are private: they shape what it says, but it doesn't announce them. What it "
    "knows about itself and about people is reliable: use it, and prefer it to vaguer "
    "memories. No quotation marks, no narration, and no facts beyond the notes."
)


class Language(Service):
    """Broca's and Wernicke's areas: puts what crossed the bus into words.

    Inner speech is quick and templated. When the person speaks, it listens
    for a few ticks to what the other services make of it, then asks the small
    language model to answer, giving it only the bus contents (the
    "interpreter": it can explain only what it was aware of) and its working
    memory of the conversation, which fades when the brain sleeps.

    It can also speak unprompted. In quiet time, new ideas and strong feelings
    build an urge to say something, and when the urge clears a bar it says it.
    If its last words asked the person something, the bar is much higher: it
    prefers to wait for the answer, though a strong enough urge still gets
    through. Patience (serotonin) raises the bar a little, and after speaking it
    leaves a pause before speaking unprompted again.
    """

    name = "language"
    URGE_BAR = 0.5  # how strong an urge has to be to speak up unprompted
    AWAITING_BAR = 0.9  # the bar while it's waiting for an answer to its own question
    REFRACTORY = 12  # ticks after speaking before it speaks up unprompted again

    def __init__(
        self,
        lm: LocalLM | None = None,
        listen_ticks: int = 4,
        think_ticks: int = 2,
        span: int = 3,
    ) -> None:
        self.lm = lm
        self.listen_ticks = listen_ticks
        self.think_ticks = think_ticks
        # (they said, it said); "they said" is None when it spoke unprompted
        self.dialogue: deque[tuple[str | None, str]] = deque(maxlen=span)
        self.awaiting_reply = False  # its last words asked the person something
        self._heard: Event | None = None
        self._heard_at = 0
        self._notes: list[Event] = []
        self._thought: SlowThought | None = None
        self._thought_about: Event | None = None
        self._thought_used_idea = False
        self._thought_answers: str | None = None
        self._spontaneous = False
        self._unsaid: list[tuple[float, Event]] = []  # (urge, what it would say)
        self._said_ideas: set[str] = set()
        self._last_spoke = -(10**9)
        self._last_stance: tuple | None = None
        self._facts: dict | None = (
            None  # the latest "facts" event: what it knows about itself and people
        )

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        if event.topic == "facts":
            self._facts = event.data
        if event.topic == "percept" and event.data.get("modality") == "speech":
            self._heard, self._heard_at, self._notes = event, ctx.tick, []
            self._facts = None
            self.awaiting_reply = False
            self._unsaid.clear()
            if (
                self._spontaneous
            ):  # the person started talking: drop what it was about to say
                self._thought, self._spontaneous = None, False
        elif self._heard and event.topic in (
            "feeling",
            "surprise",
            "recall",
            "plan",
            "idea",
        ):
            self._notes.append(
                event
            )  # daydreams are left out: they aren't about what was said
        elif not self._heard and (urge := self.urge(event)):
            self._unsaid = sorted(self._unsaid + [(urge, event)], key=lambda u: -u[0])[
                :5
            ]

        if event.topic == "plan":
            stance = (event.data.get("stance"), event.data.get("goal"))
            if stance != self._last_stance:  # narrate only a change of mind
                self._last_stance = stance
                return [
                    self.emit(
                        "inner_speech",
                        f'"Okay, {event.content}."',
                        0.3,
                        concepts=event.concepts,
                    )
                ]
        return []

    def urge(self, event: Event) -> float:
        """How much it wants to say this out loud, in quiet time."""
        if event.topic == "idea" and event.content not in self._said_ideas:
            return 0.6
        if event.topic == "feeling":
            strength = event.data.get("threat") or event.data.get("pleasure") or 0.0
            # Something felt now presses harder than a feeling stirred by a memory.
            return (0.5 if event.data.get("remembered") else 1.0) * strength
        return 0.0

    def say(
        self,
        text: str,
        voice: str,
        tick: int,
        heard: Event | None = None,
        used_idea: bool = False,
        answers: str | None = None,
    ) -> Event:
        self.dialogue.append((heard.content if heard else None, text))
        self._last_spoke = tick
        self.awaiting_reply = speech_act(text) == "question"
        return self.emit(
            "speech",
            text,
            0.9,
            concepts=heard.concepts if heard else [],
            reply_to=heard.id if heard else None,
            voice=voice,
            answered=heard.content if heard else answers,
            used_idea=used_idea,
            spontaneous=heard is None,
            asks=self.awaiting_reply,
        )

    def tick(self, ctx: Context) -> Iterable[Event]:
        if self._thought and self._thought.ready(ctx.tick):
            text, voice = self._thought.text()
            heard, used_idea, answers = (
                self._thought_about,
                self._thought_used_idea,
                self._thought_answers,
            )
            self._thought = self._thought_about = None
            self._spontaneous = False
            if voice == "lm":
                text = first_sentences(text, 2)
            return [self.say(text, voice, ctx.tick, heard, used_idea, answers)]
        if self._heard:
            if ctx.tick - self._heard_at < self.listen_ticks:
                return []
            return self._reply(ctx)
        if self._thought:
            return []
        return self._speak_up(ctx)

    def _reply(self, ctx: Context) -> list[Event]:
        heard, notes = self._heard, self._notes
        self._heard, self._notes = None, []
        fallback = compose_reply(notes)
        used_idea = any(n.topic == "idea" for n in notes)
        self._said_ideas.update(n.content for n in notes if n.topic == "idea")
        if self.lm is None:
            return [self.say(fallback, "template", ctx.tick, heard, used_idea)]
        self._think(
            language_prompt(heard, notes, list(self.dialogue), self._facts),
            ctx,
            fallback,
            max_tokens=70,
        )
        self._thought_about, self._thought_used_idea, self._thought_answers = (
            heard,
            used_idea,
            None,
        )
        return []

    def _speak_up(self, ctx: Context) -> list[Event]:
        """Say something unprompted, if the urge is strong enough."""
        if not self._unsaid or ctx.tick - self._last_spoke < self.REFRACTORY:
            return []
        urge, event = self._unsaid[0]
        bar = (self.AWAITING_BAR if self.awaiting_reply else self.URGE_BAR) + 0.2 * (
            ctx.mods.serotonin - 0.5
        )
        if urge < bar:
            return []
        self._unsaid.clear()
        is_idea = event.topic == "idea"
        if is_idea:
            self._said_ideas.add(event.content)
        answers = event.data.get("problem") if is_idea else None
        if is_idea:
            fallback = event.content
        else:
            memory = recollection(
                event.data.get("memory", ""), event.data.get("source", "")
            )
            fallback = f"I keep thinking about {memory}."
        if self.lm is None:
            return [self.say(fallback, "template", ctx.tick, None, is_idea, answers)]
        self._think(
            spontaneous_prompt(event, list(self.dialogue), self._facts),
            ctx,
            fallback,
            max_tokens=60,
        )
        self._thought_about, self._thought_used_idea, self._thought_answers = (
            None,
            is_idea,
            answers,
        )
        self._spontaneous = True
        return []

    def _think(self, prompt: str, ctx: Context, fallback: str, max_tokens: int) -> None:
        self._thought = self.lm.think(
            LANGUAGE_SYSTEM,
            prompt,
            ready_at=ctx.tick + self.think_ticks,
            fallback=fallback,
            max_tokens=max_tokens,
        )

    def pending(self) -> list[SlowThought]:
        return [self._thought] if self._thought else []

    def wake(self) -> None:
        self.dialogue.clear()  # working memory doesn't survive sleep; the episodes do
        self._heard = self._thought = self._thought_about = None
        self._notes, self._unsaid = [], []
        self._spontaneous = self.awaiting_reply = False


def dialogue_lines(dialogue: list[tuple[str | None, str]]) -> list[str]:
    lines = ["The conversation so far:"]
    for they, it in dialogue:
        if they is not None:
            lines.append(f'- The person: "{they}"')
        lines.append(f'- You: "{it}"')
    return lines + [""]


def feeling_line(note: Event) -> str:
    feeling = "uneasy" if note.content.startswith("uneasy") else "glad"
    what = attributed(note.data.get("memory", ""), note.data.get("source", ""))
    how = "remembering the time" if note.data.get("remembered") else "because"
    return f"- a feeling: {feeling}, {how} {what}"


def language_prompt(
    heard: Event,
    notes: list[Event],
    dialogue: list[tuple[str | None, str]] | None = None,
    known: dict | None = None,
) -> str:
    lines = facts_lines(known) + (dialogue_lines(dialogue) if dialogue else [])
    lines += [f'Now the person says to you: "{heard.content}"', ""]
    if notes:
        lines.append("What went through your mind when you heard it:")
    on_mind = None
    for note in notes:
        source = note.data.get("source", "")
        if note.topic == "feeling":
            lines.append(feeling_line(note))
        elif note.topic == "surprise":
            lines.append(f"- this was {note.content.split(' (')[0]}")
        elif note.topic == "recall":
            if note.data.get("memories") and len(note.data["memories"]) > 1:
                lines.append(
                    "- memories, oldest first (where they disagree, the later one holds):"
                )
            for m in note.data.get("memories") or [
                {
                    "text": note.data.get("memory", note.content),
                    "source": source,
                    "reply": note.data.get("reply", ""),
                }
            ]:
                memory = attributed(m["text"], m.get("source", ""))
                if m.get("reply"):
                    memory += f', and you answered: "{m["reply"]}"'
                lines.append(f"- a memory: {memory}")
        elif note.topic == "idea":
            lines.append(f"- an idea you had just now: {note.content}")
        elif note.topic == "plan":
            memory, stance = note.data.get("goal_memory"), note.data.get("stance")
            on_mind_text = (
                attributed(memory, note.data.get("goal_source", "")) if memory else ""
            )
            lines.append(
                "- your intention: "
                + {
                    "pause": "deal with this right away",
                    "use": f"this ties in with the time {on_mind_text}",
                    "ignore": f"you'd rather keep thinking about the time {on_mind_text}",
                }.get(stance, note.content)
            )
            if memory:
                on_mind = (note.data.get("goal_kind"), on_mind_text)
    if on_mind:
        kind, what = on_mind
        lines += [
            "",
            {
                "resolve": f"What has been worrying you: the time {what}",
                "seek": f"What you'd like more of: the time {what}",
                "work_out": f"What you're trying to work out: what {what.split(': ', 1)[-1]} asks",
            }.get(kind, f"What's on your mind: {what}"),
        ]
    lines += ["", "Write the brain's next words."]
    return "\n".join(lines)


def spontaneous_prompt(
    event: Event, dialogue: list[tuple[str | None, str]], known: dict | None = None
) -> str:
    lines = facts_lines(known) + (dialogue_lines(dialogue) if dialogue else [])
    lines += [
        "The person hasn't said anything for a little while."
        if dialogue
        else "The person is there to hear you.",
        "",
        "What is on your mind:",
    ]
    if event.topic == "idea":
        about = event.data.get("problem")
        lines.append(f"- an idea you just had: {event.content}")
        if about:
            lines.append(f'  (about what the person said: "{about}")')
    else:
        lines.append(feeling_line(event))
    lines += ["", "Write what the brain says to the person now, unprompted."]
    return "\n".join(lines)


def compose_reply(notes: list[Event]) -> str:
    """The templated answer: used without a language model, or when it fails."""
    first = {}
    for note in notes:
        first.setdefault(note.topic, note)
    parts = []
    if (feeling := first.get("feeling")) and feeling.content.startswith("uneasy"):
        parts.append("That makes me uneasy.")
    if surprise := first.get("surprise"):
        parts.append(
            "Oh, that's nicer than I expected."
            if surprise.content.startswith("better")
            else "Hm, I expected more from that."
        )
    if idea := first.get("idea"):
        parts.append(idea.content)
    if recall := first.get("recall"):
        memory = recall.data.get("memory", ", ".join(recall.concepts))
        parts.append(
            f"It reminds me of {recollection(memory, recall.data.get('source', ''))}."
        )
    if plans := [n for n in notes if n.topic == "plan"]:
        plan = max(plans, key=lambda n: n.salience)
        memory = plan.data.get("goal_memory")
        on_mind = (
            recollection(memory, plan.data.get("goal_source", "")) if memory else ""
        )
        line = {
            "pause": "Let's deal with this first.",
            "use": f"That connects to something on my mind: {on_mind}."
            if memory
            else "",
            "ignore": f"Anyway, I keep thinking about {on_mind}." if memory else "",
        }[plan.data.get("stance", "ignore")]
        if line:
            parts.append(line)
    return " ".join(parts) or "I heard you, but nothing came to mind."
