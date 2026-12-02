from __future__ import annotations

import json
import re
import time
from collections import deque
from collections.abc import Iterable

from ......core.events import Event
from ......models.lm import LocalLM, SlowThought
from ......stores import ConceptIndex
from .....base import Context, Service

FACTS_SYSTEM = (
    "You keep the long-term memory of facts for a small artificial brain. From one exchange "
    "between a person and the brain, list durable facts worth keeping: about the brain itself "
    "(its name, its nature, decisions it made about itself), about the person talking to it "
    "(their name, what they do, what they like), or about other people named in it. Skip "
    "greetings, questions, passing moods, guesses and anything uncertain. Reply with only a "
    "JSON list, possibly empty, of objects with the keys "
    '"about" ("self" for the brain, "person" for whoever is talking, or another person\'s name), '
    '"topic" (one or two words; a later fact with the same topic replaces the earlier one), '
    '"fact" (one short sentence), and for names only "value" (just the name). Write facts about '
    'the brain with "you" and facts about people in the third person.\n\n'
    "Examples:\n"
    'The person: "I\'m Nate." -> [{"about": "person", "topic": "name", "fact": "The person\'s name '
    'is Nate.", "value": "Nate"}]\n'
    'The person: "Your name is Echo now." -> [{"about": "self", "topic": "name", "fact": "Your name '
    'is Echo.", "value": "Echo"}]\n'
    'The person: "My sister Ana is a doctor." -> [{"about": "Ana", "topic": "job", "fact": "Ana is a '
    'doctor."}, {"about": "person", "topic": "sister", "fact": "The person\'s sister is Ana."}]\n'
    'The person: "How are you?" -> []'
)

SELF, UNNAMED = "self", "person:unnamed"
SPECULATIVE = re.compile(
    r"\b(likely|probably|maybe|perhaps|might|seems|possibly)\b", re.IGNORECASE
)
NAMED = re.compile(
    r"(?:name is|called|named)\s+(?:now\s+)?[\"']?([A-Za-z0-9][\w ]*?)[\"']?\.?$",
    re.IGNORECASE,
)


def facts_lines(known: dict | None) -> list[str]:
    """What it knows, as prompt lines (the data of a "facts" event)."""
    if not known:
        return []
    lines = []
    if known.get("own_name"):
        lines.append(f"Your own name is {known['own_name']}.")
    elif known.get("speaker"):
        lines.append("You don't have a name yet.")
    if known.get("speaker"):
        lines.append(
            f"The person you're talking with is {known['speaker']}"
            + (
                f" (not {known['own_name']}: that's you)."
                if known.get("own_name")
                else "."
            )
        )
    if known.get("about_self"):
        lines += ["What you know about yourself (reliable):"] + [
            f"- {f}" for f in known["about_self"]
        ]
    if known.get("person"):
        who = known.get("speaker") or "the person you're talking with"
        lines += [f"What you know about {who} (reliable):"] + [
            f"- {f}" for f in known["person"]
        ]
    for name, facts in (known.get("others") or {}).items():
        lines += [f"What you know about {name} (reliable):"] + [f"- {f}" for f in facts]
    return lines + [""] if lines else []


def in_second_person(fact: str) -> str:
    """Facts about the brain are told to it as "you": "The brain's name is Nova." / "My name is
    Nova." -> "Your name is Nova."; "I am curious." -> "You are curious." """
    for pattern, replacement in (
        (r"^the brain's\b", "Your"),
        (r"^the brain\b", "You"),
        (r"^my\b", "Your"),
        (r"^(?:i am|i'm)\b", "You are"),
        (r"^i\b", "You"),
    ):
        fact = re.sub(pattern, replacement, fact.strip(), flags=re.IGNORECASE)
    return fact


def parse_facts(text: str) -> list[dict]:
    """The JSON list the model was asked for, ignoring anything malformed."""
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        items = json.loads(text[start : end + 1])
    except ValueError:
        return []
    return [
        {k: str(i.get(k, "")).strip() for k in ("about", "topic", "fact", "value")}
        for i in items
        if isinstance(i, dict) and i.get("about") and i.get("topic") and i.get("fact")
    ]


NAME_INTRO = re.compile(
    r"\b(?i:my name is|i'm|i am|call me|it's|this is)\s+([A-Z][a-z]+)\b"
)
YOUR_NAME = re.compile(
    r"\byour name is(?: now)?\s+[\"']?([A-Za-z0-9][\w ]*?)[\"']?\s*(?:[.!?]|$)",
    re.IGNORECASE,
)
MY_OWN_NAME = re.compile(
    r"\b(?:call myself|my name is|i'm called)\s+[\"']?([A-Z][\w]*)", re.IGNORECASE
)
CREATED_YOU = re.compile(
    r"\b(?:i (?:created|made|built) you|i am your creator|i'm your creator)\b",
    re.IGNORECASE,
)


def heuristic_facts(heard: str | None, said: str) -> list[dict]:
    """A few word patterns, for when there's no language model."""
    facts = []
    if heard:
        if m := NAME_INTRO.search(heard):
            name = m.group(1)
            facts.append(
                {
                    "about": "person",
                    "topic": "name",
                    "fact": f"The person's name is {name}.",
                    "value": name,
                }
            )
        if m := YOUR_NAME.search(heard):
            facts.append(
                {
                    "about": "self",
                    "topic": "name",
                    "fact": f"Your name is {m.group(1).strip()}.",
                }
            )
        if CREATED_YOU.search(heard):
            facts.append(
                {
                    "about": "person",
                    "topic": "created you",
                    "fact": "The person created you.",
                }
            )
    elif m := MY_OWN_NAME.search(said):  # something it said unprompted about itself
        facts.append(
            {"about": "self", "topic": "name", "fact": f"Your name is {m.group(1)}."}
        )
    return facts


class SemanticMemory(Service):
    """Medial prefrontal cortex and the anterior temporal lobes: what it knows about itself and about people.

    Facts live in partitions of the knowledge store: "self" is built in, and a
    partition for a person is set up the first time it learns something about
    them. After each exchange (in quiet time) it asks the small language model
    which durable facts it holds and who each is about, or uses a few word
    patterns without a model. A newer fact on the same topic replaces the old.

    It also keeps track of who it's talking to. Until the person gives their
    name, facts about them go to an unnamed partition, which moves under their
    name once it's known. Whenever the person speaks, it puts what it knows
    about itself, about them and about anyone they mention on the bus.
    """

    name = "semantic"

    def __init__(
        self, index: ConceptIndex, lm: LocalLM | None = None, think_ticks: int = 1
    ) -> None:
        self.index = index
        self.lm = lm
        self.think_ticks = think_ticks
        self.speaker: str | None = None  # who it's talking to, once they've said
        self._exchanges: deque[tuple[str | None, str]] = deque(maxlen=10)
        self._thought: SlowThought | None = None
        self._thought_exchange: tuple[str | None, str] | None = None
        self._former_names: set[str] = (
            set()
        )  # names it has had, even after a newer one replaced them

    def speaker_partition(self) -> str:
        return f"person:{self.speaker}" if self.speaker else UNNAMED

    def partition_for(self, about: str) -> str:
        about = about.strip()
        if about.lower() in ("self", "you", "the brain", "brain"):
            return SELF
        if about.lower() in ("person", "the person", "speaker", "user"):
            return self.speaker_partition()
        name = about.title()
        if name.lower() in self.own_names():
            return SELF  # the model filed something about the brain under its name
        return self.speaker_partition() if name == self.speaker else f"person:{name}"

    def own_name(self) -> str | None:
        """What the brain is called now, from its self partition."""
        for m in self.index.facts(SELF, 20):  # most recent first
            if m.topic == "name" and (found := NAMED.search(m.text)):
                return found.group(1).strip()
        return None

    def own_names(self) -> set[str]:
        """Every name the brain has had, lower-cased."""
        return self._former_names | {
            found.group(1).strip().lower()
            for m in self.index.facts(SELF, 20)
            if m.topic == "name" and (found := NAMED.search(m.text))
        }

    def peoples_names(self) -> set[str]:
        """Everyone it knows about by name, lower-cased (including who it's talking to)."""
        names = {
            p.removeprefix("person:").lower()
            for p in self.index.partitions()
            if p.startswith("person:")
        }
        return (names | ({self.speaker.lower()} if self.speaker else set())) - {
            "unnamed"
        }

    def combine(
        self, exchange: tuple[str | None, str], model_facts: list[dict]
    ) -> list[dict]:
        """Word patterns anchor what they catch (who's talking, what it's called); the model adds
        the rest, minus guesses. Within one exchange the first fact for a partition and topic wins."""
        return heuristic_facts(*exchange) + [
            f for f in model_facts if not SPECULATIVE.search(f["fact"])
        ]

    def known(self, text: str) -> dict:
        """What it knows that bears on this: itself, the speaker, and anyone mentioned."""
        others = {}
        for partition in self.index.partitions():
            name = partition.removeprefix("person:")
            mentioned = re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE)
            if (
                partition.startswith("person:")
                and partition not in (UNNAMED, self.speaker_partition())
                and mentioned
            ):
                others[name] = [m.text for m in self.index.facts(partition, 6)]
        return {
            "speaker": self.speaker,
            "own_name": self.own_name(),
            "about_self": [m.text for m in self.index.facts(SELF, 6)],
            "person": [m.text for m in self.index.facts(self.speaker_partition(), 6)],
            "others": others,
        }

    def on_broadcast(self, event: Event, ctx: Context) -> Iterable[Event]:
        if event.topic == "percept" and event.data.get("modality") == "speech":
            known = self.known(event.content)
            count = (
                len(known["about_self"])
                + len(known["person"])
                + sum(len(f) for f in known["others"].values())
            )
            if count:
                return [
                    self.emit("facts", f"what it knows ({count} facts)", 0.6, **known)
                ]
        elif event.topic == "speech":
            exchange = (
                None if event.data.get("spontaneous") else event.data.get("answered"),
                event.content,
            )
            if self.lm is None:
                return self.learn(heuristic_facts(*exchange), exchange)
            self._exchanges.append(exchange)
        return []

    def tick(self, ctx: Context) -> Iterable[Event]:
        if self._thought:
            if not self._thought.ready(ctx.tick):
                return []
            text, voice = self._thought.text()
            exchange, self._thought, self._thought_exchange = (
                self._thought_exchange,
                None,
                None,
            )
            return self.learn(
                self.combine(exchange, parse_facts(text) if voice == "lm" else []),
                exchange,
            )
        if self.lm is not None and self._exchanges and ctx.idle:
            exchange = self._exchanges.popleft()
            self._thought = self.lm.think(
                FACTS_SYSTEM,
                self.prompt(exchange),
                ready_at=ctx.tick + self.think_ticks,
                fallback="",
                max_tokens=200,
            )
            self._thought_exchange = exchange
        return []

    def prompt(self, exchange: tuple[str | None, str]) -> str:
        heard, said = exchange
        who = f"The person ({self.speaker})" if self.speaker else "The person"
        lines = [f'{who}: "{heard}"'] if heard else []
        return "\n".join(
            lines + [f'The brain: "{said}"', "", "The durable facts, as JSON:"]
        )

    def learn(
        self, facts: list[dict], exchange: tuple[str | None, str] | None = None
    ) -> list[Event]:
        """Store facts in their partitions; set up a person's partition when it's first needed.

        Only what the person said is evidence about them: from the brain's own
        words (an unprompted remark) it learns about itself, never about others.
        Who it's talking to changes only when the person's own words carry the
        name, never to the brain's own name, and once it knows who's talking,
        only an explicit introduction ("I'm Ana") changes that.
        """
        heard = exchange[0] if exchange else None
        events, filed = [], set()
        for f in facts:
            partition = self.partition_for(f["about"])
            if partition != SELF and heard is None:
                continue  # its own words aren't evidence about anyone else
            if partition == SELF:
                f = {**f, "fact": in_second_person(f["fact"])}
                if f["topic"].lower() == "name":
                    found = NAMED.search(f["fact"])
                    name = (
                        (f.get("value") or (found.group(1) if found else ""))
                        .strip()
                        .lower()
                    )
                    if name in self.peoples_names():
                        continue  # that's someone else's name, not the brain's
                    if name:
                        self._former_names.add(name)
            if (
                partition.startswith("person:")
                and f["topic"].lower() == "name"
                and partition == self.speaker_partition()
            ):
                name = self.speakers_name(f, heard)
                if name is None:
                    continue  # not evidence of who's talking
                if name != self.speaker:
                    old = self.speaker_partition()
                    self.speaker = name
                    if old == UNNAMED:
                        self.index.move_partition(UNNAMED, self.speaker_partition())
                partition = self.speaker_partition()
            if (partition, f["topic"].lower()) in filed:
                continue  # already filed from this exchange (word patterns go first)
            filed.add((partition, f["topic"].lower()))
            if self.index.put_fact(
                partition, f["topic"], f["fact"], source="learned", at=time.time()
            ):
                label = (
                    "yourself"
                    if partition == SELF
                    else partition.removeprefix("person:")
                )
                events.append(
                    self.emit(
                        "fact",
                        f"about {label}: {f['fact']}",
                        0.4,
                        partition=partition,
                        fact_topic=f["topic"],
                    )
                )
        return events

    def speakers_name(self, fact: dict, heard: str | None) -> str | None:
        """The speaker's name from a name fact, if what they said backs it up."""
        name = (fact.get("value") or "").strip()
        if not name and (found := NAMED.search(fact["fact"])):
            name = found.group(1).strip()
        name = name.title()
        if not name or not heard or name.lower() in self.own_names():
            return None  # no name, no words of theirs, or it's the brain's own name
        if not re.search(rf"\b{re.escape(name)}\b", heard, re.IGNORECASE):
            return None  # they didn't say it
        introduced = (m := NAME_INTRO.search(heard)) and m.group(1).title() == name
        if self.speaker and name != self.speaker and not introduced:
            return None  # it already knows who's talking; only an introduction changes that
        return name

    def flush(self) -> None:
        """Before sleep: learn from every exchange still waiting (slowly, offline)."""
        while self._exchanges:
            exchange = self._exchanges.popleft()
            try:
                model_facts = parse_facts(
                    self.lm.chat(FACTS_SYSTEM, self.prompt(exchange), 200)
                )
            except OSError, ValueError, KeyError:
                model_facts = []
            self.learn(self.combine(exchange, model_facts), exchange)

    def pending(self) -> list[SlowThought]:
        return [self._thought] if self._thought else []
