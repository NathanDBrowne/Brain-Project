"""Turn a chat session into Markdown that another model (or person) can read.

The chat records each turn as a plain dict. export_markdown() lays them out
with a short explanation of how to read the bus traces, the brain's state at
export time, and the conversation with every trace inline.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ..core.events import Event

Ticks = list[tuple[int, list[Event]]]

# Event data worth showing in a trace line, in this order.
DETAIL_KEYS = (
    "source",
    "surprise",
    "threat",
    "pleasure",
    "delta",
    "stance",
    "confidence",
    "similarity",
    "voice",
)

ABOUT = """\
This is a conversation with an experimental "brain" built as microservices around a
global workspace bus. Each tick, services publish events; an attention gate lets about
four onto the bus, and every service sees what got through. Services and their models:
Perception (sentence embeddings + a predictor; salience = surprise), Valuation (a small
threat/reward classifier and a temporal-difference critic whose error is dopamine),
Executive (forms goals from feelings, memories, and questions or requests put to it; picks a
stance with a small policy), Deliberation (a small local LM that works out an answer or idea
for an open question), Language and Self-model (the same LM; Language only sees what crossed
the bus), Episodic memory (Redis), Knowledge store (Qdrant). It is given no goals or persona:
everything comes from its memories.

Trace lines read: tick, source service > topic, content, (salience at the gate), [details].
Topics: percept (input), feeling (threat or fondness, felt or remembered), surprise
(reward prediction error, delta = RPE), goal (something to work out), plan (Executive's
stance), recall (up to three memories surfacing), idea (Deliberation's answer or idea),
inner_speech, facts (what it knows about itself and people, from its memory partitions), fact
(something it just learned and filed in a partition), daydream (Self-model replay), speech (the reply, or something it said unprompted;
the brain may speak without being asked, and prefers to wait when it has asked you something).
Neuromodulators: DA dopamine (learning rate), NA noradrenaline (alertness), 5HT serotonin (patience)."""


def trace_line(tick: int, e: Event) -> str:
    details = [
        f"{k}={e.data[k]}" for k in DETAIL_KEYS if e.data.get(k) not in (None, "")
    ]
    extra = f"  [{', '.join(details)}]" if details else ""
    return f"t{tick:02} {e.source:>10} > {e.topic:<12} {e.content}  ({e.salience:.2f}){extra}"


def trace_block(ticks: Ticks) -> str:
    lines = []
    for tick, events in ticks:
        lines += [trace_line(tick, e) for e in events] or [f"t{tick:02} (quiet)"]
    return "```text\n" + "\n".join(lines) + "\n```"


def state_section(brain: Any) -> list[str]:
    ex, mods = brain.executive, brain.mods
    goal = ex.goal
    lines = ["## State at export", ""]
    if goal:
        lines.append(f"- On its mind: {goal.describe()} (urgency {goal.urgency:.2f})")
        others = [g for g in ex.goals if g is not goal]
        for g in others:
            lines.append(f"  - also: {g.describe()} (urgency {g.urgency:.2f})")
    else:
        lines.append("- On its mind: nothing yet")
    lines.append(
        f"- Neuromodulators: DA {mods.dopamine:.2f}, NA {mods.noradrenaline:.2f}, "
        f"5HT {mods.serotonin:.2f}" + (" (frozen by the user)" if mods.frozen else "")
    )
    lines.append(
        f"- Memory: {len(brain.episodic.log.all())} episodes in the episodic log, "
        f"{len(brain.knowledge.index)} memories in the knowledge store"
    )
    parts = brain.knowledge.index.partitions()
    speaker = getattr(brain, "semantic", None) and brain.semantic.speaker
    lines.append(f"- Talking with: {speaker or 'someone who has not said their name'}")
    if parts:
        lines.append("- What it knows, by partition:")
        for partition in sorted(parts):
            label = (
                "itself" if partition == "self" else partition.removeprefix("person:")
            )
            for m in brain.knowledge.index.facts(partition, 20):
                lines.append(f"  - {label} / {m.topic}: {m.text}")
    else:
        lines.append("- What it knows, by partition: nothing yet")
    lines.append(f"- Ticks so far: {brain.tick}")
    lines.append(f"- {brain.describe()}")
    return lines


def export_markdown(brain: Any, log: list[dict], now: datetime | None = None) -> str:
    now = now or datetime.now()
    out = [
        "# Brain chat export",
        "",
        f"Exported {now:%Y-%m-%d %H:%M}.",
        "",
        "## How to read this",
        "",
        ABOUT,
        "",
    ]
    out += state_section(brain) + ["", "## Conversation", ""]
    if not log:
        out.append("_(nothing happened yet)_")
    for entry in log:
        kind = entry["kind"]
        if kind == "you":
            out += [f"**You:** {entry['text']}", ""]
        elif kind == "brain":
            if entry.get("speech"):
                voice = {"lm": "language model", "template": "template"}.get(
                    entry.get("voice"), ""
                )
                label = (
                    "**Brain** _(unprompted)_:"
                    if entry.get("spontaneous")
                    else "**Brain:**"
                )
                out.append(
                    f"{label} {entry['speech']}" + (f"  _({voice})_" if voice else "")
                )
            else:
                out.append(
                    "**Brain:** _(no answer: the words didn't reach the bus, or nothing came of them)_"
                )
            out += ["", trace_block(entry["ticks"]), ""] if entry.get("ticks") else [""]
        elif kind == "thoughts":
            out += [f"_{entry['text']}_", ""]
            if entry.get("ticks"):
                out += [trace_block(entry["ticks"]), ""]
        elif kind == "note":
            out += [f"_{entry['text']}_", ""]
    return "\n".join(out).rstrip() + "\n"
