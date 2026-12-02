"""Word-level helpers the services share: concepts, speech acts and memory sources."""

from __future__ import annotations

import re

from ..core.events import Event

STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "about",
    "into",
    "from",
    "this",
    "that",
    "are",
    "was",
    "his",
    "her",
    "its",
    "out",
    "says",
    "is",
    "on",
    "in",
    "a",
    "an",
    "of",
    "to",
}


def concepts(text: str) -> list[str]:
    words = re.findall(r"[a-z']+", text.lower())
    return list(dict.fromkeys(w for w in words if len(w) > 2 and w not in STOPWORDS))


QUESTION_WORDS = {"what", "who", "why", "how", "when", "where", "which", "whose"}
AUXILIARIES = {
    "do",
    "does",
    "did",
    "are",
    "is",
    "am",
    "can",
    "could",
    "would",
    "will",
    "shall",
    "should",
    "have",
    "has",
    "may",
    "might",
    "was",
    "were",
}
REQUEST_OPENERS = (
    "let's",
    "lets ",
    "let us",
    "tell me",
    "please",
    "go on",
    "update me",
    "come up",
    "give me",
    "show me",
    "explain",
    "describe",
    "think of",
    "suggest",
    "try ",
    "pick ",
    "choose ",
    "name ",
)


def speech_act(text: str) -> str:
    """'question', 'request' or 'statement'. A rough stand-in for what language areas parse."""
    t = text.strip().lower()
    words = re.findall(r"[a-z']+", t)
    if t.endswith("?") or (
        words
        and (
            words[0] in QUESTION_WORDS
            or (
                words[0] in AUXILIARIES
                and len(words) > 2
                and words[1] in ("you", "we", "i")
            )
        )
    ):
        return "question"
    if t.startswith(REQUEST_OPENERS) or "shall we" in t:
        return "request"
    return "statement"


def source_of(event: Event) -> str:
    """Where an experience came from, for source monitoring."""
    if event.topic == "percept":
        return "heard" if event.data.get("modality") == "speech" else "seen"
    return {"speech": "said", "daydream": "imagined", "feeling": "felt"}.get(
        event.topic, "thought"
    )


def attributed(text: str, source: str) -> str:
    """A memory as the language model should be told it: second person, with its source."""
    return {
        "heard": f'a person said to you: "{text}"',
        "seen": f"you saw: {text}",
        "said": f'you said: "{text}"',
        "imagined": f"you imagined: {text}",
    }.get(source, f"you remember: {text}")


def recollection(text: str, source: str) -> str:
    """A memory in the brain's own words, for templated speech."""
    return {
        "heard": f'what a person said, "{text}"',
        "said": f'what I said, "{text}"',
        "imagined": f"something I imagined: {text}",
    }.get(source, text)
