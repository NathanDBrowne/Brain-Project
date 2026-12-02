"""The small local language model, served by Ollama.

Calls run in a background thread and come back as SlowThoughts: the brain
keeps ticking, and the result is used no earlier than a set tick. If the model
is missing, slow or fails, the service that asked uses its template instead.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_for
from dataclasses import dataclass, field

DEFAULT_MODEL = "qwen2.5:3b"


@dataclass
class SlowThought:
    future: Future[str] | None
    ready_at: int  # the first tick its result may be used
    fallback: str  # what to say if the model doesn't come through
    abandoned: bool = field(default=False)

    def ready(self, tick: int) -> bool:
        return tick >= self.ready_at and (
            self.future is None or self.future.done() or self.abandoned
        )

    def wait(self, timeout: float) -> None:
        if self.future is not None and not self.future.done():
            wait_for([self.future], timeout=timeout)
            if not self.future.done():
                self.abandoned = True

    def text(self) -> tuple[str, str]:
        """(text, voice), where voice is "lm" or "template"."""
        if self.future is None or self.abandoned or not self.future.done():
            return self.fallback, "template"
        try:
            result = self.future.result()
        except (
            OSError,
            ValueError,
            KeyError,
        ):  # unreachable, timed out, or a malformed reply
            return self.fallback, "template"
        return (result, "lm") if result else (self.fallback, "template")


def clean(text: str, limit: int = 320) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = " ".join(text.split()).strip().strip('"').strip()
    return text[:limit].rsplit(" ", 1)[0] + "…" if len(text) > limit else text


def first_sentences(text: str, n: int) -> str:
    """Keep at most n sentences."""
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    return " ".join(parts[:n]).strip()


class LocalLM:
    def __init__(self, url: str, model: str, timeout: float = 60.0) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lm")

    def describe(self) -> str:
        return f"{self.model} via Ollama"

    def think(
        self,
        system: str,
        prompt: str,
        ready_at: int,
        fallback: str,
        max_tokens: int = 90,
    ) -> SlowThought:
        return SlowThought(
            self._pool.submit(self.chat, system, prompt, max_tokens), ready_at, fallback
        )

    def chat(self, system: str, prompt: str, max_tokens: int = 90) -> str:
        body = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": 0.7, "num_predict": max_tokens},
        }
        req = urllib.request.Request(
            f"{self.url}/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return clean(json.load(resp)["message"]["content"])

    def installed_models(self) -> list[str]:
        with urllib.request.urlopen(f"{self.url}/api/tags", timeout=2) as resp:
            return [m["name"] for m in json.load(resp).get("models", [])]


def open_lm(mode: str | None = None) -> LocalLM | None:
    """Connect to Ollama, or return None so services use their templates.

    mode: "ollama" (require it), "off" (never use it) or "auto" (use it if
    reachable and the model is pulled). Defaults to $BRAIN_LM, then "auto".
    """
    mode = mode or os.environ.get("BRAIN_LM", "auto")
    if mode not in ("auto", "ollama", "off"):
        raise ValueError(f"BRAIN_LM must be auto, ollama or off, not {mode!r}")
    if mode == "off":
        return None
    lm = LocalLM(
        os.environ.get("BRAIN_OLLAMA_URL", "http://localhost:11434"),
        os.environ.get("BRAIN_LM_MODEL", DEFAULT_MODEL),
        float(os.environ.get("BRAIN_LM_TIMEOUT", "60")),
    )
    try:
        installed = lm.installed_models()
        if lm.model not in installed and f"{lm.model}:latest" not in installed:
            raise LookupError(
                f"model {lm.model} isn't pulled (have: {', '.join(installed) or 'none'}). "
                f"Run `docker compose up -d` and wait for ollama-pull to finish."
            )
        return lm
    except Exception as exc:
        if mode == "ollama":
            raise RuntimeError(f"Can't use Ollama at {lm.url}: {exc}") from exc
        return None
