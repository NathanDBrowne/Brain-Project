"""Runs a brain in real time, alongside whatever is talking to it.

When it isn't answering anything, its attention is released and it keeps
ticking on its own: Self-model replays and imagines, Deliberation keeps working
on open questions, and remembered feelings come and go. After a quiet spell
with no message to answer it falls asleep, which consolidates the day, and the
next message wakes it.

The brain itself is single-threaded. Every call into it runs in a worker thread
(so a UI stays responsive while the language model thinks) behind one lock, so
answering a message and a background tick never overlap. A background tick that
finds the brain busy is simply skipped.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from collections.abc import Callable
from typing import Any

from ..brain import Brain
from ..core.events import Event

AWAKE, ANSWERING, ASLEEP = "awake", "answering", "asleep"


class Life:
    def __init__(
        self,
        brain: Brain,
        tick_seconds: float = 1.0,
        sleep_after: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_change: Callable[[str, Any], None] | None = None,
    ) -> None:
        """on_change(kind, payload) is called on the caller's event loop with:
        ("state", state), ("thoughts", (tick, events)), ("slept", report) or ("woke", None)."""
        self.brain = brain
        self.tick_seconds = tick_seconds
        self.sleep_after = (
            sleep_after
            if sleep_after is not None
            else float(os.environ.get("BRAIN_SLEEP_AFTER", "60"))
        )
        self.clock = clock
        self.on_change = on_change or (lambda kind, payload: None)
        self.state = AWAKE
        self.state_since = clock()
        self.last_answered = clock()  # quiet time is counted from here
        self._lock = threading.Lock()
        # Attention handed back to the brain since the last message
        self._released = False
        self._running = False

    # ---- talking to it -------------------------------------------------

    async def hear(self, text: str) -> list[tuple[int, list[Event]]]:
        """Answer a message. Wakes the brain if it's asleep; waits for a background tick to finish."""
        if self.state == ASLEEP:
            self.on_change("woke", None)
        self._set(ANSWERING)
        try:
            ticks = await asyncio.to_thread(self._exclusive, self.brain.hear, text)
        finally:
            self.last_answered = self.clock()
            self._released = False
            self._set(AWAKE)
        return ticks

    async def sleep_now(self) -> str:
        report = await asyncio.to_thread(self._exclusive, self.brain.sleep)
        self._set(ASLEEP)
        self.on_change("slept", report)
        return report

    def restart(self) -> None:
        """After the brain was reset (memory erased): awake, with a fresh quiet period."""
        self.last_answered = self.clock()
        self._released = False
        self._set(AWAKE)

    async def exclusive(self, fn: Callable, *args):
        """Run fn(*args) with the brain to itself (exports, erasing memory, ...)."""
        return await asyncio.to_thread(self._exclusive, fn, *args)

    # ---- its own time ---------------------------------------------------

    async def run(self) -> None:
        """The background loop. Runs until stop()."""
        self._running = True
        while self._running:
            await asyncio.sleep(self.tick_seconds)
            await self.beat()

    def stop(self) -> None:
        self._running = False

    async def beat(self) -> None:
        """One step of its own time: sleep if it has been quiet long enough, otherwise let the mind wander."""
        if self.state != AWAKE:
            return
        if self.clock() - self.last_answered >= self.sleep_after:
            result = await asyncio.to_thread(self._try, self.brain.sleep)
            if result is not None:
                self._set(ASLEEP)
                self.on_change("slept", result)
            return
        result = await asyncio.to_thread(self._try, self._wander)
        if result and result[1]:
            if any(e.topic == "speech" for e in result[1]):
                self.last_answered = (
                    self.clock()
                )  # it spoke up: the conversation is still going
            self.on_change("thoughts", result)

    def _wander(self) -> tuple[int, list[Event]]:
        if (
            not self._released
        ):  # nothing to answer: attention goes back to the brain itself
            self.brain.release_attention()
            self._released = True
        tick = self.brain.tick
        return tick, self.brain.step()

    # ---- plumbing --------------------------------------------------------

    def _exclusive(self, fn: Callable, *args):
        with self._lock:
            return fn(*args)

    def _try(self, fn: Callable, *args):
        """Run fn if the brain is free right now; otherwise skip this beat."""
        if not self._lock.acquire(blocking=False):
            return None
        try:
            return fn(*args)
        finally:
            self._lock.release()

    def _set(self, state: str) -> None:
        if state != self.state:
            self.state, self.state_since = state, self.clock()
            self.on_change("state", state)
