"""Chat with the brain in a Flet window.

    uv run brain-chat          desktop window
    uv run brain-chat --web    in the browser

Each message goes in through the body gateway as heard speech. The brain runs
ticks until the Language service answers out loud. Under every answer you can
open what crossed the bus on the way there.

Between messages the brain lives on its own time (see life.py): its mind
wanders, it keeps working on open questions, and after a quiet spell it falls
asleep. The pane on the left shows that inner life as it happens.
"""

import sys
import time

import flet as ft

from ..brain import Brain
from ..core.events import Event
from ..core.neuromod import LEVELS
from .export import export_markdown
from .life import ANSWERING, ASLEEP, AWAKE, Life

TOPIC_COLORS = {
    "percept": ft.Colors.BLUE,
    "feeling": ft.Colors.RED,
    "surprise": ft.Colors.AMBER,
    "recall": ft.Colors.GREEN,
    "plan": ft.Colors.PURPLE,
    "speech": ft.Colors.PRIMARY,
    "daydream": ft.Colors.TEAL,
    "idea": ft.Colors.INDIGO,
    "goal": ft.Colors.PURPLE,
    "fact": ft.Colors.CYAN,
}
STATE_LOOK = {  # icon and words for the inner-life status chip
    AWAKE: (ft.Icons.PSYCHOLOGY_OUTLINED, "Awake · its mind is free"),
    ANSWERING: (ft.Icons.CHAT_BUBBLE_OUTLINE, "Answering you"),
    ASLEEP: (ft.Icons.BEDTIME_OUTLINED, "Asleep · a message will wake it"),
}
INNER_TOPICS = (
    "daydream",
    "idea",
    "feeling",
    "recall",
    "goal",
    "surprise",
    "plan",
    "fact",
)
MUTED = ft.Colors.ON_SURFACE_VARIANT
MONO = "monospace"

Ticks = list[tuple[int, list[Event]]]


def bus_trace(ticks: Ticks) -> ft.Column:
    """One line per broadcast event: tick, source, topic, content."""
    lines = []
    for tick, events in ticks:
        if not events:
            lines.append(
                ft.Text(f"t{tick:02}  (quiet)", font_family=MONO, size=12, color=MUTED)
            )
        for e in events:
            lines.append(
                ft.Text(
                    size=12,
                    font_family=MONO,
                    selectable=True,
                    spans=[
                        ft.TextSpan(
                            f"t{tick:02}  {e.source:>10} ", ft.TextStyle(color=MUTED)
                        ),
                        ft.TextSpan(
                            f"{e.topic:<12} ",
                            ft.TextStyle(
                                color=TOPIC_COLORS.get(e.topic, MUTED),
                                weight=ft.FontWeight.W_600,
                            ),
                        ),
                        ft.TextSpan(f"{e.content}  ({e.salience:.2f})"),
                    ],
                )
            )
    return ft.Column(lines, spacing=2)


def trace_tile(title: str, ticks: Ticks) -> ft.ExpansionTile:
    return ft.ExpansionTile(
        title=ft.Text(title, size=12, color=MUTED),
        controls=[bus_trace(ticks)],
        dense=True,
        tile_padding=ft.Padding.symmetric(horizontal=4),
        controls_padding=ft.Padding.only(left=4, bottom=8),
        expanded_cross_axis_alignment=ft.CrossAxisAlignment.START,
        shape=ft.RoundedRectangleBorder(radius=8),
        collapsed_shape=ft.RoundedRectangleBorder(radius=8),
    )


def bubble(text: str, mine: bool) -> ft.Container:
    return ft.Container(
        ft.Text(
            text,
            selectable=True,
            size=15,
            color=ft.Colors.ON_PRIMARY_CONTAINER if mine else None,
        ),
        bgcolor=ft.Colors.PRIMARY_CONTAINER
        if mine
        else ft.Colors.SURFACE_CONTAINER_HIGHEST,
        padding=ft.Padding.symmetric(horizontal=14, vertical=10),
        border_radius=ft.BorderRadius.all(16),
    )


def note(text: str) -> ft.Text:
    return ft.Text(text, size=13, italic=True, color=MUTED)


def count_events(ticks: Ticks) -> str:
    n = sum(len(events) for _, events in ticks)
    return f"{n} event{'s' if n != 1 else ''} over {len(ticks)} tick{'s' if len(ticks) != 1 else ''}"


class ChatApp:
    def __init__(
        self,
        page: ft.Page,
        brain: Brain,
        clipboard: ft.Clipboard | None = None,
        life: Life | None = None,
    ) -> None:
        self.page = page
        self.brain = brain
        self.clipboard = clipboard
        self.life = life or Life(brain)
        self.life.on_change = self.on_life
        self.log: list[dict] = []  # every turn, for export
        self._confirming = False  # the erase dialog is open

        self.messages = ft.ListView(
            expand=True,
            spacing=12,
            auto_scroll=True,
            padding=ft.Padding.symmetric(horizontal=20, vertical=16),
        )
        self.input = ft.TextField(
            hint_text="Say something to the brain",
            autofocus=True,
            expand=True,
            multiline=True,
            shift_enter=True,
            min_lines=1,
            max_lines=5,
            border_radius=ft.BorderRadius.all(20),
            on_submit=self.send,
        )
        self.levels = {
            name: ft.Slider(
                value=0.5,
                min=0.0,
                max=1.0,
                divisions=100,
                label="{value}",
                on_change=self.nudge(name),
                on_change_end=self.nudged(name),
                tooltip=f"Drag to set {name}",
            )
            for name in LEVELS
        }
        self.level_text = {
            name: ft.Text(size=12, color=MUTED, font_family=MONO)
            for name in self.levels
        }
        self.freeze = ft.Switch(
            label="Freeze",
            value=False,
            on_change=self.toggle_freeze,
            tooltip="Stop the brain changing these levels itself",
        )
        self.freeze_note = ft.Text(size=12, color=MUTED)
        self.memory_text = ft.Text(size=13)
        self.goal_text = ft.Text(size=15)
        self.goal_note = ft.Text(size=12, color=MUTED)
        self.inner = ft.ListView(
            expand=True,
            spacing=10,
            auto_scroll=True,
            padding=ft.Padding.only(left=16, right=12, bottom=16),
        )
        self.state_icon = ft.Icon(STATE_LOOK[AWAKE][0], size=18)
        self.state_text = ft.Text(
            STATE_LOOK[AWAKE][1], size=13, weight=ft.FontWeight.W_600
        )

    # ---- layout -------------------------------------------------------

    def build(self) -> ft.Control:
        chat = ft.Column(
            expand=True,
            spacing=0,
            controls=[
                self.messages,
                ft.Container(
                    ft.Row(
                        [
                            self.input,
                            ft.IconButton(
                                ft.Icons.SEND_ROUNDED,
                                tooltip="Send",
                                on_click=self.send,
                            ),
                        ],
                        vertical_alignment=ft.CrossAxisAlignment.END,
                    ),
                    padding=ft.Padding.only(left=16, right=12, top=8, bottom=16),
                ),
            ],
        )
        return ft.Row(
            expand=True,
            spacing=0,
            vertical_alignment=ft.CrossAxisAlignment.STRETCH,
            controls=[
                self.inner_pane(),
                ft.VerticalDivider(width=1),
                chat,
                ft.VerticalDivider(width=1),
                self.side_panel(),
            ],
        )

    def inner_pane(self) -> ft.Container:
        heading = ft.Text(
            "INNER LIFE", size=11, weight=ft.FontWeight.W_600, color=MUTED
        )
        return ft.Container(
            width=300,
            content=ft.Column(
                spacing=0,
                expand=True,
                controls=[
                    ft.Container(
                        padding=ft.Padding.only(left=16, right=16, top=20, bottom=12),
                        content=ft.Column(
                            [
                                heading,
                                ft.Row([self.state_icon, self.state_text], spacing=8),
                                ft.Text(
                                    f"Between messages its mind wanders. After {self.life.sleep_after:.0f} s "
                                    "without a message it falls asleep.",
                                    size=12,
                                    color=MUTED,
                                ),
                            ],
                            spacing=8,
                        ),
                    ),
                    self.inner,
                ],
            ),
        )

    def side_panel(self) -> ft.Container:
        heading = lambda text: ft.Text(
            text.upper(), size=11, weight=ft.FontWeight.W_600, color=MUTED
        )
        level_rows = []
        for name, bar in self.levels.items():
            level_rows.append(
                ft.Column(
                    [
                        ft.Row(
                            [
                                ft.Text(name.capitalize(), size=13),
                                self.level_text[name],
                            ],
                            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        ),
                        bar,
                    ],
                    spacing=0,
                )
            )
        return ft.Container(
            width=270,
            padding=20,
            content=ft.Column(
                scroll=ft.ScrollMode.AUTO,
                spacing=24,
                controls=[
                    ft.Column(
                        [heading("On its mind"), self.goal_text, self.goal_note],
                        spacing=6,
                    ),
                    ft.Column(
                        [
                            ft.Row(
                                [heading("Neuromodulators"), self.freeze],
                                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            ),
                            *level_rows,
                            self.freeze_note,
                            ft.Text(
                                "Dopamine sets the learning rate, noradrenaline alertness, serotonin patience.",
                                size=12,
                                color=MUTED,
                            ),
                        ],
                        spacing=8,
                    ),
                    ft.Column(
                        [
                            heading("Memory"),
                            self.memory_text,
                            ft.Text(self.brain.describe(), size=12, color=MUTED),
                            ft.TextButton(
                                "Forget everything",
                                icon=ft.Icons.DELETE_FOREVER_OUTLINED,
                                icon_color=ft.Colors.ERROR,
                                style=ft.ButtonStyle(color=ft.Colors.ERROR),
                                on_click=self.ask_forget,
                                tooltip="Erase all memories and learning; keep only its seed reactions",
                            ),
                        ],
                        spacing=6,
                    ),
                    ft.Column(
                        spacing=8,
                        controls=[
                            ft.Button(
                                "Sleep now",
                                icon=ft.Icons.BEDTIME_OUTLINED,
                                on_click=self.sleep,
                                tooltip="Consolidate the day into the knowledge store without waiting",
                            ),
                            ft.Button(
                                "Copy for Claude",
                                icon=ft.Icons.CONTENT_COPY,
                                on_click=self.export,
                                tooltip="Copy the conversation, bus traces and current state as Markdown",
                            ),
                        ],
                    ),
                ],
            ),
        )

    def refresh_panel(self) -> None:
        goal = self.brain.executive.goal
        self.goal_text.value = goal.describe() if goal else "Nothing yet"
        others = len(self.brain.executive.goals) - (1 if goal else 0)
        self.goal_note.value = (
            f"Urgency {goal.urgency:.2f}"
            + (
                f", plus {others} other goal{'s' if others != 1 else ''}"
                if others
                else ""
            )
            if goal
            else "Goals form from what it feels and remembers."
        )
        for name, slider in self.levels.items():
            value = getattr(self.brain.mods, name)
            slider.value = round(value, 2)
            self.level_text[name].value = f"{value:.2f}"
        self.freeze.value = self.brain.mods.frozen
        self.freeze_note.value = (
            "Frozen. The brain can't change these, but you can."
            if self.brain.mods.frozen
            else "The brain adjusts these itself. Drag a slider to nudge it."
        )
        episodes = len(self.brain.episodic.log.all())
        sets = len(self.brain.knowledge.index)
        parts = self.brain.knowledge.index.partitions()
        known = ", ".join(
            f"{'itself' if p == 'self' else p.removeprefix('person:')} ({n})"
            for p, n in sorted(parts.items())
        )
        self.memory_text.value = (
            f"{episodes} episodes in the episodic log\n{sets} memories in the knowledge store\n"
            f"Facts about: {known or 'nobody yet'}"
        )

    # ---- actions ------------------------------------------------------

    def nudge(self, name: str):
        """While dragging: set the level and show it, without logging every step."""

        def handler(e: ft.Event) -> None:
            self.brain.mods.set(name, e.control.value)
            self.level_text[name].value = f"{getattr(self.brain.mods, name):.2f}"
            self.page.update()

        return handler

    def nudged(self, name: str):
        """When the drag ends: note it in the conversation, so the trace makes sense."""

        def handler(e: ft.Event) -> None:
            self.brain.mods.set(name, e.control.value)
            self.add_note(f"You set {name} to {getattr(self.brain.mods, name):.2f}.")
            self.refresh_panel()
            self.page.update()

        return handler

    def toggle_freeze(self, e: ft.Event) -> None:
        self.brain.mods.frozen = bool(e.control.value)
        self.add_note(
            "You froze the neuromodulators at "
            + ", ".join(f"{n} {getattr(self.brain.mods, n):.2f}" for n in LEVELS)
            + "."
            if self.brain.mods.frozen
            else "You unfroze the neuromodulators. The brain modulates itself again."
        )
        self.refresh_panel()
        self.page.update()

    async def send(self, e: ft.Event) -> None:
        text = (self.input.value or "").strip()
        if not text:
            return
        self.input.value = ""
        self.messages.controls.append(
            ft.Column(
                [bubble(text, mine=True)],
                horizontal_alignment=ft.CrossAxisAlignment.END,
            )
        )
        self.log.append({"kind": "you", "text": text})
        self.page.update()  # show the message at once; the brain answers in the background
        ticks = await self.life.hear(text)
        for tick, events in ticks:  # it may have spoken up at the same moment as you
            for ev in events:
                if ev.topic == "speech" and ev.data.get("spontaneous"):
                    self.add_unprompted(tick, ev)
        speech = next(
            (
                ev
                for _, events in ticks
                for ev in events
                if ev.topic == "speech" and not ev.data.get("spontaneous")
            ),
            None,
        )
        self.log.append(
            {
                "kind": "brain",
                "speech": speech.content if speech else None,
                "voice": speech.data.get("voice") if speech else None,
                "ticks": ticks,
            }
        )
        reply = (
            bubble(speech.content, mine=False)
            if speech
            else note(
                "No answer. Your words didn't make it onto the bus, or nothing came of them."
            )
        )
        voice = (
            " · templated reply"
            if speech and speech.data.get("voice") == "template" and self.brain.lm
            else ""
        )
        self.messages.controls.append(
            ft.Column(
                [
                    reply,
                    trace_tile(
                        f"What crossed the bus · {count_events(ticks)}{voice}", ticks
                    ),
                ],
                spacing=4,
                horizontal_alignment=ft.CrossAxisAlignment.START,
            )
        )
        self.show_state(self.life.state)
        self.refresh_panel()
        self.page.update()
        await self.input.focus()

    async def sleep(self, e: ft.Event) -> None:
        await self.life.sleep_now()  # on_life shows it

    def welcome(self) -> None:
        self.messages.controls.append(
            note(
                "This brain starts with no goals and no story. It only knows what it has perceived "
                "and remembered. Talk to it. It answers with whatever crosses its bus, and it learns "
                "from the conversation when it sleeps. Its inner life runs on the left."
            )
        )

    # ---- its own time ---------------------------------------------------

    def on_life(self, kind: str, payload) -> None:
        """Called by Life on the UI's event loop whenever the brain does something on its own."""
        if kind == "state":
            self.show_state(payload)
        elif kind == "thoughts":
            tick, events = payload
            for e in events:
                if e.topic in INNER_TOPICS:
                    self.add_inner(e.topic, e.content)
            self.add_background(tick, events)
            for e in events:
                if e.topic == "speech":  # it spoke up on its own
                    self.add_unprompted(tick, e)
            self.show_state(self.life.state)
            self.refresh_panel()
        elif kind == "slept":
            self.add_inner("sleep", f"Fell asleep: {payload}.")
            self.add_note(
                f"It fell asleep: {payload}. Its working memory of this conversation is gone."
            )
            self.refresh_panel()
        elif kind == "woke":
            self.add_inner("woke", "Woke up to answer you.")
            self.add_note("Your message woke it up.")
        self.page.update()

    def show_state(self, state: str) -> None:
        icon, words = STATE_LOOK[state]
        if state == AWAKE and self.brain.language.awaiting_reply:
            words = "Awake · waiting for your answer"
        self.state_icon.icon, self.state_text.value = icon, words

    def add_unprompted(self, tick: int, speech: Event) -> None:
        """Something it said without being asked: a brain bubble in the chat."""
        self.messages.controls.append(
            ft.Column(
                [
                    bubble(speech.content, mine=False),
                    ft.Text("unprompted", size=11, italic=True, color=MUTED),
                ],
                spacing=2,
                horizontal_alignment=ft.CrossAxisAlignment.START,
            )
        )
        self.log.append(
            {
                "kind": "brain",
                "speech": speech.content,
                "voice": speech.data.get("voice"),
                "spontaneous": True,
            }
        )

    def add_inner(self, topic: str, text: str) -> None:
        color = TOPIC_COLORS.get(topic, MUTED)
        self.inner.controls.append(
            ft.Column(
                spacing=2,
                controls=[
                    ft.Text(
                        spans=[
                            ft.TextSpan(
                                time.strftime("%H:%M:%S") + "  ",
                                ft.TextStyle(color=MUTED, size=11),
                            ),
                            ft.TextSpan(
                                topic,
                                ft.TextStyle(
                                    color=color, size=11, weight=ft.FontWeight.W_600
                                ),
                            ),
                        ],
                        font_family=MONO,
                    ),
                    ft.Text(text, size=13, selectable=True),
                ],
            )
        )
        del self.inner.controls[:-200]  # keep the pane light

    def add_background(self, tick: int, events: list[Event]) -> None:
        """Log the brain's own activity for export, merging a run of quiet-time ticks into one entry."""
        if (
            self.log
            and self.log[-1]["kind"] == "thoughts"
            and self.log[-1].get("background")
        ):
            self.log[-1]["ticks"].append((tick, events))
        else:
            self.log.append(
                {
                    "kind": "thoughts",
                    "text": "On its own, between messages:",
                    "ticks": [(tick, events)],
                    "background": True,
                }
            )

    def add_note(self, text: str) -> None:
        self.messages.controls.append(note(text))
        self.log.append({"kind": "note", "text": text})

    def add_thoughts(self, text: str, quiet_text: str, ticks) -> None:
        """Ticks with no input (waking up, wandering): a note plus the trace."""
        if any(events for _, events in ticks):
            self.messages.controls.append(
                ft.Column(
                    [note(text), trace_tile(f"Show · {count_events(ticks)}", ticks)],
                    spacing=2,
                )
            )
            self.log.append({"kind": "thoughts", "text": text, "ticks": ticks})
        elif quiet_text:
            self.add_note(quiet_text)

    def ask_forget(self, e: ft.Event) -> None:
        if self._confirming:
            return  # the dialog is already open (a double click)
        self._confirming = True
        self.page.show_dialog(
            ft.AlertDialog(
                modal=True,
                title=ft.Text("Erase its memory?"),
                content=ft.Text(
                    "This deletes every episode and memory this brain has stored, and resets everything "
                    "it has learned: goals, conditioning, the critic and policy, working memory and "
                    "neuromodulator levels. Only its seed reactions remain. This can't be undone.\n\n"
                    "The conversation on screen stays, so you can still copy it."
                ),
                actions=[
                    ft.TextButton("Cancel", on_click=self.cancel_forget),
                    ft.FilledButton(
                        "Erase memory",
                        on_click=self.forget,
                        style=ft.ButtonStyle(
                            bgcolor=ft.Colors.ERROR, color=ft.Colors.ON_ERROR
                        ),
                    ),
                ],
                actions_alignment=ft.MainAxisAlignment.END,
            )
        )
        self.page.update()

    def cancel_forget(self, e: ft.Event) -> None:
        self._confirming = False
        self.page.pop_dialog()
        self.page.update()

    async def forget(self, e: ft.Event) -> None:
        self._confirming = False
        self.page.pop_dialog()
        await self.life.exclusive(self.brain.forget_everything)
        self.life.restart()
        self.add_note(
            "You erased its memory. Only its seed reactions remain; it no longer knows anything "
            "that happened before this point. Its tick count starts again at t00."
        )
        self.refresh_panel()
        self.page.update()

    async def export(self, e: ft.Event) -> None:
        text = await self.life.exclusive(export_markdown, self.brain, self.log)
        try:
            await self.clipboard.set(text)
            message = f"Copied {len(text.splitlines())} lines. Paste them into a chat with Claude."
        except Exception as exc:  # noqa: BLE001 - any clipboard failure should become a message, not a crash
            message = f"Couldn't copy to the clipboard ({exc}). Try again, or check the app has clipboard access."
        self.page.show_dialog(ft.SnackBar(ft.Text(message)))
        self.page.update()


def app(page: ft.Page) -> None:
    page.title = "Brain chat"
    page.padding = 0
    page.theme_mode = ft.ThemeMode.SYSTEM
    page.theme = ft.Theme(color_scheme_seed=ft.Colors.INDIGO)
    page.dark_theme = ft.Theme(color_scheme_seed=ft.Colors.INDIGO)
    page.window.width, page.window.height = 1380, 800

    clipboard = ft.Clipboard()
    page.services.append(clipboard)

    # name="chat" keeps this brain's memories in Redis and Qdrant between sessions.
    chat = ChatApp(page, Brain(name="chat"), clipboard)
    chat.welcome()
    chat.refresh_panel()
    page.add(chat.build())
    page.run_task(
        chat.life.run
    )  # its own time: wandering, then sleep after a quiet spell


def main() -> None:
    view = ft.AppView.WEB_BROWSER if "--web" in sys.argv else ft.AppView.FLET_APP
    ft.run(app, view=view)
