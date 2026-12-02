import asyncio
import unittest
from datetime import datetime
from types import SimpleNamespace

from support import make_brain

from brain_project.app.chat import ChatApp
from brain_project.app.export import export_markdown


class FakeClipboard:
    def __init__(self):
        self.text = None

    async def set(self, value):
        self.text = value


class FakePage:
    def __init__(self):
        self.dialogs = []

    def update(self):
        pass

    def show_dialog(self, dialog):
        self.dialogs.append(dialog)


def chat_session():
    app = ChatApp(FakePage(), make_brain(), FakeClipboard())

    async def no_focus():
        pass

    app.input.focus = no_focus
    app.build()
    app.welcome()
    for text in ("The client hated the draft", "Thanks for the coffee"):
        app.input.value = text
        asyncio.run(app.send(None))
    app.nudged("noradrenaline")(SimpleNamespace(control=SimpleNamespace(value=0.8)))
    app.toggle_freeze(SimpleNamespace(control=SimpleNamespace(value=True)))
    app.life.last_answered = app.life.clock()  # not yet time to sleep
    for _ in range(12):  # its own time: the mind wanders
        asyncio.run(app.life.beat())
    return app


class ExportTests(unittest.TestCase):
    def test_markdown_has_state_conversation_and_traces(self):
        app = chat_session()
        md = export_markdown(app.brain, app.log, now=datetime(2026, 11, 30, 10, 30))
        self.assertTrue(
            md.startswith("# Brain chat export\n\nExported 2026-11-30 10:30.")
        )
        for expected in (
            "## How to read this",
            "## State at export",
            "sort out: The client hated the draft (urgency",
            "(frozen by the user)",
            "**You:** The client hated the draft",
            "**Brain:** That makes me uneasy.",
            "_(template)_",
            "valuation > feeling",
            "threat=0.",
            "_You set noradrenaline to 0.80._",
            "_You froze the neuromodulators at",
            "_On its own, between messages:_",
        ):
            self.assertIn(expected, md)
        self.assertEqual(
            md.count("```text"), md.count("```") // 2
        )  # every trace block is closed
        self.assertLess(
            md.index("**You:** The client hated the draft"),
            md.index("**You:** Thanks for the coffee"),
        )

    def test_button_copies_to_the_clipboard_and_confirms(self):
        app = chat_session()
        asyncio.run(app.export(None))
        self.assertIn("**You:** Thanks for the coffee", app.clipboard.text)
        self.assertIn("Copied", app.page.dialogs[-1].content.value)

    def test_clipboard_failure_is_reported(self):
        app = chat_session()

        class Broken:
            async def set(self, value):
                raise RuntimeError("no clipboard")

        app.clipboard = Broken()
        asyncio.run(app.export(None))
        self.assertIn("Couldn't copy", app.page.dialogs[-1].content.value)


if __name__ == "__main__":
    unittest.main()
