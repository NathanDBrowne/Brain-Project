# brain-project

A model of the mind built as microservices around a global workspace bus.
README.md has the design; read it before changing how services behave.

## Keep the docs and the whiteboard current

Any change to the design or the code is done only when both of these match it:

1. **README.md.** Update the sections the change touches: services table, bus,
   storage, design rules, deliberate shortcuts, run steps, layout. Add a new
   shortcut to "Deliberate shortcuts" whenever you take one.
2. **The whiteboard:** https://claude.ai/artifact/KeiexiVkPJY8wfVEPfoYnQ ("Brain Microservices").
   It shows the services, the bus, the attention gate, neuromodulators, design rules
   and where the analogy breaks. Change it when a service, connection,
   storage backend or design rule is added, removed or renamed. Code-only changes
   inside an existing service usually don't need a board change.

How to update the board:
- Write through the `ArtifactData` tool on the board's URL, following the
  Whiteboard type's instructions.
- Read `board/meta` and all `elements` first, because people may have edited it.
  Pin every write with `if_version`.
- Change only what the update needs, in place. Keep existing ids and layout,
  never rebuild the board, and keep its colours: blue for processing
  services, green for memory and value services, peach for the bus, white for
  everything outside the mind.
- If the board can't be reached, say so and list what still needs changing on it.

When you finish, say in one line what you changed in the README and on the board,
or that neither needed changing.

## Commands

```sh
uv run brain-project                                              # two-day demo
uv run python -m unittest discover -s tests                       # in-process stores only
docker compose up -d                                              # Qdrant + Redis
BRAIN_STORES=docker uv run python -m unittest discover -s tests   # also the container tests
```

Python 3.14, managed with uv. Add dependencies with `uv add`.
