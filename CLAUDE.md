# brain-project

A model of the mind built as microservices around a global workspace bus.
README.md has the design; read it before changing how services behave.

## Keep the docs and the whiteboard current

Any change to the design or the code is done only when all of these match it:

1. **README.md.** Update the sections the change touches: services table, bus,
   storage, design rules, deliberate shortcuts, run steps, layout. Add a new
   shortcut to "Deliberate shortcuts" whenever you take one.
2. **The service's README.md** in `src/brain_project/services/<name>/`, when
   you change what a service listens to, publishes, keeps or tunes.
3. **The whiteboard:** https://claude.ai/artifact/KeiexiVkPJY8wfVEPfoYnQ ("Brain Microservices").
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

## No given context

Never give the brain goals, a persona, background or situational context in
code, prompts or defaults. Everything it thinks about must come from its own
perceptions and memories. LM prompts may contain only what crossed the bus and
what came from memory. The amygdala seed sentences and the stance priors are
innate reactions and are the only exception; keep them situation-neutral.

## Lint and format

Always check and format the whole repo with ruff before finishing any change,
not just the files you touched: `uv run ruff check --fix .` then
`uv run ruff format .`, and fix anything ruff still reports. A change isn't done
while `uv run ruff check .` or `uv run ruff format --check .` fails.

## Commands

```sh
uv run ruff check --fix . && uv run ruff format .                  # lint and format everything
uv run brain-project                                              # two-day demo
uv run brain-chat                                                 # Flet chat window (--web for browser)
BRAIN_LM=off uv run python -m unittest discover -s tests          # in-process stores, no LM
docker compose up -d                                              # Qdrant + Redis + Ollama (pulls the model)
BRAIN_LM=off BRAIN_STORES=docker uv run python -m unittest discover -s tests   # also the container tests
```

Keep tests deterministic: they use real embeddings (fastembed, cached in
~/.cache/fastembed) but never the real LM. Use `FakeLM` or the stub Ollama
server in tests/test_models.py. Thresholds depend on the embedder; recalibrate
them on real sentences when changing models.

Python 3.14, managed with uv. Add dependencies with `uv add`.
