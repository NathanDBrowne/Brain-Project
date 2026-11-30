# brain-project

A model of the mind built as microservices. It covers only the brain's
mind-level functions: thought, memory, emotion, language and a sense of self.
Everything that exists just to run the body (breathing, heart rate, balance,
movement) sits behind one gateway and counts as an outside system.

Whiteboard of the design: https://claude.ai/artifact/KeiexiVkPJY8wfVEPfoYnQ

## Run it

```sh
docker compose up -d        # Qdrant (knowledge store) and Redis (episodic memory)
uv run brain-project        # two-day demo, printed tick by tick
```

The memory services use the containers when they're reachable and fall back to
in-process stores when they aren't, so the demo also runs without Docker. The
first line of output says which one it's using. Set `BRAIN_STORES` to `docker`
to require the containers, or `memory` to never use them. `BRAIN_REDIS_URL` and
`BRAIN_QDRANT_URL` point at other hosts. The demo wipes its own `demo` data at
the start of each run.

```sh
uv run python -m unittest discover -s tests                      # in-process only
BRAIN_STORES=docker uv run python -m unittest discover -s tests  # also the container tests
docker compose down -v      # stop the containers and erase what the brain learned
```

The demo feeds in a short script. On day 1 the report is on screen, a bird
lands outside, Sam walks in annoyed about the deadline, then brings coffee.
After a night's sleep, day 2 has Sam walking in again. Each output line shows
what made it onto the bus that tick and the neuromodulator levels.

## Design

### Services

| Service | Stands in for | Job |
|---|---|---|
| Perception | association cortex | Turns raw input into meaningful events. Repeats get duller (habituation). |
| Executive | prefrontal cortex | Holds goals and makes plans. Adds weight for or against events but never commands. |
| Language | Broca's and Wernicke's areas | Puts plans and recollections into words. Its output, sent back onto the bus, is the inner voice. |
| Self-model | default mode network | When nothing is going on, replays recent salient events. |
| Episodic memory | hippocampus | Append-only log of everything that was broadcast, with when it happened and how salient it was. |
| Knowledge store | temporal cortex | Slow-changing graph of which concepts go together. Suggests associations when a concept shows up. |
| Valuation | amygdala, orbitofrontal cortex, dopamine | Scores events for threat and reward. Sends "better or worse than expected" signals that drive learning. |
| Sleep jobs | sleep consolidation | Offline batch job. Replays the day's log into the knowledge store, then prunes weak episodes and links. |

### The bus

The bus is based on global workspace theory: whatever gets broadcast to every
service at once is what the system is "conscious" of. It holds about four
items per tick. An attention gate (thalamus and salience network) scores each
candidate using its own bid plus adjustments from Valuation and Executive.
Candidates below the threshold wait a few ticks and then fade.

### Storage

| Service | Backend | How it's used |
|---|---|---|
| Episodic memory | Redis Stream `brain:<name>:episodic` | Every broadcast is appended. The stream keeps the newest 10,000 entries and expires after a week with no new ones, so it acts as a cache in front of the knowledge store. Sleep reads it, then deletes the low-salience entries. |
| Knowledge store | Qdrant collection `brain_<name>_knowledge` | During sleep, each salient episode's set of concepts becomes one point, identified by the set itself, so learning the same set again adds to its weight. A percept recalls the concept sets most similar to its own concepts (cosine similarity). Weak sets are pruned. |

The vectors come from character-trigram hashing ([stores.py](src/brain_project/stores.py)).
That needs no model download, and words with shared spelling land close together, but
it knows nothing about meaning. Swap in a real embedding model when synonyms matter.

Without the containers, episodic memory uses a capped in-process dict and the
knowledge store uses Qdrant's own in-memory mode, which runs the same code.

### Design rules

- **Events, not requests.** Services publish and subscribe. Nothing calls another service and waits for a reply.
- **No orchestrator.** The Executive only adds weight. Behaviour comes out of competition for the bus.
- **Broadcast settings.** Neuromodulators are settings every service sees at once:
  - dopamine sets the learning rate
  - noradrenaline sets alertness (a lower gate threshold)
  - serotonin sets patience (how long ignored events wait)
- **Learning in every service.** Services change their own state as they run.

### Deliberate shortcuts

- One process with a synchronous tick loop, so runs are deterministic. Each
  service only sees events, so moving them onto a real broker later doesn't
  change their logic.
- The attention gate calls `appraise()` on Valuation and Executive directly.
  That's how the salience network works in this model, and it's the only
  synchronous call between services.
- Sleep jobs work directly on the memory stores, the way a batch job reads a
  database.
- "Concepts" are just non-trivial words, and threat and reward come from fixed
  word lists.

### Where the analogy breaks

Real brain regions aren't cleanly divided. They share parts, connect heavily
in both directions, and each serves several jobs. A faithful build would look
more like a tightly coupled distributed monolith, with a lot of chatter between
services.

## Layout

```
src/brain_project/
  events.py      Event, the one message type
  workspace.py   the bus and attention gate
  neuromod.py    broadcast settings
  services.py    all services and the sleep job
  stores.py      Redis and Qdrant backends, with in-process fallbacks
  brain.py       wiring and the tick loop
  __init__.py    demo script and main()
tests/           brain behaviour, and the stores (container tests need BRAIN_STORES=docker)
compose.yaml     Qdrant and Redis
```
