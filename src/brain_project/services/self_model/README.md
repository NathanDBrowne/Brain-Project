# Self-model

**Stands in for:** the default mode network.

Keeps a running sense of self and, when nothing is going on outside, replays
the strongest memories and imagines what could happen next.

## Files

- [self_model.py](self_model.py): `SelfModel`, `SELF_SYSTEM`
- Uses `attributed` from [../speech.py](../speech.py)

## Listens to

| Topic | What it does |
|---|---|
| `percept` | Attention turns outward: goes quiet for `ENGAGED_TICKS` (8) and drops any daydream in progress (its memory can come back later) |
| `percept` (speech), `feeling` | Moves the self vector toward the event: `0.9 × self + 0.1 × event`, normalised |

## Publishes

| Topic | When | Data |
|---|---|---|
| `daydream` | the bus is idle and attention is released (salience 0.4) | `vector` (the memory's), `memory`, `source`, `voice` |

The daydream carries the memory's vector, so Valuation can feel it again and
Executive can form goals from it.

## Replay

- It looks for memories in two places, read directly (a deliberate shortcut):
  percepts and speech in the episodic log, and the 20 strongest points in the
  knowledge store. Strength is salience or `weight / 2`.
- It picks the top two it hasn't replayed today. With an LM it asks for one
  first-person sentence using only what's in them (up to 60 tokens,
  `think_ticks` 2). Without one it says "replaying: …".
- At most one replay every `DAYDREAM_EVERY` (8) ticks.

## Appraisal

For percepts it adds `0.1 × ramp(cosine to self vector, *embedder.relevant)`.

## Lifecycle

- `disengage()`: attention released (wandering, waking up), so it may
  daydream at once. Called by `Brain.release_attention()`.
- `wake()`: a new day. Yesterday's memories can be replayed again, and a
  half-finished daydream is dropped.
