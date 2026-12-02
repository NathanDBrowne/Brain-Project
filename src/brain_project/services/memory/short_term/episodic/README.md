# Episodic memory

**Stands in for:** the hippocampus.

An append-only log of everything that was broadcast.

## Files

- [episodic.py](episodic.py): `EpisodicMemory`
- Backend: `EpisodicLog` in [stores.py](../../stores.py). A Redis Stream
  `brain:<name>:episodic` (newest 10,000 entries, expires after a week with no
  new ones), or a capped in-process dict without Docker.

## Listens to

Every broadcast event. It appends an `Episode`: tick, topic, content,
concepts, salience, source (`source_of()` in [../speech.py](../speech.py)) and
wall-clock time.

## Publishes

Nothing.

## Who reads it

Other parts read the log directly, a deliberate shortcut (the way a batch job
reads a database):

- [Self-model](../self_model) replays percepts and speech from it.
- [Sleep jobs](../sleep) consolidate it into the knowledge store, then clear it.
