# Sleep jobs

**Stands in for:** sleep consolidation.

An offline batch job, not a bus service: it never sees events. It moves the
day from the episodic log into the knowledge store.

## Files

- [sleep.py](sleep.py): `SleepJobs`

## When it runs

`Brain.sleep()` clears the bus, has [Semantic memory](../semantic) `flush()`
the exchanges still waiting, calls `SleepJobs.run(mods)`, then calls `wake()`
on every service. In the chat, sleep comes after 60 s without a message
(`BRAIN_SLEEP_AFTER`) or from **Sleep now**.

## What it does

1. Reads the whole episodic log, directly (a deliberate shortcut).
2. Groups episodes with salience ≥ 0.4 and more than one concept by their
   sorted concepts. A group needs a percept.
3. Each group becomes one knowledge point via `KnowledgeStore.learn()`:
   - embedded from its first percept, with that percept's source
   - weight: total salience × `(0.5 + dopamine)`
   - reply: the brain's first speech in the group, kept with the point but
     not mixed into its vector
   - time: the group's latest episode
4. Clears those episodes from the log, so the same day is never consolidated
   (and strengthened) twice.
5. Prunes knowledge points with weight below 0.3.

It returns a one-line report of what it consolidated, cleared and pruned.
