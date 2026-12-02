# Deliberation

**Stands in for:** the frontoparietal control network.

Works on what Executive announces to work out, and puts one concrete answer
or idea on the bus as the brain's own thought.

## Files

- [deliberation.py](deliberation.py): `Deliberation`, `DELIBERATION_SYSTEM`
- Uses `facts_lines` from [../semantic](../semantic) and `attributed` from
  [../speech.py](../speech.py)

## Listens to

| Topic | What it does |
|---|---|
| `goal` with kind `work_out` | Takes it as the problem (a new one resets the ideas) and starts thinking next tick |
| `recall` | Collects up to 6 related memories for the prompt |
| `facts` | Keeps them as reliable knowledge for the prompt |
| `percept` | Marks attention as engaged: a conversation turn is going on |

## Publishes

| Topic | When | Data |
|---|---|---|
| `idea` | the LM came back with a new idea (salience 0.6) | `vector`, `source="thought"`, `problem` |

## How it thinks

- When the problem arrives it waits one tick, so related memories can
  surface, then asks the LM. The answer lands `think_ticks` (1) later, up to
  50 tokens, cut to one sentence.
- It thinks again on its own only when the mind is idle and released
  (`disengage()`, called by `Brain.release_attention()` when wandering or
  waking up), not in the pauses of a conversation turn.
- At most `max_ideas` (3) per problem. A repeated idea is dropped.
- With no LM it does nothing; Language's templates cover for it.

The prompt lists memories oldest first, with "where they disagree, the later
one holds", plus the ideas it already had so it thinks of a different one.

## Lifecycle

`wake()` forgets the problem, ideas, memories and any thought in progress.
