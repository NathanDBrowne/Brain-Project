# Semantic memory

**Stands in for:** medial prefrontal cortex and the anterior temporal lobes.

Files durable facts about itself and about people into partitions of the
knowledge store, keeps track of who it's talking to, and puts what it knows on
the bus whenever the person speaks. The main [README](../../../../README.md#memory-partitions)
has the full rules under *Memory partitions*.

## Files

- [semantic.py](semantic.py): `SemanticMemory`, `FACTS_SYSTEM`, and the helpers
  other services and tests use:
  - `facts_lines(known)`: a `facts` event as prompt lines (used by Language and Deliberation)
  - `parse_facts(text)`: the model's JSON list, minus anything malformed
  - `heuristic_facts(heard, said)`: the word patterns (`NAME_INTRO`, `YOUR_NAME`, `MY_OWN_NAME`, `CREATED_YOU`)
  - `in_second_person(fact)`: "My name is Nova" → "Your name is Nova"

## Partitions

Facts are kept in the knowledge store (`ConceptIndex.put_fact()` and `facts()`):

- `self`: what the brain is called, who made it, decisions about itself
- `person:<Name>`: set up the first time it learns about someone
- `person:unnamed`: the speaker until they give their name, then moved under it

## Listens to

| Topic | What it does |
|---|---|
| `percept` (speech) | Publishes what it knows about itself, the speaker and anyone named |
| `speech` | Queues the exchange (heard, said) to learn from. Without an LM, learns from the word patterns at once |

## Publishes

| Topic | When | Data |
|---|---|---|
| `facts` | the person speaks and it knows something relevant (salience 0.6) | `speaker`, `own_name`, `about_self`, `person`, `others` |
| `fact` | a new fact was stored (salience 0.4) | `partition`, `fact_topic` |

## Learning

- In quiet time it sends one queued exchange to the LM with `FACTS_SYSTEM`
  (up to 200 tokens), which lands `think_ticks` (1) later. `flush()` handles
  the rest before sleep.
- The word patterns go first and anchor what they catch. Model facts that
  sound like guesses ("likely", "maybe") are dropped. The first fact per
  partition and topic within an exchange wins, and a later fact on the same
  topic replaces the stored one.
- Only the person's words are evidence about people. From its own words it
  learns only about itself.
- Who it's talking to changes only when the person's own words carry the
  name, never to one of its own names, and once known, only an explicit
  introduction changes it.

## State

- `speaker`: who it's talking to, kept while the brain runs but not across restarts
- `_former_names`: every name it has had, so an old name still counts as its own
