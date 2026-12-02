# Knowledge store

**Stands in for:** the temporal cortex.

Consolidated experiences in a vector database, recalled by meaning.

## Files

- [knowledge.py](knowledge.py): `KnowledgeStore`
- Backend: `ConceptIndex` in [stores.py](../../stores.py). A Qdrant collection
  `brain_<name>_knowledge_<embedder>`, or Qdrant's in-memory mode without
  Docker. The same collection holds [Semantic memory](../semantic)'s fact
  partitions, which recall, replay and pruning never see.

## Listens to

| Topic | What it does |
|---|---|
| `percept` | Searches for the 10 most similar memories above `embedder.recall_min` (0.62 with bge), dropping one with the percept's exact text |

## Publishes

| Topic | When | Data |
|---|---|---|
| `recall` | any memory matched: 'reminds me of "…"' (salience `0.3 + 0.3 × score`) | `vector` (the best match's), `memory`, `source`, `reply`, `similarity`, and `memories`: up to `TOP` (3), oldest first |

`memories` comes oldest first, so later memories can override earlier ones in
the prompts.

## Ranking

`rank()` is mostly similarity: `score × (1 + 0.05 × log1p(weight))`, × 0.85
for a question, which carries no information of its own. Weight only breaks
near-ties.

## Used by sleep

[Sleep jobs](../sleep) call `learn()` to add or strengthen a point (with its
reply and time) and `prune()` to drop weak ones.
