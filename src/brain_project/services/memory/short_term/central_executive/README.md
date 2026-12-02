# Executive

**Stands in for:** prefrontal cortex and basal ganglia.

Forms goals from experience and takes one stance toward each thing that
happens. It only adds weight and announces plans; it never commands another
service.

## Files

- [executive.py](executive.py): `Goal`, `STANCES`, `STANCE_PRIORS`, `Executive`

## Goals

Nobody gives it goals. A `Goal` has a `kind`, the `memory` it came from, that
memory's `vector`, an `urgency` and a `source`.

| Kind | Formed from |
|---|---|
| `resolve` | a threat felt now or remembered, or a surprise worse than expected (delta < −0.3) |
| `seek` | a fond memory, or a surprise better than expected (delta > 0.3) |
| `work_out` | a question or request spoken to the brain (`speech_act()` in [../speech.py](../speech.py)) |

- A feeling of `STRONG` (0.65) or more forms a goal at once. A weaker one has
  to come back about the same thing first (cosine > 0.9).
- The same experience again renews the existing goal instead of adding one.
- Feelings stirred by its own words, imaginings or thoughts never form goals.
- A short request ("go on", five words or fewer) renews the current
  `work_out` goal.
- Urgency decays ×0.97 a tick, and goals under 0.1 are dropped. A good
  surprise close to a `resolve` goal halves it, and saying an idea cuts the
  question it answered to ×0.4.
- It keeps at most 5 goals. The current goal is the most urgent one.

## Listens to

| Topic | What it does |
|---|---|
| `percept` | Spoken questions and requests become `work_out` goals. Then it plans a stance |
| `feeling` | Plans a stance (unless the feeling was `remembered`), then forms or renews `resolve`/`seek` goals |
| `surprise` | Forms goals from big errors and eases worries. Reinforces or weakens its last choice (actor-critic) |
| `speech` with `used_idea` | Eases the `work_out` goal it answered |

## Publishes

| Topic | When | Data |
|---|---|---|
| `goal` | a question or request is taken on: "work out: …" (salience 0.55) | `kind`, `memory`, `source`, `vector` |
| `plan` | its stance toward an event changes | `stance`, `goal`, `goal_memory`, `goal_kind`, `goal_source`, `confidence` |

## Stances

A `SoftmaxPolicy` over the features [goal relevance, threat, noradrenaline,
serotonin, bias] chooses between:

- `pause`: drop what's on its mind and deal with this
- `use`: this connects to what's on its mind
- `ignore`: keep thinking about the goal

`STANCE_PRIORS` are the starting weights, and the critic's errors reshape
them. It announces a stance only when the choice had at least 20% probability,
differs from its last stance on the same event, and isn't `ignore` with no
goal.

## Appraisal

For percepts while it has a goal, it adds `0.15 × relevance` and subtracts
`0.2 × serotonin × (1 − relevance)`: a top-down boost for what's relevant and
suppression for the rest. Relevance is `ramp(cosine, *embedder.relevant)`.

## Knobs

- Policy learning rate: `0.3 × (0.5 + dopamine)`. It learns only from the
  outcome of a choice, not from the error about the event it chose on.
