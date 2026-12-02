# Valuation

**Stands in for:** amygdala, orbitofrontal cortex and striatum.

Spots threat and reward, and learns how much reward each situation predicts.
The critic's temporal-difference error is the dopamine signal.

## Files

- [valuation.py](valuation.py): `Valuation`
- Seed sentences: [models/seeds.py](../../models/seeds.py)

## Listens to

| Topic | What it does |
|---|---|
| `percept` | Reads threat and reward, updates the critic, may condition the amygdala, and adjusts the neuromodulators |
| `daydream`, `recall` | Feels the remembered memory, more weakly. Doesn't train the critic |

## Publishes

| Topic | When | Data |
|---|---|---|
| `feeling` | threat > 0.5 in a percept: "uneasy about …" | `threat`, `memory`, `source`, `about` |
| `feeling` | threat or pleasure > 0.5 in a memory: "uneasy/glad remembering …" | `threat` or `pleasure`, `memory`, `source`, `remembered=True`, `about` |
| `surprise` | \|TD error\| > 0.15: "better/worse than expected" | `delta`, `memory`, `source`, `about` |

## Appraisal

The attention gate consults `appraise()` on percepts, daydreams and recalls,
adding `0.6 × threat + 0.25 × reward` to the event's bid (halved for
memories).

## Model and state

- `amygdala`: a 3-way `SoftmaxClassifier` (neutral, threat, reward), fitted
  on the seed sentences at start-up.
- `critic`: a `LinearCritic` giving each situation's value. The TD error is
  `reward + γ·V(now) − V(previous)`, with γ = 0.9.
- Reward is the body's `reward` if it gives one; otherwise `0.8 × pleasant`
  when the amygdala reads the percept as pleasant (> 0.5).

## Effects on neuromodulators

- A threat in a percept raises noradrenaline by `0.25 × threat` and lowers
  serotonin by `0.15 × threat`. A threatening memory raises noradrenaline by
  `0.1 × threat`.
- A surprise sets dopamine to `0.5 + delta / 2`.

## Knobs

- Critic learning rate: `0.05 + 0.3 × dopamine`.
- Conditioning: when \|delta\| > 0.3, the previous percept is trained toward
  reward or threat with learning rate `0.3 × |delta|`.

## Lifecycle

`wake()` forgets the previous situation, so no TD error spans the night.
