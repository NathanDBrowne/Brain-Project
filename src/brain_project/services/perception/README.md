# Perception

**Stands in for:** association cortex.

Embeds raw input and reports how unexpected it was. Salience follows that
prediction error, so repeats fade by themselves.

## Files

- [perception.py](perception.py): `Perception`

## Input

Perception doesn't read the bus. Input arrives through `sense(text, intensity,
reward, modality)`, which the body gateway calls (`Brain.sense()` for sights,
`Brain.hear()` for speech). Each item waits in an inbox until the next tick.

## Publishes

| Topic | When | Data |
|---|---|---|
| `percept` | for each inbox item on the next tick | `vector`, `concepts`, `reward`, `modality` (`sight` or `speech`), `surprise` |

## Model and state

- The shared embedder turns each input into a vector.
- `recent`: the last 64 vectors it perceived (familiarity).
- `predictor`: a linear `SequencePredictor` that guesses the next vector
  from the last one, trained online.
- Surprise is `1 - ramp(best cosine to any expectation, *embedder.familiar)`.
  The expectations are the recent vectors plus the predictor's guess.

## Knobs

- Salience is `intensity × (0.4 + 0.6 × surprise) × alertness`, where
  alertness is `0.8 + 0.4 × noradrenaline`.
- Speech never drops below salience 0.5, so it always clears the gate (the
  cocktail-party effect).
- The predictor's learning rate is `0.1 × (0.5 + dopamine)`.

## Lifecycle

`wake()` forgets the last input, so the first percept of a new day isn't
predicted from yesterday's last one. What it learned is kept.
