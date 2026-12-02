# Language

**Stands in for:** Broca's and Wernicke's areas.

Puts what crossed the bus into words: templated inner speech, spoken replies
from the small LM, and unprompted remarks. Like the brain's "interpreter", it
can explain only what it was aware of.

## Files

- [language.py](language.py): `Language`, `LANGUAGE_SYSTEM`, the prompt builders
  (`language_prompt`, `spontaneous_prompt`, `dialogue_lines`, `feeling_line`)
  and the templated reply (`compose_reply`)
- Uses `facts_lines` from [../semantic](../semantic) and `attributed`,
  `recollection`, `speech_act` from [../speech.py](../speech.py)

## Listens to

| Topic | What it does |
|---|---|
| `percept` (speech) | Starts listening: clears its notes and unsaid urges, stops waiting for a reply, and drops any unprompted remark in progress |
| `feeling`, `surprise`, `recall`, `plan`, `idea` | While listening, keeps them as notes for the reply. Daydreams are left out |
| `idea`, `feeling` | In quiet time, builds an urge to speak up |
| `facts` | Keeps the latest as reliable knowledge for the prompt |
| `plan` | Narrates a change of stance as inner speech |

## Publishes

| Topic | When | Data |
|---|---|---|
| `inner_speech` | a plan changes the stance or goal: "Okay, …" | — |
| `speech` | a reply or an unprompted remark (salience 0.9) | `voice` (`lm` or `template`), `reply_to`, `answered`, `used_idea`, `spontaneous`, `asks` |

## Replying

1. Speech is heard. It listens for `listen_ticks` (4) while the other
   services react.
2. It builds the prompt from the facts, the working memory (the last 3
   exchanges) and the notes, and asks the LM, which answers `think_ticks` (2)
   later. Up to 70 tokens, cut to two sentences.
3. Without an LM, or if the call fails, it says `compose_reply(notes)`.

The LM is asked to *write the brain's next words* rather than to answer the
person, which keeps its built-in assistant persona out.

## Speaking up

In quiet time, ideas it hasn't said (urge 0.6) and feelings (urge = strength,
halved if remembered) wait as unsaid urges, up to 5. The strongest is spoken
when it clears the bar:

- `URGE_BAR` 0.5, or `AWAITING_BAR` 0.9 while its last words were a question
  (`awaiting_reply`)
- plus `0.2 × (serotonin − 0.5)`
- at least `REFRACTORY` (12) ticks after it last spoke

## Lifecycle

`wake()` clears the working memory (the episodes survive), anything half-said,
and `awaiting_reply`.
