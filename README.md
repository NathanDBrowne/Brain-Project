# brain-project

A model of the mind built as microservices. It covers only the brain's
mind-level functions: thought, memory, emotion, language and a sense of self.
Everything that exists just to run the body (breathing, heart rate, balance,
movement) sits behind one gateway and counts as an outside system.

Each service runs a small local model of the kind of computation its brain
region is thought to do. Nothing calls a hosted service.

The brain is given no goals, persona or story. Everything it thinks about comes
from what it has perceived and remembered: a goal is a remembered experience it
wants to sort out or get more of, and a fresh brain with existing memories
picks up its old concerns by replaying them when it wakes up.

Whiteboard of the design: https://claude.ai/artifact/KeiexiVkPJY8wfVEPfoYnQ

## Run it

```sh
docker compose up -d        # Qdrant, Redis and Ollama; the first run also pulls the model (~2 GB)
uv run brain-project        # two-day demo, printed tick by tick
uv run brain-chat           # chat window (Flet); add --web for the browser
```

Everything falls back when it isn't available, so the demo and chat run
without Docker too. The first line of output says what's in use.

| Setting | Values | Default |
|---|---|---|
| `BRAIN_STORES` | `auto`, `docker` (require Redis and Qdrant), `memory` | `auto` |
| `BRAIN_LM` | `auto`, `ollama` (require it), `off` (templated speech) | `auto` |
| `BRAIN_LM_MODEL` | any Ollama model tag; also read by `compose.yaml`. `qwen2.5:1.5b` is half the size but vaguer | `qwen2.5:3b` |
| `BRAIN_EMBEDDER` | `fastembed`, `hashing` | `fastembed` |
| `BRAIN_REDIS_URL`, `BRAIN_QDRANT_URL`, `BRAIN_OLLAMA_URL` | other hosts | localhost |
| `BRAIN_LM_TIMEOUT` | seconds before a reply falls back to its template | `60` |
| `BRAIN_SLEEP_AFTER` | seconds without a message before the chat brain falls asleep | `60` |

The embedding model (bge-small, about 130 MB) downloads to `~/.cache/fastembed`
the first time it's needed. Set `BRAIN_MODEL_CACHE` to put it elsewhere.

```sh
BRAIN_LM=off uv run python -m unittest discover -s tests                     # in-process
BRAIN_LM=off BRAIN_STORES=docker uv run python -m unittest discover -s tests # also the container tests
docker compose down -v      # stop the containers and erase what the brain learned, and the model
```

The demo feeds in a short script. On day 1 a laptop is open, a bird lands
outside, Sam walks in annoyed about the deadline, then brings coffee. After a
night's sleep, the brain wakes up and replays its memories, and the worry
about Sam comes back as a goal before anything happens. Then day 2 has Sam
walking in again. Each output line shows
what made it onto the bus that tick and the neuromodulator levels. The demo
wipes its own `demo` data at the start of each run.

## Chat with it

Your message goes in through the body gateway as heard speech. Language
listens for 4 ticks to what the other services make of it (including any idea
Deliberation comes up with), then asks the small language model for an answer,
which arrives 2 ticks later. Under each answer,
"What crossed the bus" shows every broadcast event on the way, and says when
the reply fell back to a template. The side panel shows what's on its mind (its most urgent goal), the
neuromodulator levels, the memory counts and which models are in use. Each
neuromodulator has a slider you can drag at any time. The **Freeze** switch
stops the brain changing the levels itself (no surges from threats or
surprises, no drift back to baseline) while your sliders still work. Unfreeze
it and the brain modulates itself again from wherever you left the levels.
Your changes show up in the conversation so the bus traces make sense.

**Its own time.** The brain runs in real time alongside the chat
([life.py](src/brain_project/app/life.py)). Whenever it isn't answering, its
attention is released and it ticks on its own about once a second: Self-model
replays memories and imagines, Deliberation keeps working on open questions,
and remembered feelings come and go, so worries and wants come back as goals.
After 60 seconds with no message to answer it falls asleep (set
`BRAIN_SLEEP_AFTER` to change that), which consolidates the conversation and
clears its working memory. It stays asleep until your next message wakes it.
**Sleep now** sends it to sleep straight away.

**It can speak first.** The brain doesn't have to wait for you. In quiet time,
new ideas and strong feelings build an urge to say something, and when the urge
clears a bar it speaks up; the message appears in the chat marked
"unprompted". If its last words asked you something, the bar is much higher:
it prefers to wait for your answer, though something pressing (a strong
feeling felt right now) still gets through. Patience (serotonin) raises the bar
a little, it leaves about 12 ticks between unprompted remarks, and anything it
was about to say is dropped as soon as you speak. Speaking up counts as
conversation, so it resets the time until sleep.

The **Inner life** pane on the left shows this as it happens: whether it's
awake, answering, waiting for your answer or asleep, and a feed of what it thinks on its own (daydreams,
ideas, feelings, recalls, goals, falling asleep and waking up). The same
activity goes into the conversation export, in order.

Every call into the brain runs in a worker thread, so the window stays
responsive while the language model thinks, and behind one lock, so answering
a message and a background tick never overlap. The brain itself stays
single-threaded. With the containers running, the chat brain's memories
(namespace `chat`) carry over between sessions.

**Copy for Claude** puts the whole session on the clipboard as Markdown, ready
to paste into a chat with Claude (or anywhere else):
- a short explanation of how to read the traces
- the brain's state now: what's on its mind, neuromodulator levels, memory counts, models
- every message and reply, each followed by its full bus trace, with the
  numbers behind it (surprise, threat, RPE, stance and confidence, voice)
- your slider and freeze changes, wandering, waking up and sleep, in order

The format lives in [export.py](src/brain_project/app/export.py).

**Forget everything** (under Memory) erases this brain's memory after you
confirm: the episodic log and the knowledge store for the `chat` namespace,
plus everything learned since start-up (goals, conditioning, the critic and
policy, the predictor, the self vector, working memory, neuromodulator levels).
The amygdala is retrained from its seed sentences, so only its innate reactions
remain. The conversation on screen stays, so you can still copy it. In code
this is `Brain.forget_everything()`.

## Design

### Services and their models

Each service has its own README in its folder under
[src/brain_project/services/](src/brain_project/services/), with what it listens to,
what it publishes, its state and its knobs.

| Service | Stands in for | Model | What it does |
|---|---|---|---|
| Perception | association cortex | Shared sentence embeddings, plus a linear predictor of the next input | Embeds input and reports how unexpected it was. Salience follows that prediction error, so repeats fade by themselves, except speech addressed to the brain, which never drops below the attention threshold (the cocktail-party effect). |
| Valuation | amygdala, orbitofrontal cortex, striatum | 3-way classifier (neutral, threat, reward) trained on ~60 seed sentences at start-up; linear temporal-difference critic | Spots threat and reward, including in sentences it has never seen. The critic's TD error is the dopamine signal. A big error conditions the amygdala on whatever came just before it. Recalled and replayed memories stir feelings too, more weakly, without training the critic. |
| Executive | prefrontal cortex, basal ganglia | Goals formed from experience; softmax policy over goal relevance, threat, alertness and patience | Forms goals from what crosses the bus. A threat, felt now or remembered, becomes something to sort out; a good surprise or fond memory becomes something to seek; a question or request put to the brain becomes something to work out (and a short follow-up like "go on" renews the current one). A feeling of 0.65 or more forms a goal at once; a weaker one has to come back about the same thing first. Urgency fades unless the memory keeps coming back, a good outcome close to a worry eases it, and saying an idea eases the question it answered. Takes one stance toward each thing that happens (deal with it now, tie it to what's on its mind, or ignore it), speaks up again only if a later feeling changes that stance, and never announces a long shot the policy gave under 20%. Feelings stirred by memories form and renew goals but make no plans, and its own words and imaginings stir feelings but never become goals. The critic's error on later outcomes reinforces or weakens its choices (actor-critic). Adds weight, never commands. |
| Deliberation | frontoparietal control network | Same small LM | Works on what Executive announces to work out. Waits a tick for related memories to surface, then comes up with one concrete answer or idea and puts it on the bus as the brain's own thought (`idea`). Keeps thinking about an open problem when the mind is released (wandering, waking up), up to 3 ideas per problem, but not in the pauses of a conversation turn. |
| Language | Broca's and Wernicke's areas | Small local LM (Ollama), templates as fallback | Inner speech is templated and instant, and only narrates a change of stance. Spoken replies come from the LM, which is given only what crossed the bus (minus daydreams) plus a working memory of the last 3 exchanges (cleared by sleep). Like the brain's "interpreter", it can explain only what it was aware of. It can also speak up unprompted (see *It can speak first* above), and it tracks whether its last words were a question it's waiting on. The LM is asked to *write the brain's next words* rather than to answer the person, which keeps its built-in assistant persona out; replies are cut to two sentences. |
| Self-model | default mode network | Same small LM; a running "self" vector | Boosts events that resemble the self (what's said to it, how it feels). When the bus is idle, replays the strongest memories from the episodic log and the knowledge store, and imagines what could happen next (one first-person sentence, at most one replay every 8 ticks, with no invented places, objects or people). Goes quiet while attention is outward: any percept cancels a daydream in progress and silences it for about one conversation turn (8 ticks), as the default mode network is suppressed during outward tasks. Resting, waking up and sleep release it. Replays carry the memory's vector, so Valuation can feel them and Executive can form goals from them. |
| Episodic memory | hippocampus | Redis Stream | Append-only log of everything that was broadcast, each entry tagged with its source. |
| Knowledge store | temporal cortex | Qdrant, shared embeddings | Consolidated experiences, recalled by meaning: up to 3 per recall, ranked mostly by similarity (weight only breaks near-ties, and questions count for less than statements, since they carry no information) and handed on oldest first, so later memories can override earlier ones. |
| Semantic memory | medial prefrontal cortex, anterior temporal lobes | Same small LM, plus word patterns | Files durable facts into partitions of the knowledge store: about itself (`self`, built in), about the person it's talking with, and about other people named in conversation. See *Memory partitions* below. |
| Sleep jobs | sleep consolidation | — | Offline batch job. Consolidates the day's log into the knowledge store once, then clears the log, and prunes weak memories. |

Slow and fast models run on different clocks, as in the brain. The embedder
and the small networks answer within a tick (a message costs a few
milliseconds). LM calls run in a background thread and land a couple of ticks
later. The brain waits for them only when they fall due.

### The bus

The bus is based on global workspace theory: whatever gets broadcast to every
service at once is what the system is "conscious" of. It holds about four
items per tick. An attention gate (thalamus and salience network) scores each
candidate using its own bid plus adjustments from Valuation, Executive and
Self-model. Candidates below the threshold wait a few ticks and then fade.

### Shared representation

Every service reads the same sentence vectors: bge-small-en-v1.5, 384
dimensions, run locally with ONNX through fastembed ([embedding.py](src/brain_project/models/embedding.py)).
With these embeddings, unrelated sentences score about 0.4 rather than 0, so
each embedder carries its own thresholds. With bge, recall needs at least 0.62
similarity, goal relevance runs from 0.6 to 0.8, and an input counts as fully
familiar at 0.95. If the model can't load, the brain falls back to trigram
hashing, which matches spelling but not meaning.

### Source monitoring

Every memory records where it came from: `heard` (someone said it to the
brain), `seen` (other input), `said` (its own speech), `imagined` (a
daydream), `felt` or `thought` (internal events). The source travels with the
memory through the episodic log, sleep, the knowledge store, recall, replay,
feelings and goals. Prompts put each memory into words with its source, e.g.
*someone said to you: "My name is Nate. I created you"*, so the language model
can keep track of who said what. In the brain, mixing up where a memory came
from is a classic cause of confabulation. Entries stored before sources
existed have an empty source and are told as *you remember: …*.

### Memory partitions

Facts live in the same Qdrant collection as experiences, tagged with
`kind: "fact"` and a partition. Episode recall, replay and pruning never see
them.

- **`self`** is built in: what the brain is called, who created it, decisions
  it made about itself.
- **`person:<Name>`** partitions are set up the first time it learns something
  about someone: the person it's talking with, or anyone they mention ("my
  sister Ana is a doctor" opens `person:Ana`).
- **`person:unnamed`** holds facts about the current speaker until they give
  their name, then moves under it.

After each exchange, in quiet time (and for any left over, just before
sleep), SemanticMemory asks the small model which durable facts the exchange
holds and who each is about, with worked examples in its instructions. A few
word patterns ("I'm Nate", "your name is …", "I created you") anchor what they
catch, whatever the model says. Within one exchange the first fact per
partition and topic wins, guesses ("likely", "maybe") are dropped, and a fact
filed under the brain's own name goes to `self`. A later fact on the same topic
replaces the earlier one, so "your name is now Echo" replaces the old name.

It also tracks who it's talking to: once the person gives their name, it
knows who is speaking. Its own name and the speaker's are kept apart:

- Only what the person said is evidence about them. From its own words,
  including unprompted remarks, it learns about itself, never about anyone else.
- Who it's talking to changes only when the person's own words carry the name,
  never to a name the brain has had itself, and once it knows who's talking,
  only an explicit introduction ("I'm Ana") changes that.
- A name it already knows for a person can't become its own name, and every
  name it has had still counts as its own after it's replaced.
- Self facts are always told to it as "you" ("The brain's name is Nova" and
  "My name is Nova" become "Your name is Nova"), and prompts state both names:
  "Your own name is Nova. The person you're talking with is Nate (not Nova:
  that's you)", or "You don't have a name yet."

Whenever the person speaks, it puts a `facts` event on
the bus with what it knows about itself, about the speaker, and about anyone
named in what they said. Language and Deliberation hand those to the model as
reliable knowledge, ahead of vaguer memories. The chat's Memory panel and the
export list the partitions and their facts.

### Storage

| Service | Backend | How it's used |
|---|---|---|
| Episodic memory | Redis Stream `brain:<name>:episodic` | Every broadcast is appended with its source and wall-clock time. The stream keeps the newest 10,000 entries and expires after a week with no new ones, so it acts as a cache in front of the knowledge store. Sleep consolidates it once and then clears it, so the same day is never consolidated (and strengthened) twice. Self-model reads it for replay. |
| Knowledge store | Qdrant collection `brain_<name>_knowledge_<embedder>` | During sleep, salient episodes are grouped by what they were about. Each group becomes one point, embedded from its percept and weighted by how salient it all was. If the brain answered, its reply is stored with the point (but not mixed into the vector, which made recall worse), so a recall brings back the whole exchange. Each point also keeps the time it last happened, so recalled memories can be put in order. Learning the same thing again adds weight. A percept recalls the most similar memories, and weak ones are pruned. |

Without the containers, episodic memory uses a capped in-process dict and the
knowledge store uses Qdrant's own in-memory mode, which runs the same code.

### Design rules

- **Events, not requests.** Services publish and subscribe. Nothing calls another service and waits for a reply.
- **No orchestrator.** The Executive only adds weight. Behaviour comes out of competition for the bus.
- **Broadcast settings.** Neuromodulators are settings every service sees at once:
  - dopamine sets learning rates, and is itself set by the critic's error
  - noradrenaline sets alertness (a lower gate threshold, stronger percepts)
  - serotonin sets patience (how long ignored events wait, how readily distractions are ignored)

  `Neuromodulators.set()` changes a level from outside the brain, and
  `frozen = True` makes the brain's own changes no-ops, so every service
  sees the frozen values within the tick too.
- **Learning in every service.** Perception's predictor, the amygdala, the critic and the policy all learn online, each from signals it sees itself.
- **Prediction everywhere.** Salience comes from prediction error, and dopamine is prediction error about reward.
- **Nothing given, everything remembered.** No goals, persona or background are put into the brain. Goals, recall, daydreams and what the language model is told all come from its own perceptions and memories.

### Deliberate shortcuts

- One process with a synchronous tick loop. Each service only sees events, so
  moving them onto a real broker later doesn't change their logic. Without the
  LM, runs are deterministic (the policy samples from a seeded generator).
- The attention gate calls `appraise()` on Valuation, Executive and Self-model
  directly. That's how the salience network works in this model.
- Self-model reads the episodic log and the knowledge store directly for
  replay, and sleep jobs work directly on the memory stores, the way a batch
  job reads a database.
- Goals live only in Executive's working state. A new brain recovers them by
  replaying memories when it wakes up, not from a saved goal list.
- The seed sentences and the stance priors are the only built-in knowledge:
  innate reactions, not context about any situation.
- The amygdala starts from ~60 hand-written seed sentences ([seeds.py](src/brain_project/models/seeds.py)),
  standing in for innate and early-learned associations.
- Executive's features are four hand-picked numbers, and its starting weights
  encode sensible defaults. Learning reshapes them from there.
- Inner speech is still templated. Only spoken replies, ideas and daydreams use the LM.
- Whether something said is a question, a request or a statement comes from a
  few word rules (`speech_act()` in services/speech.py), not a model.
- The amygdala's seed set includes everyday questions, challenges and negations
  as neutral, so being questioned isn't read as a threat.
- Until the person gives their name, they're "a person" (not "someone", which
  the model took for a name). Who is speaking is remembered while the brain
  runs, not across restarts: a new session starts with an unnamed speaker
  until they say who they are.
- The small model sometimes misses a fact in an exchange; the next mention
  usually catches it.
- In the chat, time only passes when you send a message or press a button.

### Where the analogy breaks

Real brain regions aren't cleanly divided. They share parts, connect heavily
in both directions, and each serves several jobs. A faithful build would look
more like a tightly coupled distributed monolith, with a lot of chatter between
services.

## Layout

```
src/brain_project/
  __init__.py      demo script and main()
  brain.py         wiring, the tick loop, and hear() for conversation
  stores.py        Redis and Qdrant backends (episodes, and fact partitions), with in-process fallbacks
  core/            the bus primitives
    events.py        Event, the one message type (with its embedding)
    workspace.py     the bus and attention gate
    neuromod.py      broadcast settings
  models/          the local models the services draw on
    embedding.py     the shared embedder (fastembed, hashing fallback)
    learning.py      the small numpy models: classifier, critic, policy, predictor
    seeds.py         seed sentences for the amygdala
    lm.py            the Ollama client and slow, background "thoughts"
  services/        one package per service; services/__init__ re-exports them all
    base.py          Service and the per-tick Context
    speech.py        shared word helpers: concepts, speech acts, memory sources
    <name>/          perception, valuation, executive, deliberation, language, semantic,
                     self_model, episodic, knowledge, sleep. Each holds <name>.py, and its
                     __init__ re-exports what other code uses, so it can be split into more
                     modules without changing imports elsewhere, and a README.md
    language/        also its prompts and the templated reply
    semantic/        also the fact helpers (facts_lines, parse_facts, word patterns)
  app/             running a brain for people
    life.py          real time: wandering between messages, sleep after a quiet spell
    chat.py          the Flet chat app (brain-chat)
    export.py        the chat session as Markdown, for "Copy for Claude"
tests/           behaviour of each model and the brain; stub Ollama; container tests need BRAIN_STORES=docker
compose.yaml     Qdrant, Redis, Ollama and a one-off model pull
```
