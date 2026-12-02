"""The mind-level services. Each one only reacts to events and publishes new ones.

Each service runs the kind of model its brain region is thought to compute:

- Perception: shared sentence embeddings plus a predictor. It reports surprise
  (prediction error), not just what it saw.
- Valuation: a small learned threat/reward classifier (amygdala) and a
  temporal-difference critic (OFC/striatum) whose error is the dopamine signal.
- Executive: a softmax policy (prefrontal cortex and basal ganglia), trained by
  the critic's error. Actor and critic together.
- Language, Deliberation, Self-model and Semantic memory: a small local
  language model. Language only sees what crossed the bus. Self-model
  recombines replayed memories.

Nothing calls another service and waits for a reply. The exceptions are
deliberate and marked: appraisers the attention gate consults, Self-model
reading the episodic log for replay, and the offline sleep job.
"""

from .base import Context, Service
from .deliberation import Deliberation
from .memory.short_term.episodic import EpisodicMemory
from .memory.short_term.central_executive import Executive
from .knowledge import KnowledgeStore
from .language import Language
from .perception import Perception
from .self_model import SelfModel
from .memory.long_term.explicit.semantic import SemanticMemory
from .sleep import SleepJobs
from .valuation import Valuation

__all__ = [
    "Context",
    "Deliberation",
    "EpisodicMemory",
    "Executive",
    "KnowledgeStore",
    "Language",
    "Perception",
    "SelfModel",
    "SemanticMemory",
    "Service",
    "SleepJobs",
    "Valuation",
]
