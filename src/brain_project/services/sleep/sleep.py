from __future__ import annotations

from ...core.neuromod import Neuromodulators
from ...stores import Episode
from ..memory.short_term.episodic import EpisodicMemory
from ..knowledge import KnowledgeStore


class SleepJobs:
    """Offline batch job: replay the episodic log into knowledge, then prune both stores."""

    name = "sleep"

    def __init__(self, episodic: EpisodicMemory, knowledge: KnowledgeStore) -> None:
        self.episodic = episodic
        self.knowledge = knowledge

    def run(self, mods: Neuromodulators) -> str:
        episodes = self.episodic.log.all()
        # Group what happened by the concepts it was about. Each group is
        # consolidated once, embedded from its percept, weighted by how salient it all was.
        groups: dict[tuple[str, ...], list[Episode]] = {}
        for ep in episodes:
            if ep.salience >= 0.4 and len(ep.concepts) > 1:
                groups.setdefault(tuple(sorted(ep.concepts)), []).append(ep)
        consolidated = 0
        for key, eps in groups.items():
            percepts = [ep for ep in eps if ep.topic == "percept"]
            if not percepts:
                continue
            weight = sum(ep.salience for ep in eps) * (0.5 + mods.dopamine)
            said = [
                ep.content for ep in eps if ep.topic == "speech"
            ]  # its answer, if it was spoken to
            self.knowledge.learn(
                key,
                weight,
                percepts[0].content,
                percepts[0].source,
                said[0] if said else "",
                at=max(ep.at for ep in eps),
            )
            consolidated += 1
        # The day has been handed to the knowledge store: clear it from the log,
        # so the same episodes aren't consolidated (and strengthened) again tomorrow.
        self.episodic.log.remove([ep.id for ep in episodes])
        pruned = self.knowledge.prune(0.3)
        return (
            f"consolidated {consolidated} experiences into knowledge, cleared {len(episodes)} episodes "
            f"from the log, pruned {pruned} weak memories"
        )
