"""Shared setup: real embeddings, in-process stores, no language model unless given."""

import uuid

from brain_project import Brain
from brain_project.models.embedding import default_embedder
from brain_project.stores import open_stores


def embedder():
    return default_embedder("fastembed")  # loaded once per test run


def make_brain(lm=None, stores=None, **kwargs) -> Brain:
    e = embedder()
    stores = stores or open_stores(
        f"t{uuid.uuid4().hex[:8]}", mode="memory", embedder=e
    )
    return Brain(stores=stores, embedder=e, lm=lm, **kwargs)


def speech(ticks):
    return [e for _, events in ticks for e in events if e.topic == "speech"]
