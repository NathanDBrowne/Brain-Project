"""Small models that learn while the brain runs. Plain numpy, a few thousand weights each."""

from __future__ import annotations

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class SoftmaxClassifier:
    """Multinomial logistic regression on centred sentence vectors."""

    def __init__(self, n_classes: int, dim: int) -> None:
        self.W = np.zeros((n_classes, dim))
        self.b = np.zeros(n_classes)
        self.center = np.zeros(dim)

    def fit(
        self,
        X: np.ndarray,
        y: list[int],
        epochs: int = 400,
        lr: float = 2.0,
        l2: float = 1e-3,
    ) -> None:
        self.center = X.mean(axis=0)
        Xc, y = X - self.center, np.asarray(y)
        for _ in range(epochs):
            g = softmax(Xc @ self.W.T + self.b)
            g[np.arange(len(y)), y] -= 1
            self.W -= lr * (g.T @ Xc / len(y) + l2 * self.W)
            self.b -= lr * g.mean(axis=0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return softmax((x - self.center) @ self.W.T + self.b)

    def partial_fit(self, x: np.ndarray, label: int, lr: float = 0.5) -> None:
        g = self.predict(x)
        g[label] -= 1
        self.W -= lr * np.outer(g, x - self.center)
        self.b -= lr * g


class LinearCritic:
    """State value V(s) = w . (s - center), trained by temporal-difference error."""

    def __init__(self, dim: int, center: np.ndarray | None = None) -> None:
        self.w = np.zeros(dim)
        self.center = np.zeros(dim) if center is None else center

    def value(self, s: np.ndarray) -> float:
        return float(self.w @ (s - self.center))

    def learn(self, s: np.ndarray, delta: float, lr: float) -> None:
        self.w += lr * delta * (s - self.center)


class SoftmaxPolicy:
    """Linear softmax policy over a few hand-picked features (the actor)."""

    def __init__(self, priors: np.ndarray, seed: int = 0) -> None:
        self.theta = np.array(priors, dtype=float)
        self.rng = np.random.default_rng(seed)

    def probs(self, x: np.ndarray, temperature: float = 0.5) -> np.ndarray:
        return softmax(self.theta @ x / temperature)

    def choose(self, x: np.ndarray, temperature: float = 0.5) -> tuple[int, np.ndarray]:
        p = self.probs(x, temperature)
        return int(self.rng.choice(len(p), p=p)), p

    def learn(
        self, x: np.ndarray, action: int, probs: np.ndarray, delta: float, lr: float
    ) -> None:
        grad = -probs[:, None] * x[None, :]
        grad[action] += x
        self.theta += lr * delta * grad


class SequencePredictor:
    """Guesses the next input vector from the last one (a linear map learned by LMS)."""

    def __init__(self, dim: int) -> None:
        self.W = np.zeros((dim, dim), dtype=np.float32)

    def predict(self, prev: np.ndarray) -> np.ndarray:
        return self.W @ prev

    def learn(self, prev: np.ndarray, actual: np.ndarray, lr: float) -> None:
        self.W += lr * np.outer(actual - self.W @ prev, prev).astype(np.float32)
