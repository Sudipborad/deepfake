"""Temporal smoothing utilities for frame-level scores."""

from __future__ import annotations

from collections import deque
from typing import Deque


class TemporalLayer:
    """Maintains a rolling window and returns recency-weighted averages."""

    def __init__(self, window_size: int = 30) -> None:
        self.window_size = window_size
        self._scores: Deque[float] = deque(maxlen=window_size)

    def update(self, value: float) -> float:
        self._scores.append(float(value))
        if not self._scores:
            return 0.5

        weights = list(range(1, len(self._scores) + 1))
        weighted_sum = sum(v * w for v, w in zip(self._scores, weights))
        return weighted_sum / sum(weights)