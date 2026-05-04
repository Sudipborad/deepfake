from __future__ import annotations

import numpy as np
import torch

from core.model_inference import ModelInferenceEngine


class _DummyModel:
    def __init__(self, logits: torch.Tensor) -> None:
        self._logits = logits

    def __call__(self, _x: torch.Tensor) -> torch.Tensor:
        return self._logits


def _make_engine(logits: torch.Tensor, real_idx: int, fake_idx: int):
    engine = ModelInferenceEngine.__new__(ModelInferenceEngine)
    engine.model = _DummyModel(logits)
    engine.real_class_index = real_idx
    engine.fake_class_index = fake_idx
    engine._preprocess = lambda _frame: torch.zeros((1, 3, 2, 2), dtype=torch.float32)
    return engine


def test_binary_inference_uses_configured_indices() -> None:
    # Softmax([1, 3]) ~= [0.1192, 0.8808], so fake=class0 should be low.
    logits = torch.tensor([[1.0, 3.0]], dtype=torch.float32)
    engine = _make_engine(logits, real_idx=1, fake_idx=0)

    score = ModelInferenceEngine._raw_inference(engine, np.zeros((2, 2, 3), dtype=np.uint8))

    assert 0.10 < score < 0.14


def test_binary_inference_falls_back_when_indices_invalid() -> None:
    # With invalid indices, fallback is class 1 probability.
    logits = torch.tensor([[1.0, 3.0]], dtype=torch.float32)
    engine = _make_engine(logits, real_idx=2, fake_idx=0)

    score = ModelInferenceEngine._raw_inference(engine, np.zeros((2, 2, 3), dtype=np.uint8))

    assert 0.86 < score < 0.90
