"""Basic behavior tests for fusion engine state transitions."""

from __future__ import annotations

from core.fusion_engine import FusionEngine


def test_verified_path() -> None:
    engine = FusionEngine(analysis_duration=1.0, face_hold_duration=0.0)
    t0 = 0.0

    # WAITING -> FACE_DETECTED
    engine.update(now_ts=t0, face_present=True)
    # FACE_DETECTED -> ANALYZING
    engine.update(now_ts=t0 + 0.01, face_present=True)

    pkg = None
    for i in range(5):
        pkg = engine.update(
            now_ts=t0 + 0.2 + i * 0.2,
            face_present=True,
            deepfake_score=0.05,
            blink_pattern_score=0.2,
        )

    assert pkg is not None
    assert pkg.risk_score < 35.0


def test_rejected_path() -> None:
    engine = FusionEngine(analysis_duration=1.0, face_hold_duration=0.0)
    t0 = 0.0
    engine.update(now_ts=t0, face_present=True)
    engine.update(now_ts=t0 + 0.01, face_present=True)

    pkg = None
    for i in range(5):
        pkg = engine.update(
            now_ts=t0 + 0.2 + i * 0.2,
            face_present=True,
            deepfake_score=0.95,
            blink_pattern_score=0.9,
        )

    assert pkg is not None
    assert pkg.risk_score >= 66.0
