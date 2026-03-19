"""Fusion verdict engine and state machine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


WAITING = "WAITING"
FACE_DETECTED = "FACE_DETECTED"
ANALYZING = "ANALYZING"
VERDICT = "VERDICT"
RESET = "RESET"


@dataclass
class VerdictPackage:
    state: str
    risk_score: float
    time_remaining: float
    verdict: Optional[str]
    deepfake_score: float
    blink_score: float


class FusionEngine:
    def __init__(
        self,
        analysis_duration: float = 10.0,
        face_hold_duration: float = 3.0,
        waiting_face_gap_tolerance: float = 0.4,
        analyzing_face_absence_tolerance: float = 2.0,
        verified_threshold: float = 35.0,
        rejected_threshold: float = 66.0,
    ) -> None:
        self.analysis_duration = analysis_duration
        self.face_hold_duration = face_hold_duration
        self.waiting_face_gap_tolerance = waiting_face_gap_tolerance
        self.analyzing_face_absence_tolerance = analyzing_face_absence_tolerance
        self.verified_threshold = verified_threshold
        self.rejected_threshold = rejected_threshold
        self.reset()

    def reset(self) -> None:
        self.state = WAITING
        self.face_seen_since: Optional[float] = None
        self.last_face_ts: Optional[float] = None
        self.analysis_start: Optional[float] = None
        self.verdict_start: Optional[float] = None
        self.deepfake_scores: list[float] = []
        self.blink_scores: list[float] = []
        self.last_risk = 50.0
        self.last_verdict: Optional[str] = None

    def _weighted_average(self, values: list[float]) -> float:
        if not values:
            return 0.5
        weights = list(range(1, len(values) + 1))
        return sum(v * w for v, w in zip(values, weights)) / sum(weights)

    def _compute_risk(self) -> float:
        has_deepfake = len(self.deepfake_scores) > 0
        has_blink = len(self.blink_scores) > 0

        deepfake = self._weighted_average(self.deepfake_scores)
        blink = self._weighted_average(self.blink_scores)

        if has_deepfake and has_blink:
            return deepfake * 60.0 + blink * 40.0
        if has_deepfake:
            return deepfake * 100.0
        if has_blink:
            return blink * 100.0
        return 50.0

    def _to_verdict(self, risk_score: float) -> str:
        if risk_score <= self.verified_threshold:
            return "VERIFIED"
        if risk_score >= self.rejected_threshold:
            return "REJECTED"
        return "SUSPICIOUS"

    def update(
        self,
        now_ts: float,
        face_present: bool,
        deepfake_score: Optional[float] = None,
        blink_pattern_score: Optional[float] = None,
    ) -> VerdictPackage:
        if self.state == WAITING:
            if face_present:
                self.face_seen_since = self.face_seen_since or now_ts
                self.last_face_ts = now_ts
                if now_ts - self.face_seen_since >= self.face_hold_duration:
                    self.state = FACE_DETECTED
            else:
                if self.last_face_ts is None or (now_ts - self.last_face_ts) > self.waiting_face_gap_tolerance:
                    self.face_seen_since = None

        elif self.state == FACE_DETECTED:
            self.state = ANALYZING
            self.analysis_start = now_ts

        elif self.state == ANALYZING:
            if face_present:
                self.last_face_ts = now_ts

            if not face_present and (
                self.last_face_ts is None or (now_ts - self.last_face_ts) > self.analyzing_face_absence_tolerance
            ):
                self.state = WAITING
                self.face_seen_since = None
                self.analysis_start = None
                self.deepfake_scores.clear()
                self.blink_scores.clear()
            else:
                if deepfake_score is not None:
                    self.deepfake_scores.append(float(deepfake_score))
                if blink_pattern_score is not None:
                    self.blink_scores.append(float(blink_pattern_score))
                self.last_risk = self._compute_risk()
                elapsed = now_ts - (self.analysis_start or now_ts)
                if elapsed >= self.analysis_duration:
                    self.last_verdict = self._to_verdict(self.last_risk)
                    self.state = VERDICT
                    self.verdict_start = now_ts

        elif self.state == VERDICT:
            if now_ts - (self.verdict_start or now_ts) >= 5.0:
                self.state = RESET

        elif self.state == RESET:
            self.reset()

        time_remaining = 0.0
        if self.state == ANALYZING and self.analysis_start is not None:
            time_remaining = max(0.0, self.analysis_duration - (now_ts - self.analysis_start))

        deepfake_avg = self._weighted_average(self.deepfake_scores)
        blink_avg = self._weighted_average(self.blink_scores)

        return VerdictPackage(
            state=self.state,
            risk_score=self.last_risk,
            time_remaining=time_remaining,
            verdict=self.last_verdict if self.state in (VERDICT, RESET) else None,
            deepfake_score=deepfake_avg,
            blink_score=blink_avg,
        )
