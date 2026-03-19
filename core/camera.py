"""Camera capture module."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2


class CameraStream:
	"""Reads frames from a webcam and handles transient capture failures."""

	def __init__(self, camera_index: int = 0) -> None:
		self.cap = cv2.VideoCapture(camera_index)
		self._last_frame = None
		self._failures = 0

	def read(self) -> Tuple[bool, Optional[object]]:
		ok, frame = self.cap.read()
		if ok:
			self._last_frame = frame
			self._failures = 0
			return True, frame

		self._failures += 1
		if self._last_frame is not None:
			return True, self._last_frame
		return False, None

	def too_many_failures(self, max_failures: int = 10) -> bool:
		return self._failures >= max_failures

	def release(self) -> None:
		if self.cap is not None:
			self.cap.release()
