"""Entry point for the Deepfake Verifier system."""

from __future__ import annotations

import time

import cv2

from config import load_config
from core.blink_detector import BlinkDetector
from core.camera import CameraStream
from core.face_detector import FaceDetector
from core.fusion_engine import FusionEngine
from core.model_inference import ModelInferenceEngine
from display.renderer import Renderer


def run() -> None:
	cfg = load_config()
	switch_popup_text: str | None = None
	switch_popup_until: float = 0.0

	camera = CameraStream(camera_index=cfg.camera_index)
	face_detector = FaceDetector(
		max_num_faces=1,
		min_detection_confidence=cfg.mp_min_detection_confidence,
		min_tracking_confidence=cfg.mp_min_tracking_confidence,
	)
	blink_detector = BlinkDetector(ear_threshold=cfg.ear_threshold)
	model_engine = ModelInferenceEngine(
		mode=cfg.mode,
		frame_buffer_size=cfg.frame_buffer_size,
		light_checkpoint_path=cfg.light_checkpoint_path,
		heavy_checkpoint_path=cfg.heavy_checkpoint_path,
		real_class_index=cfg.real_class_index,
		fake_class_index=cfg.fake_class_index,
	)
	print(f"[Startup] {model_engine.model_status()}")
	if cfg.require_finetuned_weights and not model_engine.using_finetuned:
		print("[Startup] require_finetuned_weights=True but no fine-tuned checkpoint was loaded.")
		print("[Startup] Add checkpoints in models/ and restart.")
		camera.release()
		face_detector.close()
		return
	fusion_engine = FusionEngine(
		analysis_duration=cfg.analysis_duration,
		face_hold_duration=cfg.face_hold_duration,
		waiting_face_gap_tolerance=cfg.waiting_face_gap_tolerance,
		analyzing_face_absence_tolerance=cfg.analyzing_face_absence_tolerance,
		verified_threshold=cfg.verified_threshold,
		rejected_threshold=cfg.rejected_threshold,
	)
	renderer = Renderer(mode=cfg.mode)

	try:
		while True:
			ok, frame = camera.read()
			if not ok or frame is None:
				if camera.too_many_failures():
					print("Camera error: too many capture failures.")
					break
				continue

			landmarks = face_detector.detect(frame)
			face_present = landmarks is not None

			deepfake_score = None
			blink_score = None
			if face_present:
				if len(landmarks.landmarks_norm) >= 388:
					blink_metrics = blink_detector.process(landmarks.landmarks_norm)
					blink_score = blink_metrics.blink_pattern_score
				deepfake_score = model_engine.infer_frame(frame)

			verdict_pkg = fusion_engine.update(
				now_ts=time.time(),
				face_present=face_present,
				deepfake_score=deepfake_score,
				blink_pattern_score=blink_score,
			)
			now_ts = time.time()
			active_popup = switch_popup_text if now_ts < switch_popup_until else None

			annotated = renderer.render(
				frame,
				verdict_pkg,
				detection=landmarks,
				warning=model_engine.last_warning,
				strict_mode=cfg.require_finetuned_weights,
				popup_message=active_popup,
			)
			cv2.imshow("Deepfake Verifier", annotated)

			key = cv2.waitKey(1) & 0xFF
			if key in (ord("q"), ord("Q")):
				break
			if key in (ord("m"), ord("M")):
				target_mode = "heavy" if cfg.mode == "light" else "light"
				previous_mode = cfg.mode
				model_engine.switch_mode(target_mode)

				if cfg.require_finetuned_weights and not model_engine.using_finetuned:
					print(
						"[ModeSwitch] Blocked: require_finetuned_weights=True and "
						f"target mode '{target_mode}' has no valid fine-tuned checkpoint."
					)
					switch_popup_text = "SWITCH BLOCKED: strict mode requires valid fine-tuned checkpoint"
					switch_popup_until = time.time() + 2.0
					model_engine.switch_mode(previous_mode)
					cfg.mode = previous_mode
				else:
					cfg.mode = target_mode
					print(f"[ModeSwitch] {model_engine.model_status()}")
					renderer.set_mode(cfg.mode)
			if key in (ord("r"), ord("R")):
				fusion_engine.reset()
	finally:
		camera.release()
		face_detector.close()
		cv2.destroyAllWindows()


if __name__ == "__main__":
	run()
