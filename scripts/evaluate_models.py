"""Evaluate light/heavy models on a small video dataset and report accuracy.

Usage:
    python scripts/evaluate_models.py --mode light --dataset dataset/ci_smoke

This script samples frames from videos, runs `ModelInferenceEngine`, and
computes per-video predictions (mean score) and overall metrics.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from statistics import mean
from typing import Iterable

import cv2

from core.model_inference import ModelInferenceEngine


def iter_videos(dataset_root: Path) -> Iterable[tuple[Path, int]]:
    # Expect dataset_root/real and dataset_root/fake
    for label_dir, label in (("real", 0), ("fake", 1)):
        d = dataset_root / label_dir
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv"):
                yield p, label


def score_video(engine: ModelInferenceEngine, video_path: Path, frame_skip: int = 5) -> float:
    cap = cv2.VideoCapture(str(video_path))
    scores = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_skip == 0:
            try:
                s = engine.infer_frame(frame)
            except Exception:
                s = 0.5
            scores.append(float(s))
        frame_idx += 1
    cap.release()
    if not scores:
        return 0.5
    return mean(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate models on a small video dataset")
    parser.add_argument("--mode", choices=("light", "heavy"), default="light")
    parser.add_argument("--light-checkpoint", default=None)
    parser.add_argument("--heavy-checkpoint", default=None)
    parser.add_argument("--dataset", default="dataset/ci_smoke")
    parser.add_argument("--frame-skip", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    dataset_root = Path(args.dataset)
    if not dataset_root.exists():
        raise SystemExit(f"Dataset folder not found: {dataset_root}")

    engine = ModelInferenceEngine(
        mode=args.mode,
        light_checkpoint_path=args.light_checkpoint,
        heavy_checkpoint_path=args.heavy_checkpoint,
    )

    y_true = []
    y_pred = []
    print(f"Using model status: {engine.model_status()}")
    for vid_path, label in iter_videos(dataset_root):
        score = score_video(engine, vid_path, frame_skip=args.frame_skip)
        pred = 1 if score >= args.threshold else 0
        y_true.append(label)
        y_pred.append(pred)
        print(f"{vid_path.name}: score={score:.4f} -> pred={pred} (true={label})")

    if not y_true:
        print("No videos found in dataset.")
        return

    # Compute metrics without external dependencies
    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    acc = correct / total

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (prec * recall) / (prec + recall) if (prec + recall) > 0 else 0.0

    print("\nSummary:")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}  Recall: {recall:.4f}  F1: {f1:.4f}")
    print("Confusion matrix (rows=true [real,fake], cols=pred [real,fake]):")
    print([[tn, fp], [fn, tp]])


if __name__ == "__main__":
    main()
