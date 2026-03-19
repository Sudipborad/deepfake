"""Verify deepfake model checkpoints in models/.

Usage:
    python scripts/verify_checkpoints.py
"""

from __future__ import annotations

from pathlib import Path

import torch


def _extract_state_dict(obj):
    if isinstance(obj, dict):
        if "state_dict" in obj:
            return obj["state_dict"]
        if "model_state_dict" in obj:
            return obj["model_state_dict"]
    return obj


def _check_file(path: Path) -> dict:
    report = {
        "file": str(path),
        "exists": path.exists(),
        "keys": 0,
        "looks_like": "unknown",
        "error": None,
    }

    if not path.exists():
        report["error"] = "file not found"
        return report

    try:
        obj = torch.load(path, map_location="cpu")
        state = _extract_state_dict(obj)
        if not isinstance(state, dict):
            report["error"] = "checkpoint is not a state_dict-like object"
            return report

        report["keys"] = len(state)
        keys = set(state.keys())

        if any(k.startswith("classifier.") for k in keys):
            report["looks_like"] = "efficientnet"
        if any(k.startswith("heads.head") for k in keys):
            report["looks_like"] = "vit"
    except Exception as exc:
        report["error"] = str(exc)

    return report


def main() -> None:
    models_dir = Path("models")
    default_light = models_dir / "efficientnet_b4_finetuned.pth"
    default_heavy = models_dir / "vit_b16_finetuned.pth"

    print("[Verify] Checking expected checkpoint files...")
    for p in (default_light, default_heavy):
        r = _check_file(p)
        if r["error"]:
            print(f"- {r['file']}: ERROR: {r['error']}")
        else:
            print(f"- {r['file']}: ok, keys={r['keys']}, type={r['looks_like']}")

    print("\n[Verify] Listing all .pth files in models/ ...")
    if not models_dir.exists():
        print("- models/ directory does not exist")
        return

    pths = sorted(models_dir.glob("*.pth"))
    if not pths:
        print("- no .pth files found")
        return

    for path in pths:
        r = _check_file(path)
        if r["error"]:
            print(f"- {path.name}: ERROR: {r['error']}")
        else:
            print(f"- {path.name}: ok, keys={r['keys']}, type={r['looks_like']}")


if __name__ == "__main__":
    main()
