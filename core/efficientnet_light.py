"""Light-mode model loader (EfficientNet-B4)."""

from __future__ import annotations


def load_light_model():
    """Load an EfficientNet-B4 backbone when torchvision is available.

    Returns None when dependencies are unavailable so the pipeline can
    continue in scaffold mode.
    """
    try:
        import torchvision.models as models
    except Exception:
        return None

    return models.efficientnet_b4(weights="IMAGENET1K_V1")