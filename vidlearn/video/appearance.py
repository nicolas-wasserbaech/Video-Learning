"""Aussehen von Objekten vergleichen (DINOv2-small, Meta, Apache-2.0): Ist das dasselbe Objekt – auch aus einer
anderen Kamera, unter anderem Licht, teilweise verdeckt?

Farbprofile (object_states.color_hist) trennen dafür schlecht: Dieselbe Tasse hatte in TT1 zwischen Start und Ablage
einen Bhattacharyya-Abstand von 0,6. DINOv2 liefert allgemeine Bildmerkmale, die Form und Textur erfassen; verglichen
wird die Kosinus-Ähnlichkeit der Einbettungen maskierter Ausschnitte (carries.masked_crop, Hintergrund grau).

**Datensicherheit:** wie VLM/SAM – Gewichte einmalig über `scripts/setup_assets.py`, danach nur lokal
(`local_files_only`, `HF_HUB_OFFLINE`), kein `trust_remote_code`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vidlearn.paths import MODEL_DIR

DEFAULT_ENCODER = "facebook/dinov2-small"
ENC_DIR = MODEL_DIR / "appearance"


def encoder_path(model: str = DEFAULT_ENCODER) -> Path:
    return ENC_DIR / model.replace("/", "--")


def encoder_available(model: str = DEFAULT_ENCODER) -> bool:
    try:
        import transformers  # noqa: F401
    except ImportError:
        return False
    return (encoder_path(model) / "model.safetensors").exists()


def download_encoder(model: str = DEFAULT_ENCODER) -> Path:
    """Gewichte einmalig herunterladen (einziger Netzzugriff; nur von setup_assets.py aufgerufen)."""
    from huggingface_hub import snapshot_download

    out = encoder_path(model)
    snapshot_download(model, local_dir=str(out), allow_patterns=["*.json", "model.safetensors"])
    return out


class AppearanceEncoder:
    def __init__(self, model: str = DEFAULT_ENCODER, device: str = "auto"):
        from vidlearn.video.vlm import _offline

        _offline()
        import torch
        from transformers import AutoImageProcessor, AutoModel

        path = encoder_path(model)
        if not (path / "model.safetensors").exists():
            raise FileNotFoundError(f"Gewichte fehlen: {path} – einmalig: python scripts/setup_assets.py")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).to(self.device).eval()

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        """Einbettungen (N, D), L2-normiert: CLS-Token und Mittel der Bildfelder aneinandergehängt."""
        import torch

        if not crops:
            return np.zeros((0, 2 * self.model.config.hidden_size), np.float32)
        with torch.inference_mode():
            inputs = self.processor(images=list(crops), return_tensors="pt").to(self.device)
            h = self.model(**inputs).last_hidden_state
            e = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
            e = torch.nn.functional.normalize(e, dim=1)
        return e.float().cpu().numpy()

    def close(self) -> None:
        import torch

        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def similarity(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    """Kosinus-Ähnlichkeit zweier Einbettungen (None, wenn eine fehlt)."""
    if a is None or b is None:
        return None
    return float(np.dot(a, b))
