"""Klassenunabhängige Segmentierung im Video (SAM 2.1, Meta, Apache-2.0): Was liegt an dieser Stelle, und wohin
bewegt es sich?

Die Objekterkennung per Text (YOLOE) findet nur, was im Prompt steht und was sie gut kennt. Für die Frage "Welches
Objekt greift die Hand?" braucht es keinen Namen: Ein Punkt an der späteren Greifstelle im freien Bild vor dem Greifen
genügt SAM 2, um das Objekt zu segmentieren und seine Maske durch die Einstellung zu verfolgen (vorwärts und
rückwärts, mit Gedächtnis über Verdeckungen hinweg). Benannt wird das Objekt erst danach.

**Datensicherheit:** wie beim VLM (vidlearn/video/vlm.py) – die Gewichte lädt `scripts/setup_assets.py` einmalig
herunter, danach nur lokale Dateien (`local_files_only`, `HF_HUB_OFFLINE`), kein `trust_remote_code`, Bilder nur im
Arbeitsspeicher. Ohne transformers/Gewichte ist `segmenter_available()` False und die Pipeline nutzt den bisherigen
Zustands-Tracker.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vidlearn.paths import MODEL_DIR

DEFAULT_SEGMENTER = "facebook/sam2.1-hiera-small"
SEG_DIR = MODEL_DIR / "segment"
WORK_WIDTH = 960  # Bilder vor SAM verkleinern (intern ohnehin 1024 × 1024); Masken kommen in dieser Auflösung zurück


def segmenter_path(model: str = DEFAULT_SEGMENTER) -> Path:
    return SEG_DIR / model.replace("/", "--")


def segmenter_available(model: str = DEFAULT_SEGMENTER) -> bool:
    try:
        import transformers  # noqa: F401
    except ImportError:
        return False
    return (segmenter_path(model) / "model.safetensors").exists()


def download_segmenter(model: str = DEFAULT_SEGMENTER) -> Path:
    """Gewichte einmalig herunterladen (einziger Netzzugriff; nur von setup_assets.py aufgerufen)."""
    from huggingface_hub import snapshot_download

    out = segmenter_path(model)
    snapshot_download(model, local_dir=str(out), allow_patterns=["*.json", "model.safetensors"])
    return out


def resize_frames(frames: list[np.ndarray], width: int = WORK_WIDTH) -> tuple[list[np.ndarray], float]:
    """Bilder auf Arbeitsbreite verkleinern; zweite Rückgabe = Faktor (Arbeits- / Originalkoordinaten)."""
    h, w = frames[0].shape[:2]
    s = min(1.0, width / w)
    if s >= 1.0:
        return [np.ascontiguousarray(f) for f in frames], 1.0
    size = (int(round(w * s)), int(round(h * s)))
    return [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames], s


class VideoSegmenter:
    """SAM 2.1 lokal; lädt bei Bedarf und gibt den Grafikspeicher mit close() wieder frei."""

    def __init__(self, model: str = DEFAULT_SEGMENTER, device: str = "auto"):
        from vidlearn.video.vlm import _offline

        _offline()
        import torch
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        path = segmenter_path(model)
        if not (path / "model.safetensors").exists():
            raise FileNotFoundError(f"SAM-Gewichte fehlen: {path} – einmalig: python scripts/setup_assets.py")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.processor = Sam2VideoProcessor.from_pretrained(path, local_files_only=True)
        self.model = Sam2VideoModel.from_pretrained(path, local_files_only=True).to(self.device, dtype=self.dtype).eval()
        self.name = model
        self.path = path
        self._img = self._img_proc = None  # Bildmodell (gleiche Gewichte) für Maskenvorschläge, bei Bedarf geladen

    def proposals(self, rgb: np.ndarray, points, labels, box=None) -> list[tuple[np.ndarray, float, float]]:
        """Alle Maskenvorschläge zu einer Markierung in einem Bild (SAM-Bildmodell, mehrere Größen: Teil, Fläche,
        ganzes Objekt). Die Videoverfolgung nimmt sonst den Vorschlag mit der höchsten geschätzten Güte – bei einem
        Zauberwürfel ist das ein einzelnes Farbfeld. Liste (Maske bool, geschätzte Güte, Objekt-Logit), größte zuerst."""
        import torch

        if self._img is None:
            from transformers import Sam2Model, Sam2Processor
            from transformers.utils import logging as hf_logging

            level = hf_logging.get_verbosity()
            hf_logging.set_verbosity_error()  # (Hinweis "sam2_video-Gewichte in Sam2Model" – beabsichtigt)
            try:
                self._img = Sam2Model.from_pretrained(self.path, local_files_only=True).to(self.device, dtype=self.dtype).eval()
                self._img_proc = Sam2Processor.from_pretrained(self.path, local_files_only=True)
            finally:
                hf_logging.set_verbosity(level)
        kw = {}
        if points is not None and len(points):
            kw["input_points"] = [[[[float(x), float(y)] for x, y in points]]]
            kw["input_labels"] = [[[int(v) for v in labels]]]
        if box is not None:
            kw["input_boxes"] = [[[float(v) for v in box]]]
        inp = self._img_proc(images=rgb, return_tensors="pt", **kw).to(self.device)
        args = {k: (v.to(self.dtype) if v.dtype.is_floating_point else v) for k, v in inp.items() if k != "original_sizes"}
        with torch.inference_mode():
            out = self._img(**args, multimask_output=True)
        masks = self._img_proc.post_process_masks(out.pred_masks.float().cpu(), inp["original_sizes"].cpu())[0][0]
        iou = out.iou_scores.float().cpu().numpy().reshape(-1)
        logit = float(out.object_score_logits.float().reshape(-1)[0].cpu())
        res = [(masks[k].numpy().astype(bool), float(iou[k]), logit) for k in range(masks.shape[0])]
        return sorted(res, key=lambda r: -int(r[0].sum()))

    def track(self, frames: list[np.ndarray], prompt_frame: int, points, labels, box=None,
              forward: bool = True, backward: bool = False) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """Ein Objekt per Punkten (x, y; Label 1 = gehört dazu, 0 = gehört nicht dazu) und/oder Box (x0, y0, x1, y1)
        im Bild `prompt_frame` markieren und durch die Bildfolge verfolgen.

        frames: RGB-Bilder (uint8) in Arbeitsauflösung, Koordinaten ebenso. Gibt (Masken (T, H, W) bool, Objekt-Score
        (T,) – Logit "Objekt vorhanden", NaN für nicht verfolgte Bilder) zurück."""
        import torch

        T = len(frames)
        H, W = frames[0].shape[:2]
        masks = np.zeros((T, H, W), bool)
        score = np.full(T, np.nan)
        with torch.inference_mode():
            session = self.processor.init_video_session(video=frames, inference_device=self.device,
                                                        video_storage_device="cpu", dtype=self.dtype)  # fmt: skip
            kw = {}
            if points is not None and len(points):
                kw["input_points"] = [[[[float(x), float(y)] for x, y in points]]]
                kw["input_labels"] = [[[int(v) for v in labels]]]
            if box is not None:
                kw["input_boxes"] = [[[float(v) for v in box]]]
            self.processor.add_inputs_to_inference_session(session, frame_idx=int(prompt_frame), obj_ids=1, **kw)
            out = self.model(inference_session=session, frame_idx=int(prompt_frame))
            self._store(out, masks, score, H, W)
            for reverse, wanted in ((False, forward), (True, backward)):
                if not wanted:
                    continue
                for out in self.model.propagate_in_video_iterator(session, start_frame_idx=int(prompt_frame), reverse=reverse):
                    self._store(out, masks, score, H, W)
        return masks, score

    def stream(self, frames, points, labels, box=None, mask=None):
        """Wie track(), aber Bild für Bild vorwärts (Generator): das erste Bild trägt die Markierung (Punkte/Box oder
        eine fertige Maske, z. B. aus proposals()). Liefert je Bild (Maske (H, W) bool, Objekt-Logit). Der Aufrufer
        kann jederzeit abbrechen – unnötige Bilder werden nie verarbeitet (früher Abbruch, wenn sich an einer
        Greif-Kandidatenstelle nichts bewegt)."""
        import torch

        with torch.inference_mode():
            session = self.processor.init_video_session(inference_device=self.device, dtype=self.dtype)
            for i, rgb in enumerate(frames):
                inputs = self.processor(images=rgb, device=self.device, return_tensors="pt")
                if i == 0 and mask is not None:
                    self.processor.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=1,
                                                                   input_masks=np.asarray(mask, np.float32),
                                                                   original_size=inputs.original_sizes[0])  # fmt: skip
                elif i == 0:
                    kw = {}
                    if points is not None and len(points):
                        kw["input_points"] = [[[[float(x), float(y)] for x, y in points]]]
                        kw["input_labels"] = [[[int(v) for v in labels]]]
                    if box is not None:
                        kw["input_boxes"] = [[[float(v) for v in box]]]
                    self.processor.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=1,
                                                                   original_size=inputs.original_sizes[0], **kw)  # fmt: skip
                out = self.model(inference_session=session, frame=inputs.pixel_values[0].to(self.dtype))
                m = self.processor.post_process_masks([out.pred_masks], original_sizes=inputs.original_sizes, binarize=True)[0]
                logit = float(out.object_score_logits.float().reshape(-1)[0].cpu()) if out.object_score_logits is not None else np.nan
                yield m[0, 0].cpu().numpy().astype(bool), logit

    def _store(self, out, masks, score, H, W) -> None:
        m = self.processor.post_process_masks([out.pred_masks], original_sizes=[[H, W]], binarize=True)[0]
        masks[out.frame_idx] = m[0, 0].cpu().numpy().astype(bool)
        if out.object_score_logits is not None:
            score[out.frame_idx] = float(out.object_score_logits.float().reshape(-1)[0].cpu())

    def close(self) -> None:
        import torch

        del self.model
        self._img = self._img_proc = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def mask_box(mask: np.ndarray) -> np.ndarray | None:
    """Umschließende Box (x, y, w, h) einer Maske oder None, wenn leer."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1], float)


def mask_center(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return np.array([xs.mean(), ys.mean()])
