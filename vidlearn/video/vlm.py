"""Lokales Bild-Sprach-Modell (Qwen3.5, Apache-2.0): Objekte, Unterlagen und Bezüge benennen – ohne Annotation.

Für YouTube-Videos gibt es kein Label; der Prompt für die Objekterkennung (YOLOE) kommt dann von hier: Das Modell sieht
einige Schlüsselbilder des Clips und nennt die bewegten Objekte samt Synonymen (englisch), dazu Unterlagen und Bezüge.

**Datensicherheit:** Alles läuft lokal. Die Gewichte werden einmalig mit `scripts/setup_assets.py` geladen (nur
Download); danach lädt dieses Modul ausschließlich lokale Dateien (`local_files_only`, `HF_HUB_OFFLINE=1`,
`HF_HUB_DISABLE_TELEMETRY=1`, kein `trust_remote_code`). Bilder bleiben im Arbeitsspeicher; es gibt keinen Netzzugriff
(Test: `tests/test_vlm.py` blockiert Sockets). Optional: ohne `transformers`/Gewichte ist `vlm_available()` False und
die Pipeline arbeitet wie bisher mit `--object-prompt`.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

from vidlearn.paths import MODEL_DIR

DEFAULT_VLM = "Qwen/Qwen3.5-2B"
SECOND_VLM = "OpenGVLab/InternVL3_5-2B-HF"  # zweiter, unabhängiger Zuschauer (Apache-2.0; understand/agents.py)
VLM_DIR = MODEL_DIR / "vlm"
FRAME_WIDTH = 640  # Schlüsselbilder für das Modell verkleinern (weniger Bild-Tokens, weniger Grafikspeicher)


def model_path(model: str = DEFAULT_VLM) -> Path:
    return VLM_DIR / model.replace("/", "--")


def _offline() -> None:
    """Hugging-Face-Bibliotheken nie ins Netz lassen (vor dem Import von transformers aufrufen)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def vlm_available(model: str = DEFAULT_VLM) -> bool:
    try:
        import transformers  # noqa: F401
    except ImportError:
        return False
    return (model_path(model) / "config.json").exists()


def download_model(model: str = DEFAULT_VLM) -> Path:
    """Gewichte einmalig herunterladen (einziger Netzzugriff; nur von setup_assets.py aufgerufen)."""
    from huggingface_hub import snapshot_download

    out = model_path(model)
    snapshot_download(model, local_dir=str(out), allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model",
                                                                 "tokenizer*", "merges*", "vocab*"])  # fmt: skip
    return out


class LocalVLM:
    """Qwen3.5 lokal; lädt bei Bedarf und gibt den Grafikspeicher mit close() wieder frei."""

    def __init__(self, model: str = DEFAULT_VLM, device: str = "auto"):
        _offline()
        import torch
        import transformers

        path = model_path(model)
        if not (path / "config.json").exists():
            raise FileNotFoundError(f"VLM-Gewichte fehlen: {path} – einmalig: python scripts/setup_assets.py")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.processor = transformers.AutoProcessor.from_pretrained(path, local_files_only=True)
        cls = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(transformers, "AutoModelForMultimodalLM")
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.model = cls.from_pretrained(path, local_files_only=True, dtype=dtype).to(self.device).eval()
        self.name = model

    def ask(self, images: list[np.ndarray], prompt: str, max_new_tokens: int = 300) -> str:
        """Bilder (RGB, uint8) + Frage → Antworttext (deterministisch, ohne Sampling)."""
        import torch
        from PIL import Image

        content = []
        for im in images:
            h, w = im.shape[:2]
            s = min(1.0, FRAME_WIDTH / w)
            pil = Image.fromarray(np.ascontiguousarray(im)).resize((int(w * s), int(h * s))) if s < 1 else Image.fromarray(im)
            content.append({"type": "image", "image": pil})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors="pt").to(self.device)  # fmt: skip
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    def complete(self, batch: list[list[np.ndarray]], prompt: str, prefix: str, max_new_tokens: int = 16,
                 size: int = 4) -> list[tuple[str, float]]:  # fmt: skip
        """Dieselbe Frage zu mehreren Bilderlisten, der Anfang der Antwort ist vorgegeben (hält das Modell beim geforderten Format).
        Je Bilderliste (Fortsetzung, Sicherheit = kleinste Wahrscheinlichkeit der ersten drei Zeichen)."""
        import torch
        from PIL import Image

        def small(im):
            s = min(1.0, FRAME_WIDTH / max(im.shape[:2]))
            return Image.fromarray(np.ascontiguousarray(im)).resize((max(int(im.shape[1] * s), 32), max(int(im.shape[0] * s), 32)))

        pr, out = self.processor, []
        pr.tokenizer.padding_side = "left"
        for k in range(0, len(batch), size):
            part = batch[k:k + size]
            text = [pr.apply_chat_template([{"role": "user", "content": [{"type": "image"}] * len(ims) + [{"type": "text", "text": prompt}]}],
                                           add_generation_prompt=True, tokenize=False, enable_thinking=False) + prefix for ims in part]  # fmt: skip
            x = pr(text=text, images=[[small(im) for im in ims] for ims in part], return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                g = self.model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False, return_dict_in_generate=True, output_scores=True)
            seq = g.sequences[:, x["input_ids"].shape[1]:]
            p = torch.stack([torch.softmax(s.float(), -1).gather(1, seq[:, j:j + 1])[:, 0] for j, s in enumerate(g.scores[:3])], 1)
            out += list(zip(pr.batch_decode(seq, skip_special_tokens=True), p.min(1).values.cpu().tolist()))
        return out

    def close(self) -> None:
        import torch

        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------- Fragen
NAME_PROMPT = (
    "These frames are from one video of a person at a table who picks up objects by hand and puts them somewhere "
    "else. List the objects that the person moves, in the order they are moved. For each give a short English name "
    "an object detector would understand and 3 synonyms. Also list the objects they are put ON (supports, e.g. a "
    "plate or a book) and objects they are put NEXT TO (references). Never list the hand, arm, person or table. "
    'Answer only with JSON like {"moved": [{"name": "mug", "synonyms": ["cup", "coffee mug", "tea cup"]}], '
    '"supports": [{"name": "book", "synonyms": ["notebook"]}], "references": [{"name": "computer mouse", '
    '"synonyms": ["mouse"]}]}'
)
RELATION_PROMPT = (
    "Look at the {obj} in this image (the person has just put it down). Is it standing ON TOP of the {ref}, NEXT TO "
    "the {ref} (touching or close, on the same surface), or neither? Answer with one word: on, next_to or free."
)


def parse_json_answer(text: str) -> dict:
    """Erster JSON-Wert aus einer Modellantwort, tolerant gegenüber Codeblöcken, abschließenden Kommas und (wenn sonst
    keine doppelten vorkommen) einfachen Anführungszeichen. Antwortet das Modell mit einer Liste von Objekten (z. B. je
    Bild eines), werden deren Listen zusammengeführt. Leeres dict, wenn nichts lesbar ist."""
    s = re.sub(r"```(?:json)?", "", str(text))
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if not starts:
        return {}
    raw = s[min(starts):]
    candidates = [raw, re.sub(r",\s*([}\]])", r"\1", raw)]
    if '"' not in raw:
        candidates.append(candidates[-1].replace("'", '"'))
    value = None
    for c in candidates:
        try:
            value, _ = json.JSONDecoder().raw_decode(c)
            break
        except json.JSONDecodeError:
            continue
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        merged: dict = {}
        for item in value:
            if isinstance(item, dict):
                for k, v in item.items():
                    if isinstance(v, list):
                        merged.setdefault(k, []).extend(v)
                    else:
                        merged.setdefault(k, v)
        return merged
    return {}


def _entries(answer: dict, key: str) -> list[dict]:
    out = []
    for e in answer.get(key) or []:
        if isinstance(e, str):
            e = {"name": e, "synonyms": []}
        if isinstance(e, dict) and str(e.get("name", "")).strip():
            syn = [str(s).strip() for s in (e.get("synonyms") or []) if str(s).strip()]
            out.append({"name": str(e["name"]).strip().lower(), "synonyms": [s.lower() for s in syn]})
    return out


def prompt_from_answer(answer: dict) -> str | None:
    """Prompt-Gruppen für die Objekterkennung aus der Antwort ("name,syn1,syn2 / name2,…"), nur bewegte Objekte;
    doppelte Namen zusammengefasst. None, wenn kein bewegtes Objekt genannt wurde."""
    groups: list[list[str]] = []
    for e in _entries(answer, "moved"):
        terms = [t for t in [e["name"], *e["synonyms"]] if t and "," not in t and "/" not in t]
        if any(e["name"] in g for g in groups):
            continue
        groups.append(list(dict.fromkeys(terms))[:5])
    return " / ".join(",".join(g) for g in groups) if groups else None


def name_objects(vlm: LocalVLM, frames: list[np.ndarray]) -> dict:
    """Bewegte Objekte, Unterlagen, Bezüge aus Schlüsselbildern: {"moved": [...], "supports": [...], "references":
    [...], "raw": Antworttext}."""
    text = vlm.ask(frames, NAME_PROMPT)
    ans = parse_json_answer(text)
    return {"moved": _entries(ans, "moved"), "supports": _entries(ans, "supports"),
            "references": _entries(ans, "references"), "raw": text}  # fmt: skip


def check_relation(vlm: LocalVLM, frame: np.ndarray, obj: str, ref: str) -> str | None:
    """Relation von obj zu ref nach dem Ablegen: "on" | "next_to" | "free" | None (unklar)."""
    text = vlm.ask([frame], RELATION_PROMPT.format(obj=obj, ref=ref), max_new_tokens=8).lower()
    for key in ("next_to", "next to", "on", "free", "neither"):
        if key in text:
            return {"next to": "next_to", "neither": "free"}.get(key, key)
    return None
