"""Zuschauer "Bewegung": InternVideo2 L/14, ein zweites Video-Modell mit denselben 174 Handlungsklassen wie V-JEPA 2 (action.py).

Anders vortrainiert (aus dem großen InternVideo2 destilliert statt JEPA), aber auf denselben Videos (Something-Something v2)
feinabgestimmt: Ob es sich an anderen Stellen irrt, muss gemessen werden.

Schlanker Nachbau nur für die Anwendung: Der Originalcode (OpenGVLab/InternVideo, Apache-2.0) verlangt flash_attn, das unter Windows
kaum zu installieren ist. Rechenweg und Parameternamen sind dieselben. Für die Gewichte nennt die Quelle keine Lizenz.

Das Modell sieht 8 Bilder. Damit es dieselben 16 Bilder bekommt wie V-JEPA 2, schaut es zweimal (gerade und ungerade Bilder), und die
Wahrscheinlichkeiten werden gemittelt. Gewichte einmalig über scripts/setup_assets.py --gremium; danach nur lokale Dateien."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vidlearn.paths import MODEL_DIR
from vidlearn.understand.action import MEAN, STD

REPO, REVISION = "OpenGVLab/InternVideo2_distillation_models", "449f7ea1d7d3b70b6b5630e70d238b44d3b7aaac"
FILE = "stage1/L14/L14_ft_ssv2_f8/pytorch_model.bin"
SHA256 = "8e7a7383bb39f27a0978deaf21905e9f87fd877c4eaf4376429389e6c816bed4"
WEIGHTS = MODEL_DIR / "action" / "OpenGVLab--InternVideo2-L14-ssv2" / "model.safetensors"
SIDE, FRAMES, PATCH, CLASSES = 224, 8, 14, 174


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        return self.weight * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


class Scale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return (x.float() * self.gamma.float()).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv, self.proj = nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, dim)
        self.q_norm, self.k_norm = RMSNorm(dim), RMSNorm(dim)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, -1)
        q, k, v = (a.unflatten(-1, (self.heads, -1)).transpose(1, 2) for a in (self.q_norm(q), self.k_norm(k), v))
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1, self.attn, self.ls1 = RMSNorm(dim), Attention(dim, heads), Scale(dim)
        self.norm2, self.mlp, self.ls2 = RMSNorm(dim), nn.ModuleDict({"fc1": nn.Linear(dim, 4 * dim), "fc2": nn.Linear(4 * dim, dim)}), Scale(dim)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp["fc2"](F.gelu(self.mlp["fc1"](self.norm2(x)))))


class Pool(nn.Module):
    """Aufmerksamkeit des Mittelwerts auf alle Bildstellen."""

    def __init__(self, dim: int, heads: int, out: int):
        super().__init__()
        self.heads = heads
        self.norm1_q, self.norm1_k, self.norm1_v = (nn.LayerNorm(dim, eps=1e-5) for _ in range(3))
        self.cross_attn = nn.Module()
        for n in "qkv":
            setattr(self.cross_attn, n, nn.Linear(dim, dim, bias=False))
            setattr(self.cross_attn, f"{n}_bias", nn.Parameter(torch.zeros(dim)))
        self.cross_attn.proj = nn.Linear(dim, out)

    def forward(self, x):
        a = self.cross_attn
        ins = {"q": self.norm1_q(x.mean(1, keepdim=True)), "k": self.norm1_k(x), "v": self.norm1_v(x)}
        q, k, v = (F.linear(ins[n], getattr(a, n).weight, getattr(a, f"{n}_bias")).unflatten(-1, (self.heads, -1)).transpose(1, 2) for n in "qkv")
        return a.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)).squeeze(1)


class InternVideo2(nn.Module):
    """(B, 3, FRAMES, SIDE, SIDE), normiert → (B, CLASSES)."""

    def __init__(self, dim: int = 1024, depth: int = 24, heads: int = 16, out: int = 768, pool_heads: int = 16):
        super().__init__()
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv3d(3, dim, (1, PATCH, PATCH), (1, PATCH, PATCH))})
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, FRAMES * (SIDE // PATCH) ** 2 + 1, dim))
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.clip_projector = Pool(dim, pool_heads, out)
        self.fc_norm, self.head = nn.LayerNorm(out), nn.Linear(out, CLASSES)

    def forward(self, x):
        x = self.patch_embed["proj"](x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1) + self.pos_embed
        for b in self.blocks:
            x = b(x)
        return self.head(self.fc_norm(self.clip_projector(x)))


def available() -> bool:
    return WEIGHTS.exists()


def convert(source: Path, target: Path = WEIGHTS) -> Path:
    """Heruntergeladene PyTorch-Datei prüfen (Prüfsumme, nur Zahlen – kein ausführbarer Inhalt) und als safetensors ablegen."""
    import hashlib

    from safetensors.torch import save_file

    with open(source, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Prüfsumme falsch: {source}")
    sd = torch.load(source, map_location="cpu", weights_only=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in sd.items()}, str(target))
    return target


def download() -> Path:
    """Gewichte einmalig herunterladen (nur von setup_assets.py aufgerufen)."""
    from huggingface_hub import hf_hub_download

    f = Path(hf_hub_download(REPO, FILE, revision=REVISION, local_dir=str(WEIGHTS.parent / "laden")))
    convert(f)
    f.unlink()
    return WEIGHTS


class MotionWatcher:
    """Klassen-Wahrscheinlichkeiten von InternVideo2 für gebündelte Bildfolgen (B, 16, SIDE, SIDE, 3), wie action.ActionWatcher."""

    side = SIDE

    def __init__(self, weights: Path = WEIGHTS):
        from safetensors.torch import load_file

        if not Path(weights).exists():
            raise FileNotFoundError(f"Gewichte fehlen: {weights} – einmalig: python scripts/setup_assets.py --gremium")
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.dev == "cuda" else torch.float32
        with torch.device("meta"):
            self.model = InternVideo2()
        self.model.load_state_dict(load_file(str(weights)), assign=True)
        self.model = self.model.to(self.dev, self.dtype).eval()

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(batch).to(self.dev).permute(0, 4, 1, 2, 3).float() / 255
        mean, std = (torch.tensor(v, device=self.dev).view(1, 3, 1, 1, 1) for v in (MEAN, STD))
        x = ((x - mean) / std).to(self.dtype)
        with torch.no_grad():
            return torch.stack([torch.softmax(self.model(x[:, :, i::2]).float(), -1) for i in (0, 1)]).mean(0).cpu().numpy()

    def close(self) -> None:
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
