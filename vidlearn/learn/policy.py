"""Zielkonditionierte Policy mit Aktions-Chunks (Behavior Cloning, reines PyTorch).

Ein MLP sagt aus den Zustandsmerkmalen (features.py) die nächsten H Aktionen voraus (relativ zum aktuellen TCP);
ausgeführt werden die ersten `exec_steps`, dann wird neu geplant (receding horizon). L1-Verlust auf normierten
Größen, leichtes Rauschen auf den Merkmalen beim Training.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from vidlearn.learn.features import ACTION_DIM, chunk_to_actions, quat_yaw, state_features
from vidlearn.task.grounding import Grounding


@dataclass
class PolicyConfig:
    horizon: int = 16  # vorhergesagte Schritte (0,8 s)
    exec_steps: int = 8  # davon ausgeführt, dann neu geplant
    hidden: int = 512
    layers: int = 3
    steps: int = 20000  # Gradientenschritte
    batch: int = 512
    lr: float = 3e-4
    weight_decay: float = 1e-4
    obs_noise: float = 0.02  # Rauschen auf den normierten Merkmalen beim Training
    val_frac: float = 0.05  # Anteil der Episoden für die Validierung
    seed: int = 0


class ChunkMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 512, layers: int = 3):
        super().__init__()
        mods: list[nn.Module] = []
        d = in_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU()]
            d = hidden
        mods.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class Policy:
    model: ChunkMLP
    cfg: PolicyConfig
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray
    grounding: Grounding
    cubes: tuple
    meta: dict = field(default_factory=dict)

    @torch.no_grad()
    def predict(self, feats: np.ndarray) -> np.ndarray:
        """(N, F) Merkmale → (N, H, 5) Aktions-Chunks (relativ zum TCP)."""
        self.model.eval()
        dev = next(self.model.parameters()).device
        x = torch.as_tensor((np.asarray(feats, np.float32) - self.x_mean) / self.x_std, device=dev)
        y = self.model(x).cpu().numpy().reshape(len(x), self.cfg.horizon, ACTION_DIM)
        return y * self.y_std + self.y_mean

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.model.state_dict(), "cfg": asdict(self.cfg), "x_mean": self.x_mean,
                    "x_std": self.x_std, "y_mean": self.y_mean, "y_std": self.y_std,
                    "grounding": self.grounding.to_dict(), "cubes": list(self.cubes), "meta": self.meta}, path)  # fmt: skip
        return path

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "Policy":
        d = torch.load(path, map_location=device, weights_only=False)
        cfg = PolicyConfig(**d["cfg"])
        model = ChunkMLP(len(d["x_mean"]), cfg.horizon * ACTION_DIM, cfg.hidden, cfg.layers).to(device)
        model.load_state_dict(d["state_dict"])
        return cls(model, cfg, d["x_mean"], d["x_std"], d["y_mean"], d["y_std"], Grounding.from_dict(d["grounding"]),
                   tuple(d["cubes"]), d.get("meta", {}))  # fmt: skip


def _device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def train_policy(data, cfg: PolicyConfig | None = None, device: str = "auto", log_every: int = 2000,
                 progress: bool = True) -> tuple[Policy, list[dict]]:  # fmt: skip
    """BC-Training auf einem DemoData-Datensatz. Gibt (Policy, Verlauf) zurück."""
    cfg = cfg or PolicyConfig()
    dev = _device(device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    x, y = data.training_arrays(cfg.horizon)
    n_ep = len(data.episodes)
    n_val = int(round(cfg.val_frac * n_ep)) if n_ep >= 20 else 0
    val_eps = set(rng.choice(n_ep, n_val, replace=False).tolist()) if n_val else set()
    is_val = np.isin(data.episode, list(val_eps))
    x_mean, x_std = x[~is_val].mean(0), np.maximum(x[~is_val].std(0), 1e-3)
    yf = y[~is_val].reshape(-1, ACTION_DIM)
    y_mean, y_std = yf.mean(0), np.maximum(yf.std(0), 1e-3)
    xn = torch.as_tensor((x - x_mean) / x_std, dtype=torch.float32, device=dev)
    yn = torch.as_tensor(((y - y_mean) / y_std).reshape(len(y), -1), dtype=torch.float32, device=dev)
    tr_idx = torch.as_tensor(np.flatnonzero(~is_val), device=dev)
    va_idx = torch.as_tensor(np.flatnonzero(is_val), device=dev)

    model = ChunkMLP(x.shape[1], cfg.horizon * ACTION_DIM, cfg.hidden, cfg.layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=0.05)
    history = []
    t0 = time.time()
    run = 0.0
    for step in range(1, cfg.steps + 1):
        model.train()
        b = tr_idx[torch.randint(len(tr_idx), (cfg.batch,), device=dev)]
        xb = xn[b] + cfg.obs_noise * torch.randn_like(xn[b])
        loss = (model(xb) - yn[b]).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        lv = loss.item()
        run = 0.98 * run + 0.02 * lv if step > 1 else lv
        if step % log_every == 0 or step == cfg.steps:
            val = None
            if len(va_idx):
                model.eval()
                with torch.no_grad():
                    val = float(torch.cat([(model(xn[c]) - yn[c]).abs().mean(1) for c in va_idx.split(8192)]).mean())
            history.append({"step": step, "train": run, "val": val, "time_s": time.time() - t0})
            if progress:
                vs = f", Validierung {val:.4f}" if val is not None else ""
                print(f"  Schritt {step}/{cfg.steps}: Verlust {run:.4f}{vs} ({time.time() - t0:.0f} s)", flush=True)
    meta = {"dataset": data.meta.get("name"), "sources": data.sources, "episodes": n_ep, "samples": int(len(x)),
            "history": history, "device": dev}  # fmt: skip
    pol = Policy(model.cpu(), cfg, x_mean.astype(np.float32), x_std.astype(np.float32), y_mean.astype(np.float32),
                 y_std.astype(np.float32), data.grounding, data.cubes, meta)  # fmt: skip
    return pol, history


class BCAgent:
    """Policy als Agent für die Simulation (geschlossener Regelkreis, neu planen alle exec_steps)."""

    name = "bc"

    def __init__(self, policy: Policy, exec_steps: int | None = None):
        self.policy = policy
        self.exec_steps = exec_steps or policy.cfg.exec_steps
        self.queue: list[np.ndarray] = []

    def reset(self, env, obs) -> None:
        self.queue = []

    def act(self, obs) -> np.ndarray:
        if not self.queue:
            f = state_features(obs, self.policy.grounding, self.policy.cubes)
            chunk = self.policy.predict(f[None])[0][: self.exec_steps]
            acts = chunk_to_actions(chunk, obs["tcp_pos"], float(quat_yaw(obs["tcp_quat"])))
            acts[:, 7] = (acts[:, 7] > 0.5).astype(float)  # Greifer eindeutig auf/zu
            self.queue = list(acts)
        return self.queue.pop(0)
