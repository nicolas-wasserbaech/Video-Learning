"""Zielkonditionierte Policy mit Aktions-Chunks (Behavior Cloning, reines PyTorch).

Aus den Zustandsmerkmalen (features.py) werden die nächsten H Aktionen vorhergesagt (relativ zum aktuellen TCP);
ausgeführt werden die ersten `exec_steps`, dann wird neu geplant (receding horizon). Zwei Köpfe:

    l1    MLP-Regression mit L1-Verlust – lernt für jeden Zustand *eine* Antwort (den Median über alle Demos).
          Zeigen verschiedene Videos verschiedene Bewegungsstile, wird zwischen ihnen gemittelt; typische Folge:
          Die Policy bleibt knapp über dem Ziel stehen und lässt nie los.
    flow  Flow Matching (Rectified Flow): Das Netz lernt ein Geschwindigkeitsfeld, das Rauschen in einen Aktions-Chunk
          überführt. Bei der Ausführung wird von zufälligem Rauschen aus integriert (Euler, `flow_steps` Schritte) –
          das ergibt *einen* der gezeigten Stile statt ihres Mittels (multimodal).
          `flow_temp` skaliert das Startrauschen: Bei 1 streuen die Stichproben so stark wie die Demos, und weil alle
          `exec_steps` neu gezogen wird, flackert der Greifer um die Schaltschwelle (der Würfel fällt unterwegs
          herunter). Bei 0 ist das Ergebnis deterministisch; bei unsymmetrischen Daten läuft der Fluss trotzdem in
          *einen* Stil, bei exakt gleich häufigen, symmetrischen Stilen bleibt er aber in der Mitte (wie l1).
          0,5 ist auf den gemessenen Aufgaben so präzise wie 0 und trennt auch symmetrische Stile.

Leichtes Rauschen auf den Merkmalen beim Training; Normierung aus dem Datensatz.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from vidlearn.learn.features import ACTION_DIM, FEATURES, chunk_to_actions, critical_moments, quat_yaw, state_features
from vidlearn.task.grounding import Grounding

HEADS = ("l1", "flow")


@dataclass
class PolicyConfig:
    horizon: int = 16  # vorhergesagte Schritte (0,8 s)
    exec_steps: int = 8  # davon ausgeführt, dann neu geplant
    head: str = "flow"  # "flow" (Flow Matching, multimodal) | "l1" (Regression; ältere Dateien ohne Angabe)
    hidden: int = 512
    layers: int = 3
    steps: int = 20000  # Gradientenschritte
    batch: int = 512
    lr: float = 3e-4
    weight_decay: float = 1e-4
    obs_noise: float = 0.02  # Rauschen auf den normierten Merkmalen beim Training
    val_frac: float = 0.05  # Anteil der Episoden für die Validierung
    flow_steps: int = 10  # Euler-Schritte beim Erzeugen eines Chunks (nur flow)
    flow_temp: float = 0.5  # Skalierung des Startrauschens beim Erzeugen (nur flow): 1 = volle Streuung, 0 = deterministisch
    seed: int = 0
    features: int = FEATURES  # Merkmalsversion (features.py): 1 = Mittelpunkte, 2 = Oberflächen + Ausdehnung, 3 = wie 1, fehlender Nachbar weit weg
    critical: int = 1  # so oft zählen heikle Augenblicke (features.critical_moments) im Training; 1 = wie alle anderen
    lift: float | None = None  # festes Abheben beim Schrittwechsel [m]; None = sequencer.LIFT_CLEAR (ältere Policies), 0 = keins, die Policy kann es selbst


def _mlp(d_in: int, d_out: int, hidden: int, layers: int) -> nn.Sequential:
    mods: list[nn.Module] = []
    d = d_in
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU()]
        d = hidden
    mods.append(nn.Linear(d, d_out))
    return nn.Sequential(*mods)


class ChunkMLP(nn.Module):
    """Regression: Merkmale → Chunk."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 512, layers: int = 3):
        super().__init__()
        self.net = _mlp(in_dim, out_dim, hidden, layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FlowNet(nn.Module):
    """Geschwindigkeitsfeld v(a_t, t | Merkmale) für Flow Matching (Konkatenation, sinusförmige Zeitkodierung)."""

    def __init__(self, in_dim: int, act_dim: int, hidden: int = 512, layers: int = 3, t_dim: int = 64):
        super().__init__()
        self.act_dim, self.t_dim = act_dim, t_dim
        self.obs_enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.net = _mlp(hidden + act_dim + t_dim, act_dim, hidden, layers)
        freqs = torch.exp(torch.linspace(0.0, math.log(1000.0), t_dim // 2))
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, a_t: torch.Tensor, t: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        ang = t[:, None] * self.freqs[None]
        temb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)
        return self.net(torch.cat([self.obs_enc(obs), a_t, temb], dim=1))

    @torch.no_grad()
    def sample(self, obs: torch.Tensor, steps: int = 10, generator: torch.Generator | None = None,
               temp: float = 1.0, noise: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
        """Chunk erzeugen: von Rauschen (t = 0, Streuung `temp`) entlang des Felds bis t = 1 integrieren (Euler).
        noise: Startrauschen vorgeben (N(0, 1), Form (N, act_dim)) statt aus `generator` ziehen – gleiches Rauschen für
        mehrere Policies (Ensemble-Warnsignal); dieselben Werte wie aus dem Generator ergeben dieselbe Stichprobe."""
        if noise is None:
            noise = torch.randn(len(obs), self.act_dim, generator=generator, device="cpu")
        a = temp * noise.to(obs.device)
        for k in range(steps):
            t = torch.full((len(obs),), k / steps, device=obs.device)
            a = a + self(a, t, obs) / steps
        return a


def build_model(cfg: PolicyConfig, in_dim: int) -> nn.Module:
    if cfg.head not in HEADS:
        raise ValueError(f"Unbekannter Policy-Kopf '{cfg.head}' (verfügbar: {HEADS})")
    out = cfg.horizon * ACTION_DIM
    if cfg.head == "flow":
        return FlowNet(in_dim, out, cfg.hidden, cfg.layers)
    return ChunkMLP(in_dim, out, cfg.hidden, cfg.layers)


def _forward_norm(model: nn.Module, cfg: PolicyConfig, xn: torch.Tensor, generator=None, noise=None) -> torch.Tensor:
    """Normierte Merkmale → normierte Chunks (flach)."""
    if cfg.head == "flow":
        return model.sample(xn, cfg.flow_steps, generator, cfg.flow_temp, noise)
    return model(xn)


@dataclass
class Policy:
    model: nn.Module
    cfg: PolicyConfig
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray
    grounding: Grounding | None
    cubes: tuple
    meta: dict = field(default_factory=dict)

    @torch.no_grad()
    def predict(self, feats: np.ndarray, generator: torch.Generator | None = None,
                noise: torch.Tensor | None = None) -> np.ndarray:  # fmt: skip
        """(N, F) Merkmale → (N, H, 5) Aktions-Chunks (relativ zum TCP). flow: eine Stichprobe je Zeile (Startrauschen
        aus `generator` oder vorgegeben über `noise`, siehe draw_noise)."""
        self.model.eval()
        dev = next(self.model.parameters()).device
        x = torch.as_tensor((np.asarray(feats, np.float32) - self.x_mean) / self.x_std, device=dev)
        y = _forward_norm(self.model, self.cfg, x, generator, noise).cpu().numpy()
        return y.reshape(len(x), self.cfg.horizon, ACTION_DIM) * self.y_std + self.y_mean

    def draw_noise(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor | None:
        """Startrauschen für n Zeilen genau so ziehen, wie predict es täte (flow); l1 braucht keins (None)."""
        if self.cfg.head != "flow":
            return None
        return torch.randn(n, self.cfg.horizon * ACTION_DIM, generator=generator, device="cpu")

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.model.state_dict(), "cfg": asdict(self.cfg), "x_mean": self.x_mean,
                    "x_std": self.x_std, "y_mean": self.y_mean, "y_std": self.y_std,
                    "grounding": self.grounding.to_dict() if self.grounding else None, "cubes": list(self.cubes),
                    "meta": self.meta}, path)  # fmt: skip
        return path

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "Policy":
        d = torch.load(path, map_location=device, weights_only=False)
        cfg = PolicyConfig(**{"head": "l1", "features": 1, **d["cfg"]})  # ältere Dateien: l1, Merkmale Version 1
        # (flow-Dateien ohne "flow_temp" stammen von vor der Temperatur, liefen mit 1,0 und erhalten jetzt den Standard)
        model = build_model(cfg, len(d["x_mean"])).to(device)
        model.load_state_dict(d["state_dict"])
        g = Grounding.from_dict(d["grounding"]) if d.get("grounding") else None
        return cls(model, cfg, d["x_mean"], d["x_std"], d["y_mean"], d["y_std"], g, tuple(d["cubes"]), d.get("meta", {}))


def _device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _loss(model: nn.Module, cfg: PolicyConfig, xb: torch.Tensor, yb: torch.Tensor, generator=None) -> torch.Tensor:
    """Verlust je Beispiel. l1: |Vorhersage − Chunk|; flow: ‖v(a_t, t) − (a − ε)‖² mit a_t = (1 − t)·ε + t·a."""
    if cfg.head == "flow":
        eps = torch.randn(yb.shape, generator=generator, device="cpu").to(yb.device)
        t = torch.rand(len(yb), generator=generator, device="cpu").to(yb.device)
        a_t = (1 - t[:, None]) * eps + t[:, None] * yb
        return ((model(a_t, t, xb) - (yb - eps)) ** 2).mean(1)
    return (model(xb) - yb).abs().mean(1)


def fit_arrays(x: np.ndarray, y: np.ndarray, episode: np.ndarray, cfg: PolicyConfig, device: str = "auto",
               log_every: int = 2000, progress: bool = True, grounding: Grounding | None = None, cubes: tuple = (),
               meta: dict | None = None) -> tuple[Policy, list[dict]]:  # fmt: skip
    """Training auf Arrays: Merkmale x (N, F), Chunks y (N, H, 5), Episodennummer je Beispiel (für die Validierung)."""
    dev = _device(device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    eps_ids = np.unique(episode)
    n_val = int(round(cfg.val_frac * len(eps_ids))) if len(eps_ids) >= 20 else 0
    val_eps = rng.choice(eps_ids, n_val, replace=False) if n_val else np.zeros(0, int)
    is_val = np.isin(episode, val_eps)
    x_mean, x_std = x[~is_val].mean(0), np.maximum(x[~is_val].std(0), 1e-3)
    yf = y[~is_val].reshape(-1, ACTION_DIM)
    y_mean, y_std = yf.mean(0), np.maximum(yf.std(0), 1e-3)
    xn = torch.as_tensor((x - x_mean) / x_std, dtype=torch.float32, device=dev)
    yn = torch.as_tensor(((y - y_mean) / y_std).reshape(len(y), -1), dtype=torch.float32, device=dev)
    tr = np.flatnonzero(~is_val)
    if cfg.critical > 1:
        tr = np.repeat(tr, np.where(critical_moments(x[tr]), int(cfg.critical), 1))
    tr_idx = torch.as_tensor(tr, device=dev)
    va_idx = torch.as_tensor(np.flatnonzero(is_val), device=dev)

    model = build_model(cfg, x.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=0.05)
    history = []
    t0 = time.time()
    run = 0.0
    for step in range(1, cfg.steps + 1):
        model.train()
        b = tr_idx[torch.randint(len(tr_idx), (cfg.batch,), device=dev)]
        xb = xn[b] + cfg.obs_noise * torch.randn_like(xn[b])
        loss = _loss(model, cfg, xb, yn[b]).mean()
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
                g = torch.Generator().manual_seed(0)  # gleiche Stichproben bei jeder Validierung
                with torch.no_grad():
                    val = float(torch.cat([_loss(model, cfg, xn[c], yn[c], g) for c in va_idx.split(8192)]).mean())
            history.append({"step": step, "train": run, "val": val, "time_s": time.time() - t0})
            if progress:
                vs = f", Validierung {val:.4f}" if val is not None else ""
                print(f"  Schritt {step}/{cfg.steps}: Verlust {run:.4f}{vs} ({time.time() - t0:.0f} s)", flush=True)
    from vidlearn.learn.ensemble import feature_range

    meta = {**(meta or {}), "samples": int(len(x)), "history": history, "device": dev,
            "x_range": feature_range(x[~is_val])}  # gesehener Merkmalsbereich (Eingangsprüfung des Warnsignals)
    pol = Policy(model.cpu(), cfg, x_mean.astype(np.float32), x_std.astype(np.float32), y_mean.astype(np.float32),
                 y_std.astype(np.float32), grounding, tuple(cubes), meta)  # fmt: skip
    return pol, history


def train_policy(data, cfg: PolicyConfig | None = None, device: str = "auto", log_every: int = 2000,
                 progress: bool = True) -> tuple[Policy, list[dict]]:  # fmt: skip
    """BC-Training auf einem DemoData-Datensatz. Gibt (Policy, Verlauf) zurück."""
    cfg = cfg or PolicyConfig()
    x, y = data.training_arrays(cfg.horizon, cfg.features)
    meta = {"dataset": data.meta.get("name"), "sources": data.sources, "episodes": len(data.episodes)}
    if data.meta.get("parts"):  # zusammengesetzt (dataset.concat_datasets): Einzelnamen, um ihn wieder zu laden
        meta["datasets"] = list(data.meta["parts"])
    return fit_arrays(x, y, data.episode, cfg, device, log_every, progress, data.grounding, data.cubes, meta)


def _scene_seed(obs) -> int:
    """Reproduzierbarer Startwert je Szene (für die Stichproben des flow-Kopfs, unabhängig von der Prozessaufteilung)."""
    return int(abs(float(np.asarray(obs["object_poses"])[..., :3].sum())) * 1e6) % (2**31)


class BCAgent:
    """Policy als Agent für die Simulation (geschlossener Regelkreis, neu planen alle exec_steps)."""

    name = "bc"

    def __init__(self, policy: Policy, exec_steps: int | None = None):
        self.policy = policy
        self.exec_steps = exec_steps or policy.cfg.exec_steps
        self.queue: list[np.ndarray] = []
        self.generator = torch.Generator()

    def reset(self, env, obs) -> None:
        self.queue = []
        self.generator.manual_seed(_scene_seed(obs))

    def act(self, obs) -> np.ndarray:
        if not self.queue:
            f = state_features(obs, self.policy.grounding, self.policy.cubes, self.policy.cfg.features)
            chunk = self.policy.predict(f[None], self.generator)[0][: self.exec_steps]
            acts = chunk_to_actions(chunk, obs["tcp_pos"], float(quat_yaw(obs["tcp_quat"])))
            acts[:, 7] = (acts[:, 7] > 0.5).astype(float)  # Greifer eindeutig auf/zu
            self.queue = list(acts)
        return self.queue.pop(0)
