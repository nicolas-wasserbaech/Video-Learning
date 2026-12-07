"""Demo-Datensätze: Speichern/Laden, Teilmengen (z. B. für die Skalierungskurve), Trainingsarrays.

Format (Ordner data/datasets/<name>/):
    episodes.npz  obs_<key> (N, …) Beobachtung vor jedem Schritt (tcp_pos, tcp_quat, gripper_width, object_poses,
                  goal, qpos), target (N, 5) geplantes Ziel (Position, Gierwinkel, Greifer), episode (N,), step (N,)
    meta.json     Aufgabe, Zuordnung (Grounding), Quellen mit Übertragungsrate, Episodenliste
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vidlearn.learn.features import chunk_targets, quat_yaw, state_features
from vidlearn.task.grounding import Grounding

OBS_KEYS = ("tcp_pos", "tcp_quat", "gripper_width", "object_poses", "goal", "qpos", "object_half")


@dataclass
class DemoData:
    obs: dict[str, np.ndarray]
    target: np.ndarray  # (N, 5)
    episode: np.ndarray  # (N,) Episodennummer (0..E-1)
    episodes: list[dict]  # je Episode: source, seed, start, end, (perturb)
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.target)

    @property
    def grounding(self) -> Grounding:
        return Grounding.from_dict(self.meta["grounding"])

    @property
    def cubes(self) -> tuple:
        return tuple(self.meta["cubes"])

    @property
    def sources(self) -> list[str]:
        return sorted({e["source"] for e in self.episodes})

    def subset(self, sources=None, max_episodes: int | None = None, seed: int = 0) -> "DemoData":
        """Teilmenge nach Quellen und/oder Episodenzahl (zufällig, reproduzierbar)."""
        keep = [i for i, e in enumerate(self.episodes) if sources is None or e["source"] in sources]
        if max_episodes is not None and len(keep) > max_episodes:
            keep = sorted(np.random.default_rng(seed).choice(keep, max_episodes, replace=False).tolist())
        parts, eps, n0 = [], [], 0
        for i in keep:
            e = self.episodes[i]
            parts.append(np.arange(e["start"], e["end"]))
            eps.append({**e, "start": n0, "end": n0 + e["end"] - e["start"]})
            n0 += e["end"] - e["start"]
        idx = np.concatenate(parts) if parts else np.zeros(0, int)
        episode = np.concatenate([np.full(e["end"] - e["start"], k) for k, e in enumerate(eps)]) if eps else np.zeros(0, int)
        meta = {**self.meta, "subset": {"sources": list(sources) if sources is not None else None, "max_episodes": max_episodes}}
        return DemoData({k: v[idx] for k, v in self.obs.items()}, self.target[idx], episode, eps, meta)

    def training_arrays(self, horizon: int, features: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Merkmale (N, F) der Version `features` (features.py) und Aktions-Chunks (N, H, 5)."""
        x = state_features(self.obs, self.grounding, self.cubes, features)
        starts = np.array([self.episodes[e]["start"] for e in self.episode])
        ends = np.array([self.episodes[e]["end"] for e in self.episode])
        y = chunk_targets(self.obs["tcp_pos"], quat_yaw(self.obs["tcp_quat"]), self.target, starts, ends, horizon)
        return x, y


def save_dataset(path: str | Path, episodes: list[dict], meta: dict) -> Path:
    """episodes: je Episode {"obs": {key: (T, …)}, "target": (T, 5), "source", "seed", …}."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    keys = [k for k in OBS_KEYS if all(k in ep["obs"] for ep in episodes)]  # object_half fehlt in älteren Aufzeichnungen
    arrays: dict[str, list] = {f"obs_{k}": [] for k in keys}
    targets, epi, step, info = [], [], [], []
    n = 0
    for k, ep in enumerate(episodes):
        t = len(ep["target"])
        for key in keys:
            arrays[f"obs_{key}"].append(np.asarray(ep["obs"][key], np.float32))
        targets.append(np.asarray(ep["target"], np.float32))
        epi.append(np.full(t, k, np.int32))
        step.append(np.arange(t, dtype=np.int32))
        info.append({**{x: ep[x] for x in ep if x not in ("obs", "target")}, "start": n, "end": n + t})
        n += t
    if not episodes:
        raise ValueError("Keine erfolgreichen Episoden – nichts zu speichern.")
    np.savez_compressed(path / "episodes.npz", **{k: np.concatenate(v) for k, v in arrays.items()},
                        target=np.concatenate(targets), episode=np.concatenate(epi), step=np.concatenate(step))  # fmt: skip
    (path / "meta.json").write_text(json.dumps({**meta, "episodes": info}, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def load_dataset(path: str | Path) -> DemoData:
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    eps = meta.pop("episodes")
    with np.load(path / "episodes.npz") as f:
        obs = {k[4:]: f[k] for k in f.files if k.startswith("obs_")}
        return DemoData(obs, f["target"], f["episode"], eps, meta)
