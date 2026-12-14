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


def concat_datasets(datasets: list[DemoData]) -> DemoData:
    """Mehrere Datensätze mit gleichem Grounding und gleichen Würfeln zu einem (z. B. Fähigkeitsdaten + gezielt erzeugte
    Zusatzdaten). meta: das des ersten, dazu "name" = Namen mit "+", "parts" = Einzelnamen, Statistiken summiert."""
    if len(datasets) == 1:
        return datasets[0]
    first = datasets[0]
    for d in datasets[1:]:
        if d.meta.get("grounding") != first.meta.get("grounding") or d.meta.get("cubes") != first.meta.get("cubes"):
            raise ValueError(f"Datensatz {d.meta.get('name')} passt nicht zu {first.meta.get('name')} (Grounding/Würfel)")
    keys = [k for k in first.obs if all(k in d.obs for d in datasets)]
    eps, episode, n0, e0 = [], [], 0, 0
    for d in datasets:
        eps += [{**e, "start": e["start"] + n0, "end": e["end"] + n0} for e in d.episodes]
        episode.append(np.asarray(d.episode) + e0)
        n0 += len(d.target)
        e0 += len(d.episodes)
    stats: dict = {}
    per_source: dict = {}
    for d in datasets:
        for k, st in (d.meta.get("stats") or {}).items():
            acc = stats.setdefault(k, {})
            for f, v in st.items():
                acc[f] = acc.get(f, 0) + v
        for s, (tries, ok) in (d.meta.get("per_source") or {}).items():
            c = per_source.setdefault(s, [0, 0])
            c[0] += tries
            c[1] += ok
    names = [str(d.meta.get("name")) for d in datasets]
    step_sources = sorted({s for d in datasets for s in d.meta.get("step_sources", [])})
    meta = {**first.meta, "name": "+".join(names), "parts": names, "stats": stats, "per_source": per_source,
            "step_sources": step_sources}  # fmt: skip
    return DemoData({k: np.concatenate([d.obs[k] for d in datasets]) for k in keys},
                    np.concatenate([d.target for d in datasets]), np.concatenate(episode), eps, meta)  # fmt: skip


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
