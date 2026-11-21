"""Trajektorienformat: Schnittstelle zwischen (späterem) Video-Modell und Simulation.

Datei (.npz):
    control_mode  "ee_abs" | "joint_pos" | "ee_delta"
    dt            Sekunden pro Schritt
    actions       (T, D) float32 – Aktionen im Format von TabletopEnv (siehe env.py)
    meta          JSON-String, z. B. {"task": "pick_place", "seed": 3, "source": "scripted"}
    extra_<name>  optionale Zusatzarrays (z. B. Beobachtungen, Bilder, Zeitstempel)

Alle Positionen im Roboter-Basisframe (Weltursprung), Quaternionen als (w, x, y, z).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vidlearn.sim.ik import quat_normalize, quat_slerp

ACTION_DIMS = {"joint_pos": 8, "ee_abs": 8, "ee_delta": 7}


@dataclass
class Trajectory:
    control_mode: str
    dt: float
    actions: np.ndarray
    meta: dict = field(default_factory=dict)
    extras: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        if self.control_mode not in ACTION_DIMS:
            raise ValueError(f"Unbekannter control_mode '{self.control_mode}'")
        self.actions = np.asarray(self.actions, dtype=np.float32)
        if self.actions.ndim != 2 or self.actions.shape[1] != ACTION_DIMS[self.control_mode]:
            raise ValueError(
                f"actions muss Form (T, {ACTION_DIMS[self.control_mode]}) haben, ist {self.actions.shape}"
            )

    def __len__(self) -> int:
        return len(self.actions)

    @property
    def duration(self) -> float:
        return len(self) * self.dt

    def tcp_positions(self) -> np.ndarray | None:
        """Soll-TCP-Positionen (nur bei ee_abs direkt verfügbar)."""
        return self.actions[:, :3] if self.control_mode == "ee_abs" else None

    # ------------------------------------------------------------------ I/O
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            control_mode=np.array(self.control_mode),
            dt=np.array(self.dt),
            actions=self.actions,
            meta=np.array(json.dumps(self.meta)),
            **{f"extra_{k}": v for k, v in self.extras.items()},
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Trajectory":
        with np.load(path, allow_pickle=False) as f:
            extras = {k[len("extra_") :]: f[k] for k in f.files if k.startswith("extra_")}
            return cls(
                control_mode=str(f["control_mode"]),
                dt=float(f["dt"]),
                actions=f["actions"],
                meta=json.loads(str(f["meta"])) if "meta" in f.files else {},
                extras=extras,
            )

    # ------------------------------------------------------------------ Resampling
    def resample(self, new_dt: float) -> "Trajectory":
        """Zeitliche Neuabtastung (z. B. 30-fps-Videobahn → 20-Hz-Steuertakt).

        Positionen/Gelenke/Greifer linear, Orientierungen per Slerp. Extras werden nicht übernommen.
        """
        if self.control_mode == "ee_delta":
            raise NotImplementedError("Resampling von ee_delta-Aktionen ist nicht definiert; in ee_abs umwandeln.")
        if len(self) < 2 or abs(new_dt - self.dt) < 1e-12:
            return Trajectory(self.control_mode, new_dt, self.actions.copy(), dict(self.meta))
        t_old = np.arange(len(self)) * self.dt
        n_new = int(np.floor(t_old[-1] / new_dt + 1e-9)) + 1
        t_new = np.arange(n_new) * new_dt
        out = np.empty((n_new, self.actions.shape[1]), dtype=np.float32)
        lin_cols = range(self.actions.shape[1]) if self.control_mode == "joint_pos" else [0, 1, 2, 7]
        for c in lin_cols:
            out[:, c] = np.interp(t_new, t_old, self.actions[:, c])
        if self.control_mode == "ee_abs":
            idx = np.clip(np.searchsorted(t_old, t_new, side="right") - 1, 0, len(self) - 2)
            frac = (t_new - t_old[idx]) / self.dt
            for i, (k, a) in enumerate(zip(idx, frac)):
                out[i, 3:7] = quat_normalize(quat_slerp(self.actions[k, 3:7], self.actions[k + 1, 3:7], float(np.clip(a, 0, 1))))
        meta = {**self.meta, "resampled_from_dt": self.dt}
        return Trajectory(self.control_mode, new_dt, out, meta)
