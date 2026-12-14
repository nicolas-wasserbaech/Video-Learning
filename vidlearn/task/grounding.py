"""Übertragung (Grounding): TaskSpec → Sim-Aufgabe.

Legt fest, welches Sim-Objekt das Video-Objekt vertritt und wo es pro Schritt hin soll:

    pick_place: bewegtes Objekt → roter Würfel; Ablage 'frei'/'neben' → grüne Zielzone
    stack:      bewegtes Objekt → roter Würfel; Ablage 'auf'        → Oberseite des blauen Würfels

Passt die Zielrelation des Videos nicht zur Aufgabe, wird nur die *Bewegung* übertragen (`motion_transfer`), z. B.
ein Pick-and-Place-Video für das Stapeln – das testet, ob die objektbezogene Bewegung auf eine neue Zielrelation
verallgemeinert. Mehrschrittaufgaben folgen in Meilenstein 3.2.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from vidlearn.sim.scene import CUBE_HALF

# Aufgabe → (Zielobjekt, Zielart, Bezugsobjekt, passende Zielrelationen im Video)
TASK_GOALS = {
    "pick_place": ("red", "zone", None, ("free", "next_to")),
    "stack": ("red", "on", "blue", ("on",)),
}


@dataclass
class Grounding:
    task: str
    target: str = "red"
    goal_kind: str = "zone"  # "zone" (Zielzone, Objekt auf dem Tisch) | "on" (auf dem Bezugsobjekt) | "goal" (obs["goal"])
    ref: str | None = None
    motion_transfer: bool = False  # nur die Bewegung übernommen (Zielrelation des Videos passt nicht zur Aufgabe)
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Grounding":
        return cls(**d)

    def target_index(self, cubes) -> int:
        return list(cubes).index(self.target)

    def goal_from_obs(self, obs: dict, cubes) -> np.ndarray:
        """Sollposition der Objektmitte nach dem Ablegen, aus einer Beobachtung (einzeln oder gestapelt (N, …))."""
        if self.goal_kind == "goal":  # Mehrschritt-Aufgabe: obs["goal"] ist schon die Sollposition der Objektmitte
            return np.array(obs["goal"], float)
        if self.goal_kind == "zone":
            g = np.array(obs["goal"], float)
            g[..., 2] = CUBE_HALF
            return g
        ref = np.asarray(obs["object_poses"], float)[..., list(cubes).index(self.ref), :3].copy()
        ref[..., 2] += 2 * CUBE_HALF
        return ref

    def object_pose(self, env) -> tuple[np.ndarray, np.ndarray]:
        adr = env.task.cube_qadr[self.target]
        return env.data.qpos[adr : adr + 3].copy(), env.data.qpos[adr + 3 : adr + 7].copy()

    def place_pos(self, env) -> np.ndarray:
        obs = {"goal": env.task.goal, "object_poses": np.stack(
            [env.data.qpos[env.task.cube_qadr[c] : env.task.cube_qadr[c] + 7] for c in env.task.scene.cubes])}  # fmt: skip
        return self.goal_from_obs(obs, env.task.scene.cubes)


def ground(spec=None, task: str = "pick_place", allow_motion_transfer: bool = True) -> Grounding:
    """TaskSpec (oder None = Standardzuordnung, z. B. für Experten-Demos) einer Sim-Aufgabe zuordnen."""
    if task not in TASK_GOALS:
        raise ValueError(f"Keine Zuordnung für Aufgabe '{task}' (verfügbar: {list(TASK_GOALS)})")
    target, kind, ref, fits = TASK_GOALS[task]
    g = Grounding(task, target, kind, ref)
    if spec is None:
        return g
    if not spec.steps:
        raise ValueError("TaskSpec ohne Schritte – im Video wurde kein Greifen + Ablegen erkannt.")
    if len({s.obj for s in spec.steps}) > 1:
        raise ValueError("Mehrere bewegte Objekte – Mehrschrittaufgaben folgen in Meilenstein 3.2.")
    if len(spec.steps) > 1:
        g.notes.append(f"{len(spec.steps)} Greifphasen desselben Objekts – als ein Schritt (erstes Greifen bis letztes "
                       "Ablegen) behandelt.")  # fmt: skip
    rel = spec.steps[-1].goal_type
    if rel not in fits:
        if not allow_motion_transfer:
            raise ValueError(f"Zielrelation im Video ('{rel}') passt nicht zur Aufgabe '{task}'.")
        g.motion_transfer = True
        g.notes.append(f"Bewegungsübertragung: Zielrelation im Video '{rel}', Aufgabe verlangt {kind}.")
    return g
