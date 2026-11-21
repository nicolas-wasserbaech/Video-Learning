"""Retargeting: Handbahn aus dem Video → ee_abs-Trajektorie für den Panda + passende Szene.

Ablauf:
 1. Hand pro Frame in 3D heben (geometry.lift_track), Lücken interpolieren, glätten
 2. Greifzustand aus Daumen-Zeigefinger-Abstand (automatische Schwelle, Hysterese, Mindestdauer)
 3. Kameraframe → Tischframe (Kameraneigung), Verankerung im Roboter-Arbeitsraum:
    Greifpunkt → Würfelposition (Tischhöhe), Ablegepunkt → Zielzone. Die Szene wird also aus dem Video
    nachgestellt und als meta["scene"] gespeichert (wird beim Abspielen als reset-options genutzt).
 4. Kontaktkorrektur der Höhe (Tiefendrift), Pausen an Greifereignissen (Robotergreifer ist langsamer als die Hand),
    Anfahrt aus der Home-Pose, Neuabtastung auf den Steuertakt.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from vidlearn.sim.ik import topdown_quat
from vidlearn.sim.scene import CUBE_HALF
from vidlearn.sim.scripted import waypoints_to_trajectory
from vidlearn.sim.trajectory import Trajectory
from vidlearn.video.geometry import Intrinsics, LiftedHand, cam_to_table_rotation, lift_track
from vidlearn.video.hands import HandTrack

HOME_TCP_POS = np.array([0.307, 0.0, 0.487])  # TCP in der Home-Pose (siehe tests/test_ik.py)
WS_LO = np.array([0.28, -0.32])  # erreichbarer, sinnvoller Tischbereich (xy)
WS_HI = np.array([0.72, 0.32])
Z_MIN, Z_MAX = 0.015, 0.6
GRASP_Z = CUBE_HALF + 0.002  # TCP-Höhe beim Greifen (Würfelmitte)
PLACE_CLEARANCE = 0.006  # TCP etwas über der Ablagehöhe öffnen
# Sicherheitstrichter: ab CLEAR_R0 seitlichem Versatz zur Objektmitte steigt die Mindesthöhe, ab CLEAR_R1 muss
# der TCP über der Objektoberkante (Fingerspitzen ragen ~1 cm unter den TCP) bleiben; zwischen CLEAR_R2 und CLEAR_R3
# läuft die Grenze sanft aus (kein Höhensprung, wenn sich die Hand entfernt).
CLEAR_R0, CLEAR_R1, CLEAR_R2, CLEAR_R3 = 0.008, 0.02, 0.07, 0.15
CLEAR_Z = 2 * CUBE_HALF + 0.025


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return 3 * x**2 - 2 * x**3


@dataclass
class RetargetConfig:
    task: str = "pick_place"  # "pick_place" oder "stack"
    fov_deg: float = 66.0  # Bildwinkel entlang der längeren Bildseite
    pitch_deg: float = 30.0  # Neigung der Kamera nach unten
    mirror: bool = False  # Video ist gespiegelt (Selfie-Modus)
    orientation: str = "fixed"  # "fixed" (Greifer senkrecht, feste Drehung) oder "yaw" (Handdrehung übernehmen)
    scale: float = 1.0  # Maßstab Mensch → Roboter
    fit_workspace: bool = True  # Bahn bei Bedarf verkleinern, damit sie in den Arbeitsraum passt
    time_scale: float = 1.0  # > 1: langsamer als im Video ausführen
    grip_threshold: float | None = None  # Daumen-Zeigefinger-Abstand [m] für "geschlossen"; None = automatisch
    grip_min_duration: float = 0.25  # kürzere Greif-/Öffnungsphasen werden ignoriert [s]
    grip_pause: float = 0.4  # Haltezeit nach jedem Greif-/Loslassereignis [s]
    grip_settle: float = 0.3  # Haltezeit davor, damit der Arm zur Ruhe kommt [s]
    clearance: bool = True  # Sicherheitstrichter um das ruhende Objekt
    smooth_xy: float = 0.04  # Glättung in der Bildebene (Gauß-Sigma) [s]
    smooth_depth: float = 0.12  # Glättung in Tiefenrichtung (verrauschter) [s]
    contact_fix: bool = True  # Höhe am Ablegepunkt auf Tischkontakt korrigieren
    workspace_center: tuple[float, float] = (0.48, 0.0)
    dt: float = 0.05  # Steuertakt der Simulation


@dataclass
class RetargetResult:
    trajectory: Trajectory
    report: dict
    # Signale pro analysiertem Videoframe (für Vorschauvideos)
    frame_t: np.ndarray = field(repr=False, default=None)
    frame_closed: np.ndarray = field(repr=False, default=None)
    frame_aperture: np.ndarray = field(repr=False, default=None)
    frame_robot_pos: np.ndarray = field(repr=False, default=None)
    lifted: LiftedHand = field(repr=False, default=None)

    def format_report(self) -> str:
        r = self.report
        lines = [
            f"  Hand erkannt:        {r['detection_rate'] * 100:.0f} % der Frames ({r['frames']} Frames, {r['duration_s']:.1f} s), größte Lücke {r['max_gap_s']:.2f} s",
            f"  Handabstand Kamera:  Ø {r['mean_depth_m']:.2f} m",
            f"  Daumen-Zeigefinger:  offen Ø {r['aperture_open_cm']:.1f} cm, geschlossen Ø {r['aperture_closed_cm']:.1f} cm, Schwelle {r['grip_threshold_cm']:.1f} cm",
            f"  Greiferkennung über: {r['grip_source']}",
            f"  Greifereignisse:     {r['n_grasps']} (erstes Greifen bei {r['t_grasp']} s, letztes Loslassen bei {r['t_release']} s)",
            f"  Maßstab:             {r['scale_used']:.2f}" + (" (an Arbeitsraum angepasst)" if r["scaled_to_fit"] else ""),
        ]
        if r.get("contact_correction_cm") is not None:
            lines.append(f"  Höhenkorrektur:      max. {r['contact_correction_cm']:+.1f} cm an Greif-/Ablegepunkten")
        if r.get("scene"):
            s = r["scene"]
            lines.append(f"  Szene:               Würfel {np.round(s['cube'], 3).tolist()}  ->  Ziel {np.round(s['goal'], 3).tolist()}")
        lines.append(f"  Trajektorie:         {r['steps']} Schritte à {self.trajectory.dt:.2f} s ({r['steps'] * self.trajectory.dt:.1f} s)")
        for w in r["warnings"]:
            lines.append(f"  WARNUNG: {w}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- Signalverarbeitung
def gaussian_smooth(x: np.ndarray, sigma_samples: float) -> np.ndarray:
    if sigma_samples <= 0.3 or len(x) < 3:
        return x.copy()
    r = int(np.ceil(3 * sigma_samples))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_samples) ** 2)
    k /= k.sum()
    pad = np.pad(x, [(r, r)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    if x.ndim == 1:
        return np.convolve(pad, k, mode="valid")
    return np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(x.shape[1])], axis=1)


def median_filter(x: np.ndarray, width: int = 5) -> np.ndarray:
    if len(x) < width:
        return x.copy()
    pad = np.pad(x, width // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, width), axis=1)


def fill_gaps(t: np.ndarray, x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Lineare Interpolation über ungültige Frames (x: (N,) oder (N, D))."""
    out = np.array(x, dtype=float)
    if valid.all():
        return out
    tv = t[valid]
    if out.ndim == 1:
        return np.interp(t, tv, out[valid])
    for j in range(out.shape[1]):
        out[:, j] = np.interp(t, tv, out[valid, j])
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Zusammenhängende True-Abschnitte als (start, ende_exklusiv)."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def detect_grip(aperture: np.ndarray, dt: float, threshold: float | None, min_duration: float):
    """Greifzustand (True = geschlossen) aus dem Daumen-Zeigefinger-Abstand.

    Automatische Schwelle per 2-Cluster-Aufteilung (offen/geschlossen), Hysterese, Mindestdauer.
    Gibt (closed, schwelle, mittel_offen, mittel_geschlossen, hinweis) zurück.
    """
    a = aperture
    lo, hi = np.percentile(a, 5), np.percentile(a, 95)
    if threshold is None:
        thr = 0.5 * (lo + hi)
        for _ in range(50):  # 1D-k-means mit 2 Clustern
            c0, c1 = a[a < thr], a[a >= thr]
            if len(c0) == 0 or len(c1) == 0:
                break
            new = 0.5 * (c0.mean() + c1.mean())
            if abs(new - thr) < 1e-6:
                break
            thr = new
        closed_mean = a[a < thr].mean() if (a < thr).any() else lo
        open_mean = a[a >= thr].mean() if (a >= thr).any() else hi
        if open_mean - closed_mean < 0.015 or min((a < thr).mean(), (a >= thr).mean()) < 0.05:
            return np.zeros(len(a), bool), thr, open_mean, closed_mean, "keine deutliche Greifbewegung (Fingeröffnung ändert sich kaum)"
    else:
        thr = threshold
        closed_mean = a[a < thr].mean() if (a < thr).any() else thr
        open_mean = a[a >= thr].mean() if (a >= thr).any() else thr
    h = 0.15 * max(open_mean - closed_mean, 0.0)
    closed = np.zeros(len(a), bool)
    state = a[0] < thr
    for i, v in enumerate(a):
        if state and v > thr + h:
            state = False
        elif not state and v < thr - h:
            state = True
        closed[i] = state
    # Zu kurze Phasen entfernen (erst kurze Greifphasen, dann kurze Öffnungen zwischen Greifphasen)
    min_n = max(1, int(round(min_duration / dt)))
    for s, e in _runs(closed):
        if e - s < min_n:
            closed[s:e] = False
    for s, e in _runs(~closed):
        if e - s < min_n and s > 0 and e < len(closed):
            closed[s:e] = True
    # Zu Beginn kann nichts gegriffen sein (Roboter startet mit offenem Greifer)
    if closed[0]:
        first_open = np.argmax(~closed) if (~closed).any() else len(closed)
        closed[:first_open] = False
    return closed, thr, open_mean, closed_mean, None


def resting_object_xy(r: np.ndarray, grasp_runs: list[tuple[int, int]]) -> np.ndarray:
    """xy-Position des ruhenden Objekts pro Frame (NaN während des Tragens): anfangs am ersten Greifpunkt,
    nach jedem Loslassen am jeweiligen Ablegepunkt."""
    n = len(r)
    out = np.full((n, 2), np.nan)
    pos, t0 = r[grasp_runs[0][0], :2], 0
    for s, e in grasp_runs:
        out[t0:s] = pos
        if e >= n:
            return out
        pos, t0 = r[e, :2], e
    out[t0:] = pos
    return out


# ---------------------------------------------------------------------------------------------- Hauptfunktion
def retarget(
    track: HandTrack,
    cfg: RetargetConfig = RetargetConfig(),
    closed_override: np.ndarray | None = None,
    grip_source: str = "Daumen-Zeigefinger-Abstand",
) -> RetargetResult:
    """closed_override: Greifzustand pro Frame des Tracks (z. B. aus interaction.grip_from_object);
    ohne Angabe wird er aus dem Daumen-Zeigefinger-Abstand bestimmt."""
    if cfg.task not in ("pick_place", "stack"):
        raise ValueError("task muss 'pick_place' oder 'stack' sein")
    if cfg.orientation not in ("fixed", "yaw"):
        raise ValueError("orientation muss 'fixed' oder 'yaw' sein")
    warnings: list[str] = []
    if track.valid.sum() < 10:
        raise ValueError(f"Zu wenige Frames mit erkannter Hand ({int(track.valid.sum())}).")

    K = Intrinsics.from_fov(track.width, track.height, cfg.fov_deg)
    lifted = lift_track(track, K)
    first, last = np.flatnonzero(track.valid)[[0, -1]]
    sl = slice(first, last + 1)
    t = track.t[sl]
    valid = track.valid[sl]
    dt_v = float(np.median(np.diff(t))) if len(t) > 1 else 1 / 30
    gaps = [(e - s) * dt_v for s, e in _runs(~valid)]
    max_gap = max(gaps, default=0.0)
    if max_gap > 0.5:
        warnings.append(f"Hand war bis zu {max_gap:.1f} s nicht sichtbar – Bahn dort nur interpoliert.")

    # --- 3D-Greifpunkt im Kameraframe: Lücken füllen, glätten (Tiefe stärker)
    g_cam = fill_gaps(t, lifted.grasp_cam[sl], valid)
    g_cam[:, :2] = gaussian_smooth(g_cam[:, :2], cfg.smooth_xy / dt_v)
    g_cam[:, 2:] = gaussian_smooth(g_cam[:, 2:], cfg.smooth_depth / dt_v)
    aperture = gaussian_smooth(median_filter(fill_gaps(t, lifted.aperture[sl], valid), 5), 0.03 / dt_v)
    palm_cam = gaussian_smooth(fill_gaps(t, lifted.palm_dir_cam[sl], valid), 0.08 / dt_v)

    # --- Greifzustand: aus der Objektbewegung (falls übergeben) oder aus dem Daumen-Zeigefinger-Abstand
    closed_ap, thr, open_mean, closed_mean, note = detect_grip(aperture, dt_v, cfg.grip_threshold, cfg.grip_min_duration)
    if closed_override is not None:
        closed = np.asarray(closed_override, bool)[sl].copy()
        closed[0] = False  # Roboter startet mit offenem Greifer
    else:
        closed = closed_ap
        if note:
            warnings.append(note)
    grasp_runs = _runs(closed)

    # --- Kameraframe → Tischframe
    R = cam_to_table_rotation(cfg.pitch_deg, cfg.mirror)
    p = (g_cam @ R.T) * cfg.scale
    palm = palm_cam @ R.T

    # Szene: Objekt am ersten Greifpunkt, Ziel am letzten Ablegepunkt
    i_g = grasp_runs[0][0] if grasp_runs else None
    i_l = grasp_runs[-1][1] if grasp_runs and grasp_runs[-1][1] < len(closed) else None
    if len(grasp_runs) > 1:
        warnings.append(f"{len(grasp_runs)} Greifphasen erkannt – Ziel ist der letzte Ablegepunkt.")
    if i_g is not None and i_l is None:
        warnings.append("Objekt wird bis zum Videoende gehalten (kein Loslassen erkannt).")

    # --- Verankerung im Roboter-Arbeitsraum
    center = np.asarray(cfg.workspace_center, float)
    place_z = GRASP_Z + (2 * CUBE_HALF if cfg.task == "stack" else 0.0) + PLACE_CLEARANCE
    if i_g is not None:
        anchor = p[i_g].copy()
        mid_xy = 0.5 * (p[i_g, :2] + p[i_l, :2]) if i_l is not None else p[i_g, :2]
        target = np.array([*center, GRASP_Z])
        rel = p - np.array([*mid_xy, anchor[2]])
    else:
        rel = p - np.array([*p[:, :2].mean(0), p[:, 2].min()])
        target = np.array([*center, 0.08])
    # Maßstab nur am aufgabenrelevanten Abschnitt (Greifen bis Loslassen) prüfen; Anfang/Ende der Bewegung
    # (Hand kommt vom Körper der Person) werden stattdessen an den Arbeitsraumrand begrenzt.
    scale_fit = 1.0
    seg = slice(i_g, (i_l if i_l is not None else len(rel) - 1) + 1) if i_g is not None else slice(None)
    xy = rel[seg, :2]
    over = np.maximum(xy / np.maximum(WS_HI - center, 1e-6), xy / np.minimum(WS_LO - center, -1e-6))
    if over.max() > 1.0:
        if cfg.fit_workspace:
            scale_fit = 1.0 / over.max()
            rel = rel * scale_fit
            warnings.append(f"Greif-/Ablegebewegung größer als der Arbeitsraum – auf {scale_fit * 100:.0f} % verkleinert.")
        else:
            warnings.append("Bahn verlässt den Arbeitsraum (fit_workspace=False).")
    r = rel + target
    r[:, :2] = np.clip(r[:, :2], WS_LO, WS_HI)

    # --- Kontaktkorrektur der Höhe: bei jedem Greifen/Loslassen steht das Objekt auf dem Tisch (bzw. beim letzten
    # Ablegen im Stack-Task auf dem Zielwürfel). Abweichungen (Tiefendrift) werden dazwischen linear ausgeglichen.
    contact_corr = None
    if cfg.contact_fix and grasp_runs:
        idx, req = [], []
        for k, (s, e) in enumerate(grasp_runs):
            idx.append(s)
            req.append(GRASP_Z)
            if e < len(r):
                idx.append(e)
                req.append(place_z if k == len(grasp_runs) - 1 else GRASP_Z + PLACE_CLEARANCE)
        offsets = np.array(req) - r[idx, 2]
        r[:, 2] += np.interp(np.arange(len(r)), idx, offsets)
        contact_corr = float(offsets[np.argmax(np.abs(offsets))])
        if abs(contact_corr) > 0.06:
            warnings.append(
                f"Große Höhenkorrektur ({contact_corr * 100:+.0f} cm) – Kameraneigung (--pitch) oder Bildwinkel (--fov) prüfen."
            )
    if (r[:, 2] > Z_MAX).any():
        warnings.append("Bahn reicht über die maximale Höhe – wird begrenzt.")
    r[:, 2] = np.clip(r[:, 2], Z_MIN, Z_MAX)

    # --- Orientierung
    if cfg.orientation == "yaw":
        yaw = np.unwrap(np.arctan2(palm[:, 1], palm[:, 0]))
        yaw = np.clip(yaw - yaw[i_g if i_g is not None else 0], -2.5, 2.5)
    else:
        yaw = np.zeros(len(r))

    # --- Neuabtastung auf den Steuertakt
    t_rel = (t - t[0]) * cfg.time_scale
    n = int(np.floor(t_rel[-1] / cfg.dt + 1e-9)) + 1
    tg = np.arange(n) * cfg.dt
    pos_g = np.stack([np.interp(tg, t_rel, r[:, j]) for j in range(3)], axis=1)
    yaw_g = np.interp(tg, t_rel, yaw)
    closed_g = np.interp(tg, t_rel, closed.astype(float)) >= 0.5
    src_g = t[0] + tg / cfg.time_scale

    # --- Sicherheitstrichter um das ruhende Objekt: Eine menschliche Hand darf sich seitlich und tief nähern,
    # ein Parallelgreifer würde das Objekt dabei wegschieben. Außerhalb der Tragephasen muss der TCP daher über der
    # Objektoberkante bleiben, solange er nicht über dem Objekt zentriert ist (Anfahren/Wegziehen senkrecht).
    if cfg.clearance and grasp_runs:
        frame_of_grid = np.clip(np.searchsorted(t_rel, tg, side="right") - 1, 0, len(t_rel) - 1)
        obj_g = resting_object_xy(r, grasp_runs)[frame_of_grid]
        obj_g[closed_g] = np.nan
        d = np.linalg.norm(pos_g[:, :2] - obj_g, axis=1)
        inner = _smoothstep((d - CLEAR_R0) / (CLEAR_R1 - CLEAR_R0))
        outer = 1.0 - _smoothstep((d - CLEAR_R2) / (CLEAR_R3 - CLEAR_R2))
        z_safe = np.where(np.isfinite(d), GRASP_Z + inner * outer * (CLEAR_Z - GRASP_Z), -np.inf)
        pos_g[:, 2] = np.maximum(pos_g[:, 2], z_safe)

    # --- Pausen an Greifereignissen: erst Arm beruhigen (alter Greiferzustand), dann Greifer schalten und halten
    n_settle = int(round(cfg.grip_settle / cfg.dt))
    n_pause = int(round(cfg.grip_pause / cfg.dt))
    rows, src = [], []
    for k in range(n):
        if k > 0 and closed_g[k] != closed_g[k - 1]:
            for state, count in ((closed_g[k - 1], n_settle), (closed_g[k], n_pause)):
                for _ in range(count):
                    rows.append((pos_g[k], yaw_g[k], state))
                    src.append(src_g[k])
        rows.append((pos_g[k], yaw_g[k], closed_g[k]))
        src.append(src_g[k])
    body = np.array([np.concatenate([pp, topdown_quat(yy), [float(cc)]]) for pp, yy, cc in rows])

    # --- Anfahrt aus der Home-Pose zum ersten Bahnpunkt
    dist = np.linalg.norm(body[0, :3] - HOME_TCP_POS)
    approach = waypoints_to_trajectory(
        HOME_TCP_POS, topdown_quat(0.0), 0.0, [(body[0, :3], body[0, 3:7], 0.0, float(np.clip(dist / 0.25, 1.0, 3.0)))], cfg.dt, {}
    ).actions
    actions = np.vstack([approach, body])
    source_time = np.concatenate([np.full(len(approach), np.nan), src])

    # --- Szene & Metadaten
    scene = None
    if i_g is not None and i_l is not None:
        cube_xy, goal_xy = r[i_g, :2], r[i_l, :2]
        if cfg.task == "pick_place":
            scene = {"cubes": {"red": [*map(float, cube_xy), 0.0]}, "goal": [*map(float, goal_xy), 0.0]}
        else:
            scene = {"cubes": {"red": [*map(float, cube_xy), 0.0], "blue": [*map(float, goal_xy), 0.0]}}
        if np.linalg.norm(cube_xy - goal_xy) < 0.07:
            warnings.append("Greif- und Ablegepunkt liegen sehr nah beieinander.")
    else:
        warnings.append("Kein vollständiges Greifen+Loslassen erkannt – Szene wird beim Abspielen zufällig erzeugt.")

    meta = {
        "task": cfg.task,
        "source": track.meta.get("source", "?"),
        "source_kind": "video",
        "hand": track.meta.get("hand"),
        "seed": 0,
        "retarget": {**asdict(cfg), "scale_used": cfg.scale * scale_fit, "grip_threshold_used": float(thr), "grip_source": grip_source},
    }
    if scene is not None:
        meta["scene"] = scene
    traj = Trajectory("ee_abs", cfg.dt, actions, meta, extras={"source_time": source_time})

    report = {
        "frames": len(track),
        "detection_rate": track.detection_rate,
        "duration_s": float(track.t[-1] - track.t[0]) if len(track) > 1 else 0.0,
        "max_gap_s": max_gap,
        "mean_depth_m": float(np.nanmean(lifted.grasp_cam[:, 2])),
        "aperture_open_cm": open_mean * 100,
        "aperture_closed_cm": closed_mean * 100,
        "grip_threshold_cm": thr * 100,
        "n_grasps": len(grasp_runs),
        "grip_source": grip_source,
        "t_grasp": round(float(t[i_g]), 2) if i_g is not None else None,
        "t_release": round(float(t[i_l]), 2) if i_l is not None else None,
        "scale_used": cfg.scale * scale_fit,
        "scaled_to_fit": scale_fit < 1.0,
        "contact_correction_cm": contact_corr * 100 if contact_corr is not None else None,
        "scene": {"cube": r[i_g, :2].tolist(), "goal": r[i_l, :2].tolist()} if scene else None,
        "steps": len(actions),
        "warnings": warnings,
    }

    # Signale pro Videoframe (volle Länge des Tracks, außerhalb des gültigen Bereichs NaN/False)
    N = len(track)
    f_closed = np.zeros(N, bool)
    f_closed[sl] = closed
    f_ap = np.full(N, np.nan)
    f_ap[sl] = aperture
    f_pos = np.full((N, 3), np.nan)
    f_pos[sl] = r
    return RetargetResult(traj, report, track.t.copy(), f_closed, f_ap, f_pos, lifted)
