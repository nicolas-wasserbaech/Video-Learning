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

from dataclasses import asdict, dataclass, field, replace

import numpy as np

from vidlearn.sim.ik import topdown_quat
from vidlearn.sim.scene import CUBE_HALF
from vidlearn.sim.tasks import SPEC_COLORS, spec_task_desc
from vidlearn.sim.scripted import waypoints_to_trajectory
from vidlearn.sim.trajectory import Trajectory
from vidlearn.video.geometry import Intrinsics, LiftedHand, cam_to_table_rotation, grasp_points, lift_track
from vidlearn.video.hands import INDEX_TIP, THUMB_TIP, HandTrack

HOME_TCP_POS = np.array([0.307, 0.0, 0.487])  # TCP in der Home-Pose (siehe tests/test_ik.py)
WS_LO = np.array([0.28, -0.32])  # erreichbarer, sinnvoller Tischbereich (xy)
WS_HI = np.array([0.72, 0.32])
Z_MIN, Z_MAX = 0.015, 0.6
GRASP_Z = CUBE_HALF + 0.002  # TCP-Höhe beim Greifen (Würfelmitte)
PLACE_CLEARANCE = 0.006  # TCP etwas über der Ablagehöhe öffnen
STACK_CLEARANCE = 0.006  # auf einem Stapel öffnen wie auf dem Tisch (eigene Konstante, falls Würfel nachgeben)
# Sicherheitstrichter: ab CLEAR_R0 seitlichem Versatz zur Objektmitte steigt die Mindesthöhe, ab CLEAR_R1 muss
# der TCP über der Objektoberkante (Fingerspitzen ragen ~1 cm unter den TCP) bleiben; zwischen CLEAR_R2 und CLEAR_R3
# läuft die Grenze sanft aus (kein Höhensprung, wenn sich die Hand entfernt).
CLEAR_R0, CLEAR_R1, CLEAR_R2, CLEAR_R3 = 0.008, 0.02, 0.07, 0.15
# Mehrere Objekte: Objekte, die gerade weder gegriffen noch abgelegt werden, nur in Fingerreichweite überfliegen
# (sonst hielte ein Nachbarwürfel in 8 cm Abstand den TCP beim Greifen über Würfelhöhe)
CLEAR_P0, CLEAR_P1 = 0.05, 0.065
# beim Tragen ragt der Würfel unter den TCP und seitlich über die Finger hinaus: mehr Abstand zu anderen Objekten
CLEAR_C0, CLEAR_C1, CARRY_EXTRA_Z = 0.065, 0.085, 0.015
FINAL_RETREAT = 1.0  # Mehrschritt: nach dem letzten Ablegen nur noch so lange (nach oben) zurückziehen [s]
HAND_H = 0.03  # Höhe des Griffs über dem Tisch beim Greifen und Ablegen (Kamerahöhe, camera_heights) [m]
EVENT_PAD = 0.25  # … Hand so lange vor und nach dem Ereignis messen [s]
LAYOUT_CORE = 12.5  # Lagen aus dem Bild: Maßstab aus den mittleren 75 % der Greif-/Ablegepunkte; weiter entfernte rücken an den Rand [Perzentil]
LAYOUT_PAD = 1.0  # … Bahn beginnt/endet so lange vor dem ersten Greifen bzw. nach dem letzten Ablegen, auch ohne erkannte Hand [s]
SCENE_MIN_DIST = 0.09  # Mehrschritt: Mittenabstand der Stellvertreter-Würfel mindestens – offene Finger ±4 cm + Fingerbreite + halbe Kante des Nachbarn [m]
MAX_SPEED = 0.7  # schneller fährt der Greifer nicht: schnellere Stücke der Handbahn dauern entsprechend länger [m/s]
DEPTH_MEDIAN = 0.4  # Ausreißer der Handentfernung (Hand kurz verdreht): Median über so viel Zeit [s]
SETTLE_SPEED = 0.25  # springt die Bahn an einem Greiferwechsel (Schnitt), so viel länger warten: Sprung / Tempo [m/s]
V_VERTICAL = 0.15  # Mehrschritt: senkrechtes Absenken vor dem Greifen / Hochziehen nach dem Ablegen [m/s]
LIFT_H = 0.04  # Mehrschritt: getragenes Objekt nach dem Greifen so weit senkrecht anheben (vor dem Ablegen absenken)
CARRY_GUARD = 0.4  # so lange nach dem Greifen / vor dem Ablegen gilt der Tragezuschlag noch nicht [s]
CLEAR_Z = 2 * CUBE_HALF + 0.025
LEVEL_H = 2 * CUBE_HALF  # Höhe einer Stapelebene (in der Simulation steht ein Würfel für jedes Objekt)
BORDER_MARGIN = 0.01  # Landmarks so nah am Bildrand (normiert) → Hand abgeschnitten, Tiefe unbrauchbar
CUT_FIT = 0.25  # an Schnitten: so lange Abschnitte [s] je Seite für die Geradenanpassung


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
    # Transformation Kamera → Roboterframe, wie für die Handbahn verwendet (für image_to_robot)
    frame: dict | None = field(repr=False, default=None)

    def format_report(self) -> str:
        r = self.report
        lines = [
            f"  Hand erkannt:        {r['detection_rate'] * 100:.0f} % der Frames ({r['frames']} Frames, {r['duration_s']:.1f} s), größte Lücke {r['max_gap_s']:.2f} s",
            f"  Handabstand Kamera:  Ø {r['mean_depth_m']:.2f} m",
            f"  Kamera:              {r['camera']}",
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
def gaussian_smooth(x: np.ndarray, sigma_samples: float, odd: bool = False) -> np.ndarray:
    """Gauß-Glättung entlang der Zeit. odd=True: Rand per Punktspiegelung fortsetzen (erhält lineare Trends, kein
    Nachhinken am Rand – wichtig an Schnitten, wo die Bewegung weitergeht)."""
    if sigma_samples <= 0.3 or len(x) < 3:
        return x.copy()
    r = int(np.ceil(3 * sigma_samples))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_samples) ** 2)
    k /= k.sum()
    if odd and len(x) > r + 1:
        pad = np.concatenate([2 * x[:1] - x[r:0:-1], x, 2 * x[-1:] - x[-2 : -r - 2 : -1]])
    else:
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


def object_timelines(r: np.ndarray, grasp_runs: list[tuple[int, int]], run_obj: list[int], run_levels: list[tuple[int, int]],
                     static_xy: list | None = None) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:  # fmt: skip
    """Je Objekt (xy pro Frame, NaN während es getragen wird; Stapelebene pro Frame; aktiv pro Frame): anfangs am
    ersten Greifpunkt des Objekts, nach jedem Loslassen am Ablegepunkt. Aktiv = in der Lücke vor seiner Tragephase
    (Anfahrt) bzw. danach (Rückzug) – dort gilt der volle Trichter (senkrecht anfahren/wegziehen); im Rückzug
    (viertes Element) ohne Ausnahme über der Mitte: nach dem Ablegen nicht wieder tief an das Objekt heran. Sonst
    passiv (nur Kollisionsabstand). static_xy: nie bewegte Unterlagen (passiv)."""
    n = len(r)
    out = []
    bounds = [0] + [e for _, e in grasp_runs]  # Lücke vor Tragephase k: [Ende k-1, Beginn k)
    for o in dict.fromkeys(run_obj):
        runs = [(s, e, lv) for (s, e), oo, lv in zip(grasp_runs, run_obj, run_levels) if oo == o]
        xy, lvl = np.full((n, 2), np.nan), np.zeros(n)
        pos, level, t0 = r[runs[0][0], :2], runs[0][2][0], 0
        for s, e, (_, lr) in runs:
            xy[t0:s], lvl[t0:s] = pos, level
            if e >= n:
                t0 = n
                break
            pos, level, t0 = r[e, :2], lr, e
        xy[t0:], lvl[t0:] = pos, level
        active, retreat = np.zeros(n, bool), np.zeros(n, bool)
        for k, ((s, e), oo) in enumerate(zip(grasp_runs, run_obj)):
            if oo != o:
                continue
            active[bounds[k] : s] = True  # Anfahrt zu diesem Objekt
            if e < n:
                nxt = grasp_runs[k + 1][0] if k + 1 < len(grasp_runs) else n
                active[e:nxt] = retreat[e:nxt] = True  # Rückzug
        retreat &= ~np.concatenate([[False], active[:-1]]) | retreat  # (nur Lesbarkeit: Rückzug ⊂ aktiv)
        out.append((xy, lvl, active, retreat))
    for p in static_xy or []:
        out.append((np.tile(np.asarray(p, float), (n, 1)), np.zeros(n), np.zeros(n, bool), np.zeros(n, bool)))
    return out


def _relax_layout(pos: dict, d_min: float, skip=(), iters: int = 60) -> dict:
    """Lagen (Objekt → xy) minimal auseinanderschieben, bis alle Paare mindestens d_min Abstand haben (je Paar beide
    um die Hälfte der Überlappung entlang der Verbindungslinie, wiederholt für Gruppen). `skip`: Objekte, die auf einem
    anderen liegen (teilen dessen Lage) – bleiben unverändert und zählen nicht."""
    keys = [k for k in pos if k not in skip]
    p = {k: np.asarray(pos[k], float).copy() for k in pos}
    for _ in range(iters):
        moved = False
        for i, a in enumerate(keys):
            for b in keys[i + 1 :]:
                d = p[b] - p[a]
                n = float(np.linalg.norm(d))
                if n >= d_min - 1e-6:
                    continue
                u = d / n if n > 1e-6 else np.array([0.0, 1.0])
                shift = 0.5 * (d_min - n) * u
                p[a] -= shift
                p[b] += shift
                moved = True
        for k in keys:
            p[k] = np.clip(p[k], WS_LO, WS_HI)
        if not moved:
            break
    return p


def _keep_clear(xy: np.ndarray, others, d_min: float, iters: int = 10) -> np.ndarray:
    """Ablagepunkt von ruhenden Objekten (xy-Liste) auf mindestens d_min wegschieben (nur der Punkt bewegt sich)."""
    p = np.asarray(xy, float).copy()
    for _ in range(iters):
        moved = False
        for q in others:
            d = p - np.asarray(q, float)
            n = float(np.linalg.norm(d))
            if n < d_min - 1e-6:
                u = d / n if n > 1e-6 else np.array([0.0, 1.0])
                p = np.asarray(q, float) + u * d_min
                moved = True
        p = np.clip(p, WS_LO, WS_HI)
        if not moved:
            break
    return p


def _line_at(ts: np.ndarray, xs: np.ndarray, t: float) -> np.ndarray:
    """Ausgleichsgerade durch (ts, xs) – (N,) und (N, D) – ausgewertet bei t."""
    if len(ts) < 2:
        return xs[-1] if abs(t - ts[-1]) <= abs(t - ts[0]) else xs[0]
    A = np.column_stack([ts - t, np.ones_like(ts)])
    coef, *_ = np.linalg.lstsq(A, xs, rcond=None)
    return coef[1]


# ---------------------------------------------------------------------------------------------- Hauptfunktion
def _shot_point(shot: dict, i: int, uv, height: float = 0.0) -> np.ndarray | None:
    """Bildpunkt in Bild i → Punkt der waagrechten Ebene `height` über dem Tisch (xy im Tischframe der Bahn). Der Versatz der Einstellung ist die
    Lage ihrer Kamera, z = Höhe über dem Tisch (camera_heights)."""
    fx, fy, cx, cy = shot["K"]
    d = np.asarray(shot["R"]) @ np.array([(uv[0] - cx) / fx, (uv[1] - cy) / fy, 1.0])
    if d[2] > -0.05:  # (fast) waagrechter Sehstrahl: trifft den Tisch nicht oder beliebig weit weg
        return None
    eye = np.asarray(shot["offset"], float)
    if shot.get("ramp") is not None:  # über die Einstellung verteilter Versatz zum Anschluss an die nächste
        eye = eye + np.asarray(shot["ramp"], float) * np.clip((i - shot["a"]) / max(shot["b"] - 1 - shot["a"], 1), 0, 1)
    return eye[:2] + (d * ((height - eye[2]) / d[2]))[:2]


def footprint(point, box) -> np.ndarray | None:
    """Mitte der Standfläche eines ruhenden Objekts: Unterkante der Bildbox = vorderer Fußpunkt auf dem Tisch, die Mitte liegt um die halbe
    Breite dahinter (rund/quadratisch angenommen). point: Bildpunkt → Tischpunkt."""
    x, y, w, h = box
    pts = [point(uv) for uv in ((x, y + h), (x + w, y + h), (x + w / 2, y + h), (x + w / 2, y + h - max(2.0, 0.05 * h)))]
    if any(p is None for p in pts):
        return None
    bl, br, bc, up = (np.asarray(p, float) for p in pts)
    away = up - bc
    n = float(np.linalg.norm(away))
    return None if n < 1e-9 else bc + away / n * 0.5 * float(np.linalg.norm(br - bl))


def camera_heights(track: HandTrack, shots: list, geo: list, groups: list[int], places: list[dict], motion=None) -> tuple[dict, dict]:
    """Höhe jeder Kamera über dem Tisch (Kameragruppe → m) und Versatz zwischen Kameras. Bei jedem Greifen und Ablegen sind Hand und Gegenstand am
    selben Ort: Die Hand liefert die Entfernung (palm_depth), die Unterkante der Bildbox den Sehstrahl zum Tisch. Alle Ereignisse einer Kamera
    messen dieselbe Höhe, es gilt der Median – der Maßstab der Szene ist damit unabhängig vom Rauschen einzelner Bilder.
    geo: je Einstellung (Intrinsics, Drehung Kamera → Tisch) oder None. Versatz: Ein Gegenstand, der in Kamera A abgelegt und in Kamera B
    wieder gegriffen wird, lag still: {B: [(A, xy in A − xy in B)]}."""
    lm = track.image_lm[:, :, :2]
    whole = track.valid & ~((lm < BORDER_MARGIN) | (lm > 1.0 - BORDER_MARGIN)).any(axis=(1, 2))
    points = [None if g is None else grasp_points(track, g[0]) @ g[1].T for g in geo]
    found: dict[int, list] = {}
    foot = {}
    for k, p in enumerate(places):
        for j, (i, box) in enumerate(p["at"]):
            si = next((x for x, (a, b) in enumerate(shots) if a <= i < b), None)
            if si is None or geo[si] is None:
                continue
            (K, R), (a, b) = geo[si], shots[si]
            unit = {"K": (K.fx, K.fy, K.cx, K.cy), "R": R, "offset": np.array([0.0, 0.0, 1.0])}
            u = None if box is None else footprint(
                lambda uv: _shot_point(unit, i, uv if motion is None else motion.points(np.asarray(uv, float), i)), box)  # fmt: skip
            foot[k, j] = (groups[si], u)
            near = np.flatnonzero(track.valid[a:b] & (np.abs(track.t[a:b] - track.t[i]) <= EVENT_PAD)) + a
            if not len(near):
                continue
            near = near[whole[near]] if whole[near].any() else near  # (T14: Hand fast immer am Bildrand abgeschnitten)
            hand = np.median(points[si][near], axis=0) - [0.0, 0.0, HAND_H]
            ray = np.array([0.0, 0.0, -1.0] if u is None else [*u, -1.0])
            found.setdefault(groups[si], [[], []])[u is None].append(float(ray @ hand / (ray @ ray)))
    heights = {g: float(np.median(with_box or without)) for g, (with_box, without) in found.items()}
    heights = {g: h for g, h in heights.items() if h > 0.02}
    links: dict[int, list] = {}
    last: dict[int, tuple] = {}  # Gegenstand → (Kamera, Lage) beim letzten Ablegen
    for k, p in sorted(enumerate(places), key=lambda x: x[1]["t"]):
        for j in (0, 1):
            g, u = foot.get((k, j), (None, None))
            here = (g, u * heights[g]) if u is not None and g in heights else None
            if j == 0 and here is not None and last.get(p["obj"]) is not None and last[p["obj"]][0] != g:
                g0, q0 = last[p["obj"]]
                links.setdefault(g, []).append((g0, q0 - here[1]))
                links.setdefault(g0, []).append((g, here[1] - q0))
            if j == 1:
                last[p["obj"]] = here
    return heights, links


def image_layout(pts: list) -> tuple[list, dict]:
    """Greif- und Ablegepunkte (xy auf dem Tisch oder None) → Arbeitsraum des Roboters: (Lage je Ereignis im Roboterframe oder None, Abbildung
    {center, scale, target} für image_to_robot). Abstände bleiben erhalten, solange die mittleren Punkte in den Arbeitsraum passen; einzelne weit
    entfernte (von außerhalb geholt) rücken an den Rand."""
    ok = np.array([q for q in pts if q is not None])
    lo, hi = np.percentile(ok, [LAYOUT_CORE, 100 - LAYOUT_CORE], axis=0) if len(ok) > 2 else (ok.min(0), ok.max(0))
    size = (WS_HI - WS_LO) - 2 * CUBE_HALF
    scale = float(min(1.0, (size / np.maximum(hi - lo, 1e-6)).min()))
    m = {"center": 0.5 * (lo + hi), "scale": scale, "target": 0.5 * (WS_LO + WS_HI)}
    return [None if q is None else np.clip((q - m["center"]) * scale + m["target"], WS_LO, WS_HI) for q in pts], m


def retarget(
    track: HandTrack,
    cfg: RetargetConfig = RetargetConfig(),
    closed_override: np.ndarray | None = None,
    grip_source: str = "Daumen-Zeigefinger-Abstand",
    camera=None,
    shots: list[tuple[int, int]] | None = None,
    cameras: list | None = None,
    groups: list[int] | None = None,
    skip: set[int] | None = None,
    steps_info: list[dict] | None = None,
    replay_skips: set[int] | None = None,
    motion=None,
    places: list[dict] | None = None,
) -> RetargetResult:
    """closed_override: Greifzustand pro Frame des Tracks (z. B. aus interaction.grip_from_object);
    ohne Angabe wird er aus dem Daumen-Zeigefinger-Abstand bestimmt.
    camera: geschätzte Kamera (eine Einstellung). shots + cameras: Indexbereiche der Einstellungen auf dem Track
    und je eine Kamera (oder None = pitch/fov aus cfg) – für Videos mit Schnitten. groups: Kameragruppe je
    Einstellung (gleiche Kamera = gleiches Koordinatensystem, keine Verbindung über den Schnitt nötig). skip:
    Einstellungen ohne brauchbare Kamera – werden ausgelassen und überbrückt. replay_skips: davon diejenigen, die nur
    eine Wiederholung zeigen (replay.py) – die Einstellung danach setzt zur selben Weltzeit fort wie die davor.
    steps_info: Mehrschritt-Videos (object_states.object_steps) – je Tragephase {obj, t_grasp, on, grasp_level,
    release_level}: Höhen beim Greifen/Ablegen je Stapelebene, Sicherheitstrichter um alle ruhenden Objekte, Szene
    mit einem Würfel je Objekt und Schrittfolge (meta["task_desc"], tasks.SpecTask).
    places: je Tragephase {t, obj, at: ((Frame, Box) vor dem Greifen, (Frame, Box) nach dem Ablegen)} (pipeline.step_places). Damit stammen die
    Lagen der Gegenstände aus dem Bild: Boxen auf der Tischebene, Maßstab aus der Kamerahöhe (camera_heights, image_layout); die Handbahn läuft
    durch diese Punkte. Ohne places zählt die Handposition."""
    seen_lm = track.image_lm  # (Bildrand: wie im Bild)
    if motion is not None and motion.any():  # camera_motion.CameraMotion: Hände ohne Schwenk und Zoom der Kamera
        size = np.array([track.width, track.height], float)
        lm = track.image_lm.copy()
        for k in range(lm.shape[1]):
            lm[:, k, :2] = motion.points(lm[:, k, :2] * size, np.arange(len(lm))) / size
        track = replace(track, image_lm=lm)
    if cfg.task not in ("pick_place", "stack"):
        raise ValueError("task muss 'pick_place' oder 'stack' sein")
    if cfg.orientation not in ("fixed", "yaw"):
        raise ValueError("orientation muss 'fixed' oder 'yaw' sein")
    warnings: list[str] = []
    if track.valid.sum() < 10:
        raise ValueError(f"Zu wenige Frames mit erkannter Hand ({int(track.valid.sum())}).")

    # --- Einstellungen (Schnitte): jede mit eigener Kamera; ohne Angabe eine Einstellung für den ganzen Clip
    N = len(track)
    if shots is None:
        shots, cameras = [(0, N)], [camera]
    elif cameras is None:
        cameras = [None] * len(shots)
    first, last = np.flatnonzero(track.valid)[[0, -1]]
    skip = skip or set()

    def camera_of(cam):
        """Intrinsik und Drehung Kamera → Tisch: automatisch geschätzt (camera.CameraEstimate) oder aus pitch/fov."""
        if cam is None:
            return Intrinsics.from_fov(track.width, track.height, cfg.fov_deg), cam_to_table_rotation(cfg.pitch_deg, cfg.mirror)
        return cam.K, cam.rotation @ (np.diag([-1.0, 1.0, 1.0]) if cfg.mirror else np.eye(3))

    heights, links = {}, {}
    if places and closed_override is not None and np.any(closed_override):
        geo = [None if i in skip else camera_of(c) for i, c in enumerate(cameras)]
        heights, links = camera_heights(track, shots, geo, groups or list(range(len(shots))), places,
                                        motion if motion is not None and motion.any() else None)  # fmt: skip
    layout = bool(heights)
    if layout:  # Schritte vor der ersten bzw. nach der letzten erkannten Hand gehören dazu: ihre Lagen sind aus dem Bild bekannt
        held = np.flatnonzero(closed_override)
        first = min(first, max(int(np.searchsorted(track.t, track.t[held[0]] - LAYOUT_PAD)), 0))
        last = max(last, min(int(np.searchsorted(track.t, track.t[held[-1]] + LAYOUT_PAD)), N - 1))
    sl = slice(first, last + 1)
    t = track.t[sl]
    valid = track.valid[sl]
    dt_v = float(np.median(np.diff(t))) if len(t) > 1 else 1 / 30
    gaps = [(e - s) * dt_v for s, e in _runs(~valid)]
    max_gap = max(gaps, default=0.0)
    if max_gap > 0.5:
        warnings.append(f"Hand war bis zu {max_gap:.1f} s nicht sichtbar – Bahn dort nur interpoliert.")

    n = len(t)
    p = np.full((n, 3), np.nan)  # Greifpunkt im (gemeinsamen) Tischframe
    palm = np.full((n, 3), np.nan)
    aperture = np.full(n, np.nan)
    depths, cut_frac, cam_notes = [], [], []
    shot_frames: list[dict] = []  # je verwendeter Einstellung: Bildbereich, Intrinsik, Drehung, Versatz
    lifted = None
    prev_tail = None  # (Zeiten, Rohpositionen) am Ende der vorigen Einstellung – für die Verbindung am Schnitt
    prev_si = None  # zuletzt verarbeitete Einstellung (nur direkt anschließende werden extrapoliert verbunden)
    prev_join = None  # (Bereich, Zeiten, Index in shot_frames) der vorigen Einstellung, falls frei angeschlossen
    grounded = False  # Höhe über dem Tisch schon bekannt (heights)
    group_offset: dict[int, np.ndarray] = {}  # Versatz je Kameragruppe (gleiche Kamera = gleiches Koordinatensystem)
    for si, ((a, b), cam) in enumerate(zip(shots, cameras)):
        a2, b2 = max(a, first), min(b, last + 1)
        if b2 <= a2:
            continue
        loc = slice(a2 - first, b2 - first)
        ts, v = t[loc], valid[loc]
        if v.sum() < 2 or si in skip:  # ohne (verwertbare) Hand bzw. ohne brauchbare Kamera – wird überbrückt
            continue
        K, R = camera_of(cam)
        if cam is not None:
            cam_notes.append(f"Neigung {cam.pitch_deg:.0f}°, Rollen {cam.roll_deg:.0f}°, Bildwinkel {cam.fov_deg:.0f}°")
        lifted = lift_track(track, K, palm=True)

        # Tiefe bei abgeschnittener Hand unbrauchbar: Die Tiefe stammt aus der Handgröße; ragt die Hand über den
        # Bildrand, wirkt sie kleiner (= weiter weg) und die Bahn "stürzt" (in Draufsicht nach unten). Dort die Tiefe
        # aus den Nachbarframes interpolieren und den Punkt auf dem Sehstrahl des (sichtbaren) Greifpunkts neu setzen.
        g_raw = lifted.grasp_cam[a2:b2].copy()
        lm = seen_lm[a2:b2, :, :2]
        cut = v & ((lm < BORDER_MARGIN) | (lm > 1.0 - BORDER_MARGIN)).any(axis=(1, 2))
        good = v & ~cut
        if cut.any() and good.sum() >= 2:
            depth = np.interp(ts, ts[good], g_raw[good, 2])
            uv = lm[:, [THUMB_TIP, INDEX_TIP]].mean(axis=1) * [track.width, track.height]
            g_raw[cut, 0] = (uv[cut, 0] - K.cx) / K.fx * depth[cut]
            g_raw[cut, 1] = (uv[cut, 1] - K.cy) / K.fy * depth[cut]
            g_raw[cut, 2] = depth[cut]
        cut_frac.append((int(cut.sum()), len(cut)))
        if v.sum() >= 5:  # Entfernung ohne Ausreißer, Punkt auf seinem Sehstrahl halten
            z = median_filter(fill_gaps(ts, g_raw[:, 2], v), 2 * int(round(DEPTH_MEDIAN / 2 / dt_v)) + 1)
            g_raw[v] *= (z[v] / g_raw[v, 2])[:, None]

        # 3D-Greifpunkt im Kameraframe: Lücken füllen, glätten (Tiefe stärker) – nur innerhalb der Einstellung
        g = fill_gaps(ts, g_raw, v)
        raw = (g @ R.T) * cfg.scale  # ungeglättet, für die Verbindung am Schnitt
        odd = len(shots) > 1  # an Schnitten Rand fortsetzen statt festhalten
        g[:, :2] = gaussian_smooth(g[:, :2], cfg.smooth_xy / dt_v, odd)
        g[:, 2:] = gaussian_smooth(g[:, 2:], cfg.smooth_depth / dt_v, odd)
        ps = (g @ R.T) * cfg.scale
        # Stetigkeit am Schnitt: Ein Schnitt ändert die Position der Hand nicht (zeitlich durchgehender Schnitt).
        # Beide Seiten werden aus ihren Rohpositionen (je CUT_FIT s) linear auf den Schnittzeitpunkt extrapoliert –
        # geglättete Randwerte hinken bei bewegter Hand hinterher und würden einen bleibenden Versatz erzeugen.
        # Gleiche Kamera wie eine frühere Einstellung: deren Koordinatensystem übernehmen (z. B. Hauptkamera →
        # Nahaufnahme → zurück); sonst stetig an die vorige Einstellung anschließen.
        gid = groups[si] if groups is not None else si
        offset = np.zeros(3)  # Lage der Kamera im gemeinsamen Tischframe
        reused = gid in group_offset
        if reused:
            offset = group_offset[gid]
            # Rückkehr zu einer bekannten Kamera direkt nach einer frei angeschlossenen Einstellung (z. B. Nahaufnahme
            # zwischen zwei Einstellungen der Hauptkamera): Auch hier ändert der Schnitt die Handposition nicht. Der
            # Versatz am Schnitt (Maßstabsfehler der eingeschobenen Einstellung) wird linear über sie verteilt – sonst
            # springt die Bahn am Schnitt (Video_8_Keys/Video_10: 30–45 cm, mit dem Würfel in der Hand)
            across_replay = prev_si is not None and si - prev_si > 1 and all(
                x in (replay_skips or ()) for x in range(prev_si + 1, si))  # fmt: skip
            if prev_join is not None and (prev_si == si - 1 or across_replay):
                loc_p, ts_p, k_p = prev_join
                head = ts <= ts[0] + CUT_FIT
                if across_replay:  # dazwischen nur eine Wiederholung: Ende davor = Anfang danach (gleiche Weltzeit)
                    gap = _line_at(ts[head], raw[head] + offset, ts[0]) - _line_at(prev_tail[0], prev_tail[1],
                                                                                   prev_tail[0][-1])  # fmt: skip
                else:
                    tc = 0.5 * (prev_tail[0][-1] + ts[0])
                    gap = _line_at(ts[head], raw[head] + offset, tc) - _line_at(prev_tail[0], prev_tail[1], tc)
                if gid in heights and shot_frames[k_p]["group"] in heights:
                    gap[2] = 0.0  # beide Kameras kennen die Tischhöhe
                w = (ts_p - ts_p[0]) / max(ts_p[-1] - ts_p[0], 1e-6)
                p[loc_p] += w[:, None] * gap
                shot_frames[k_p]["ramp"] = np.asarray(gap, float).copy()
        elif prev_tail is not None:
            if prev_si == si - 1:  # direkt anschließend: beidseitig auf den Schnittzeitpunkt extrapolieren
                tc = 0.5 * (prev_tail[0][-1] + ts[0])
                head = ts <= ts[0] + CUT_FIT
                offset = _line_at(prev_tail[0], prev_tail[1], tc) - _line_at(ts[head], raw[head], tc)
            else:  # dazwischen ausgelassene Einstellung: ohne Extrapolation an die letzte bekannte Position
                offset = prev_tail[1][-1] - raw[0]
        if not reused:
            known = [group_offset[g][:2] + d * cfg.scale for g, d in links.get(gid, []) if g in group_offset]
            if known:  # ein Gegenstand lag in beiden Kameras am selben Ort
                offset[:2] = np.median(known, axis=0)
            if gid in heights:  # Tisch = Höhe 0
                rise = heights[gid] * cfg.scale - offset[2]
                offset[2] += rise
                if not grounded:  # Kameras davor zeigen kein Greifen oder Ablegen: ihre Höhe folgt aus der Stetigkeit am Schnitt
                    p[: loc.start, 2] += rise
                    for sh in shot_frames:
                        sh["offset"][2] += rise
                    for g in group_offset:
                        group_offset[g] = group_offset[g] + [0.0, 0.0, rise]
                    grounded = True
        prev_join = (loc, ts, len(shot_frames)) if not reused and prev_tail is not None else None
        group_offset.setdefault(gid, offset)
        ps += offset
        shot_frames.append({"a": int(a2), "b": int(b2), "K": (float(K.fx), float(K.fy), float(K.cx), float(K.cy)),
                            "R": R.copy(), "offset": np.asarray(offset, float).copy(), "group": gid})  # fmt: skip
        tail = ts >= ts[-1] - CUT_FIT
        prev_tail = (ts[tail], raw[tail] + offset)
        prev_si = si
        p[loc] = ps
        palm[loc] = gaussian_smooth(fill_gaps(ts, lifted.palm_dir_cam[a2:b2], v), 0.08 / dt_v) @ R.T
        aperture[loc] = gaussian_smooth(median_filter(fill_gaps(ts, lifted.aperture[a2:b2], v), 5), 0.03 / dt_v)
        depths.append(float(np.nanmean(lifted.grasp_cam[a2:b2, 2])))
    ok = np.isfinite(p[:, 0])
    if ok.sum() < 2:
        raise ValueError("Keine auswertbare Einstellung (Hand nicht erkannt oder keine Kamerageometrie).")
    if not ok.all():  # Einstellungen ohne Hand überbrücken
        p, palm = fill_gaps(t, np.nan_to_num(p), ok), fill_gaps(t, np.nan_to_num(palm), ok)
        aperture = fill_gaps(t, np.nan_to_num(aperture), ok)
    n_cut = sum(c for c, _ in cut_frac)
    if n_cut > 0.1 * n:
        warnings.append(f"Hand in {n_cut / n * 100:.0f} % der Frames am Bildrand abgeschnitten – Tiefe dort interpoliert.")
    if len(depths) > 1:  # nur Einstellungen mit Hand zählen (z. B. nicht ein schwarzer Vorspann)
        same = groups is not None and len(set(groups)) < len(groups)
        warnings.append(f"{len(depths)} Einstellungen (Schnitte) mit Hand verbunden"
                        + (" – gleiche Kamera erkannt, gemeinsames Koordinatensystem." if same else "."))  # fmt: skip
    if skip:
        warnings.append(f"{len(skip)} Einstellung(en) ohne brauchbare Kamerageometrie überbrückt.")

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
    # Mehrschritt: je Tragephase Objekt, Stapelebenen (beim Greifen, beim Ablegen) und Unterlage
    multi = bool(steps_info) and bool(grasp_runs)
    if multi:
        infos = [s for s in steps_info if s.get("t_grasp") is not None]
        run_info = [min(infos, key=lambda s: abs(s["t_grasp"] - t[a])) if infos else {} for a, _ in grasp_runs]
        run_obj = [int(i.get("obj", 0)) for i in run_info]
        run_levels = [(int(i.get("grasp_level") or 0), int(i.get("release_level") or 0)) for i in run_info]
        run_on = [i.get("on") for i in run_info]
    else:
        run_obj = [0] * len(grasp_runs)
        run_levels = [(0, 0)] * len(grasp_runs)
        run_on = [None] * len(grasp_runs)

    # Szene: Objekt am ersten Greifpunkt, Ziel am letzten Ablegepunkt
    i_g = grasp_runs[0][0] if grasp_runs else None
    i_l = grasp_runs[-1][1] if grasp_runs and grasp_runs[-1][1] < len(closed) else None
    if len(grasp_runs) > 1 and not multi:
        warnings.append(f"{len(grasp_runs)} Greifphasen erkannt – Ziel ist der letzte Ablegepunkt.")
    if i_g is not None and i_l is None:
        warnings.append("Objekt wird bis zum Videoende gehalten (kein Loslassen erkannt).")

    # --- Lagen der Gegenstände aus dem Bild: Box auf der Tischebene, sonst (nicht zu sehen) die Hand
    seen_at, layout_map = {}, None  # Bildindex (Beginn, Ende der Tragephase) → Lage im Roboterframe
    if layout and grasp_runs:
        events = []
        for s, e in grasp_runs:
            near = min(places, key=lambda q: abs(q["t"] - t[s]))
            for k, (i, box) in zip((s, min(e, n - 1)), near["at"]):
                sh = next((x for x in shot_frames if x["a"] <= i < x["b"]), None)
                q = None if box is None or sh is None else footprint(
                    lambda uv, i=i, sh=sh: _shot_point(sh, i, uv if motion is None else motion.points(np.asarray(uv, float), i)), box)  # fmt: skip
                events.append((k if k == s else e, p[k, :2].copy() if q is None else q))
        lay, layout_map = image_layout([q for _, q in events])
        seen_at = {k: q for (k, _), q in zip(events, lay)}

    # --- Verankerung im Roboter-Arbeitsraum
    center = np.asarray(cfg.workspace_center, float)
    place_z = GRASP_Z + (2 * CUBE_HALF if cfg.task == "stack" else 0.0) + PLACE_CLEARANCE
    if i_g is not None:
        anchor = p[i_g].copy()
        mid_xy = 0.5 * (p[i_g, :2] + p[i_l, :2]) if i_l is not None else p[i_g, :2]
        target = np.array([*center, GRASP_Z])
        anchor_vec = np.array([*mid_xy, anchor[2]])
    else:
        anchor_vec = np.array([*p[:, :2].mean(0), p[:, 2].min()])
        target = np.array([*center, 0.08])
    rel = p - anchor_vec
    # Maßstab nur am aufgabenrelevanten Abschnitt (Greifen bis Loslassen) prüfen; Anfang/Ende der Bewegung
    # (Hand kommt vom Körper der Person) werden stattdessen an den Arbeitsraumrand begrenzt.
    scale_fit = 1.0
    seg = slice(i_g, (i_l if i_l is not None else len(rel) - 1) + 1) if i_g is not None else slice(None)
    xy = rel[seg, :2]
    over = np.maximum(xy / np.maximum(WS_HI - center, 1e-6), xy / np.minimum(WS_LO - center, -1e-6))
    if layout_map is not None:  # dieselbe Abbildung wie für die Gegenstände
        scale_fit = layout_map["scale"] if cfg.fit_workspace else 1.0
        anchor_vec, target = np.array([*layout_map["center"], 0.0]), np.array([*layout_map["target"], 0.0])
        rel = (p - anchor_vec) * scale_fit
        if scale_fit < 1.0:
            warnings.append(f"Szene größer als der Arbeitsraum – auf {scale_fit * 100:.0f} % verkleinert.")
    elif over.max() > 1.0:
        if cfg.fit_workspace:
            scale_fit = 1.0 / over.max()
            rel = rel * scale_fit
            warnings.append(f"Greif-/Ablegebewegung größer als der Arbeitsraum – auf {scale_fit * 100:.0f} % verkleinert.")
        else:
            warnings.append("Bahn verlässt den Arbeitsraum (fit_workspace=False).")
    r = rel + target
    r[:, :2] = np.clip(r[:, :2], WS_LO, WS_HI)

    # --- Mehrschritt: Lagekorrektur. Die Handposition ist zum Stapeln zu ungenau (auf 2 cm genau nötig). Aus der
    # Schrittfolge ist bekannt, wo jedes Objekt liegt: Ablegen "auf" j → Ablegepunkt = aktuelle Lage von j; erneutes
    # Greifen eines Objekts → dort, wo es zuletzt abgelegt wurde. Die Korrektur wird zwischen den Ereignissen linear
    # verteilt (wie die Höhenkorrektur).
    if (multi or seen_at) and cfg.contact_fix:
        # Szene entzerren: Die Stellvertreter-Würfel (5 cm) brauchen Platz für die Greiferfinger. Reale Objekte stehen
        # oft dicht (Tasse vor Verpackung, Würfel dahinter – T14) und der Maßstab aus der Handgröße fällt eher zu klein
        # aus; ohne Abstand stecken die Würfel ineinander oder der Sicherheitstrichter hebt Griff und Ablage über den
        # Nachbarn (T14, T17, T22, TT5). Startlagen werden minimal auseinandergeschoben, freie Ablagen von gerade
        # ruhenden Objekten weg; die Bahn folgt über die Lagekorrektur.
        start: dict[int, np.ndarray] = {}
        stacked: set[int] = set()  # liegt anfangs auf einem anderen Objekt (gleiche Lage wie dieses)
        for k, ((s, _), o) in enumerate(zip(grasp_runs, run_obj)):
            if o not in start:
                start[o] = r[s, :2].copy() if seen_at.get(s) is None else seen_at[s].copy()
                if run_levels[k][0] > 0:
                    stacked.add(o)
        start = _relax_layout(start, SCENE_MIN_DIST, skip=stacked)
        pos_of: dict[int, np.ndarray] = {}
        idx, corr = [], []
        for (s, e), o, on in zip(grasp_runs, run_obj, run_on):
            idx.append(s)
            at = pos_of[o] if o in pos_of else start[o]  # (nicht "target" – das ist die Verankerung)
            corr.append(at - r[s, :2])
            pos_of[o] = at.copy()
            if e >= len(r):
                break
            idx.append(e)
            if on is not None and on >= 0 and on in pos_of:
                corr.append(pos_of[on] - r[e, :2])
                pos_of[o] = pos_of[on].copy()
            else:
                resting = [pos_of.get(j, start[j]) for j in start if j != o]
                put = r[e, :2] if seen_at.get(e) is None else seen_at[e]
                place = _keep_clear(put.copy(), resting, SCENE_MIN_DIST)
                corr.append(place - r[e, :2])
                pos_of[o] = place
        corr = np.array(corr)
        big = np.linalg.norm(corr, axis=1).max() if len(corr) else 0.0
        r[:, :2] += np.stack([np.interp(np.arange(len(r)), idx, corr[:, j]) for j in (0, 1)], axis=1)
        if big > 0.03 and layout_map is None:
            warnings.append(f"Greif-/Ablegepunkte an die Objektlage angepasst (max. {big * 100:.0f} cm).")

    # --- Kontaktkorrektur der Höhe: bei jedem Greifen/Loslassen steht das Objekt auf dem Tisch (bzw. beim letzten
    # Ablegen im Stack-Task auf dem Zielwürfel). Abweichungen (Tiefendrift) werden dazwischen linear ausgeglichen.
    contact_corr = None
    contact_idx, contact_off = [], []  # Höhenkorrektur je Ereignis (für die Tischhöhe in image_to_robot)
    if cfg.contact_fix and grasp_runs:
        idx, req = [], []
        for k, (s, e) in enumerate(grasp_runs):
            idx.append(s)
            req.append(GRASP_Z + LEVEL_H * run_levels[k][0])
            if e < len(r):
                idx.append(e)
                if multi:
                    lv = run_levels[k][1]
                    req.append(GRASP_Z + LEVEL_H * lv + (STACK_CLEARANCE if lv > 0 else PLACE_CLEARANCE))
                else:
                    req.append(place_z if k == len(grasp_runs) - 1 else GRASP_Z + PLACE_CLEARANCE)
        offsets = np.array(req) - r[idx, 2]
        contact_idx, contact_off = list(idx), [float(o) for o in offsets]
        r[:, 2] += np.interp(np.arange(len(r)), idx, offsets)
        contact_corr = float(offsets[np.argmax(np.abs(offsets))])
        if abs(contact_corr) > (0.06 if layout_map is None else 0.2):
            warnings.append(
                f"Große Höhenkorrektur ({contact_corr * 100:+.0f} cm) – Kameraneigung (--pitch) oder Bildwinkel (--fov) prüfen."
            )
    if (r[:, 2] > Z_MAX).any():
        warnings.append("Bahn reicht über die maximale Höhe – wird begrenzt.")
    r[:, 2] = np.clip(r[:, 2], Z_MIN, Z_MAX)
    # Getragenes Objekt kann nicht in den Tisch: während des Greifens mindestens Greifhöhe
    r[closed, 2] = np.maximum(r[closed, 2], GRASP_Z)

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
    # Über einen Schnitt nicht interpolieren: Beide Seiten stammen aus verschiedenen Kamera-Anpassungen und liegen
    # oft Zentimeter auseinander. Ein Takt zwischen den letzten Bild davor und dem ersten danach gehört zur neuen
    # Einstellung – sonst landete ein Greiferwechsel genau am Schnitt (Ablegen beim Kamerawechsel, Video_8_Keys,
    # T22) auf dem Mittelpunkt zwischen beiden Systemen.
    for a, _ in shots:
        k = a - first
        if 0 < k < len(t_rel):
            m = (tg > t_rel[k - 1]) & (tg < t_rel[k])
            pos_g[m], yaw_g[m], closed_g[m] = r[k], yaw[k], closed[k]
    # --- Sicherheitstrichter um das ruhende Objekt: Eine menschliche Hand darf sich seitlich und tief nähern,
    # ein Parallelgreifer würde das Objekt dabei wegschieben. Außerhalb der Tragephasen muss der TCP daher über der
    # Objektoberkante bleiben, solange er nicht über dem Objekt zentriert ist (Anfahren/Wegziehen senkrecht).
    static_xy = [r[e, :2] for (s, e), on in zip(grasp_runs, run_on) if on == -1 and e < len(r)]  # unverfolgte Unterlagen
    if cfg.clearance and grasp_runs:
        frame_of_grid = np.clip(np.searchsorted(t_rel, tg, side="right") - 1, 0, len(t_rel) - 1)
        if multi:
            timelines = object_timelines(r, grasp_runs, run_obj, run_levels, static_xy)
        else:
            timelines = [(resting_object_xy(r, grasp_runs), np.zeros(len(r)), np.ones(len(r), bool), np.zeros(len(r), bool))]
        # Mehrere Objekte: Über einem aktiven Objekt zentriert (Greifen/Ablegen) gelten von den übrigen nur die
        # Kollisionsabstände – sonst höbe der Trichter eines Nachbarwürfels den Griff an.
        geo = []
        release_step = np.zeros(len(pos_g), bool)  # erster offener Schritt nach einer Tragephase (dort wird abgelegt)
        release_step[1:] = closed_g[:-1] & ~closed_g[1:]
        for xy, lvl, act, ret in timelines:
            obj_g, lv_g, act_g = xy[frame_of_grid], lvl[frame_of_grid], act[frame_of_grid]
            if not multi:  # (ein Objekt: während des Tragens kein Trichter)
                obj_g[closed_g] = np.nan
            d = np.linalg.norm(pos_g[:, :2] - obj_g, axis=1)
            inner = np.where(np.isfinite(d), _smoothstep((d - CLEAR_R0) / (CLEAR_R1 - CLEAR_R0)), 1.0)
            if multi:  # Rückzug: über der Mitte keine Ausnahme mehr (außer im Ablegeschritt selbst)
                inner = np.where(ret[frame_of_grid] & ~release_step, 1.0, inner)
            geo.append((d, inner, lv_g, act_g))
        z_safe = np.full(len(pos_g), -np.inf)
        carry = np.zeros(len(pos_g), bool)  # getragener Würfel (angehoben) braucht mehr Abstand
        if multi:
            guard = int(round(CARRY_GUARD / cfg.dt))
            for a, b in _runs(closed_g):
                carry[a + guard : max(a + guard, b - guard)] = True
        for i, (d, inner, lv_g, act_g) in enumerate(geo):
            centered_other = np.zeros(len(pos_g))
            for j, (_, inner_j, _, act_j) in enumerate(geo):
                if j != i:
                    centered_other = np.maximum(centered_other, np.where(act_j | carry, 1.0 - inner_j, 0.0))
            outer = 1.0 - _smoothstep((d - CLEAR_R2) / (CLEAR_R3 - CLEAR_R2))
            p0, p1 = np.where(carry, CLEAR_C0, CLEAR_P0), np.where(carry, CLEAR_C1, CLEAR_P1)
            near_p = 1.0 - _smoothstep((d - p0) / (p1 - p0))  # passiv: nur Finger- bzw. Würfelreichweite
            if multi:  # beim Tragen über diesem Objekt zentriert = darauf ablegen: dann kein Zusatzabstand
                near_p = np.where(carry, near_p * inner, near_p)
            zg, zc = GRASP_Z + LEVEL_H * lv_g, CLEAR_Z + LEVEL_H * lv_g + np.where(carry, CARRY_EXTRA_Z, 0.0)
            full = (1.0 - centered_other) * inner * outer + centered_other * near_p
            w = np.where(act_g & ~carry, full, near_p)
            region = np.isfinite(d)
            if multi:  # mehrere Objekte: außerhalb des Trichters keine Untergrenze (sonst gälte überall die
                region &= d < np.where(act_g & ~carry, CLEAR_R3, p1)  # Greifhöhe eines gestapelten Objekts)
            z_safe = np.maximum(z_safe, np.where(region, zg + w * (zc - zg), -np.inf))
        pos_g[:, 2] = np.maximum(pos_g[:, 2], z_safe)

    # --- Mehrschritt: senkrechte Stücke an jedem Greif-/Ablegeereignis (wie der programmierte Experte): vor dem
    # Greifen senkrecht absenken, danach das Objekt LIFT_H senkrecht anheben; vor dem Ablegen aus LIFT_H senkrecht
    # absenken, danach hochziehen, bis die Fingerspitzen über dem Objekt sind. Die Hand schwebt sonst oft tief neben
    # den Objekten und bewegt sich schräg weg – offene Finger oder der getragene Würfel schieben dabei Würfel weg.
    runs_g = _runs(closed_g)
    if multi and len(runs_g) == len(run_levels):
        def vertical(k, stop, step, z_top):
            # ab Schritt k (Ereignis) in Richtung `step`: xy auf die Ereignisstelle, Höhe monoton; ist die Hand dort
            # schon seitlich versetzt, aber noch tief, mit V_VERTICAL senkrecht auf z_top – bis z_top erreicht ist
            center = pos_g[k, :2].copy()
            z, j = pos_g[k, 2], k + step
            while 0 <= j < n and j != stop and z < z_top:
                if np.linalg.norm(pos_g[j, :2] - center) < CLEAR_R1:
                    z = max(pos_g[j, 2], z)  # zentriert: Bahn der Hand (senkrecht) übernehmen
                else:
                    z = min(z_top, max(pos_g[j, 2], z + V_VERTICAL * cfg.dt))
                pos_g[j] = [*center, z]
                j += step
            for m in range(4):  # waagrecht weich zur Handbahn zurück
                jj = j + m * step
                if not (0 <= jj < n) or jj == stop:
                    break
                a_ = (m + 1) / 5
                pos_g[jj, :2] = (1 - a_) * center + a_ * pos_g[jj, :2]
                pos_g[jj, 2] = max(pos_g[jj, 2], z_top)

        for k, ((a, b), (lg, lr)) in enumerate(zip(runs_g, run_levels)):
            prev_b = runs_g[k - 1][1] if k > 0 else -1
            vertical(a, prev_b, -1, CLEAR_Z + LEVEL_H * lg)  # rückwärts ab dem Greifen: senkrechte Anfahrt
            if b < n:  # rückwärts ab dem Ablegen: senkrecht absenken (erst danach, damit es Vorrang hat)
                vertical(b, a, -1, pos_g[b, 2] + LIFT_H)
            vertical(a, b, +1, pos_g[a, 2] + LIFT_H)  # vorwärts ab dem Greifen: senkrecht anheben
            if b < n:
                nxt = runs_g[k + 1][0] if k + 1 < len(runs_g) else n
                vertical(b, nxt, +1, CLEAR_Z + LEVEL_H * lr)  # vorwärts ab dem Ablegen: senkrechter Rückzug

    # --- Mehrschritt: nach dem letzten Ablegen nur noch kurz nach oben zurückziehen. Danach verlässt die Hand meist
    # das Bild (Tiefe unbrauchbar) – ein Abtauchen zum Tisch würde einen gebauten Turm umwerfen.
    if multi and grasp_runs and grasp_runs[-1][1] < len(closed):
        k_rel = int(np.searchsorted(tg, t_rel[grasp_runs[-1][1]]))
        if k_rel < n:
            pos_g[k_rel:, 2] = np.maximum.accumulate(np.maximum(pos_g[k_rel:, 2], pos_g[k_rel, 2]))
            n = min(n, k_rel + int(round(FINAL_RETREAT / cfg.dt)) + 1)
            pos_g, yaw_g, closed_g, src_g = pos_g[:n], yaw_g[:n], closed_g[:n], src_g[:n]

    # --- Pausen an Greifereignissen: erst Arm beruhigen (alter Greiferzustand), dann Greifer schalten und halten
    n_settle = int(round(cfg.grip_settle / cfg.dt))
    n_pause = int(round(cfg.grip_pause / cfg.dt))
    rows, src = [], []
    for k in range(n):
        if k > 0 and closed_g[k] != closed_g[k - 1]:
            # Der Arm muss den Greifpunkt erreicht haben: springt die Bahn hier (Schnitt), länger warten
            jump = float(np.linalg.norm(pos_g[k] - pos_g[k - 1]))
            n_wait = n_settle + int(np.ceil(jump / (SETTLE_SPEED * cfg.dt)))
            for state, count in ((closed_g[k - 1], n_wait), (closed_g[k], n_pause)):
                for _ in range(count):
                    rows.append((pos_g[k], yaw_g[k], state))
                    src.append(src_g[k])
        elif k > 0:
            m = int(np.ceil(np.linalg.norm(pos_g[k] - pos_g[k - 1]) / (MAX_SPEED * cfg.dt)))
            for j in range(1, m):  # Zwischenschritte: gleiche Strecke, höchstens MAX_SPEED
                w = j / m
                rows.append(((1 - w) * pos_g[k - 1] + w * pos_g[k], (1 - w) * yaw_g[k - 1] + w * yaw_g[k], closed_g[k]))
                src.append((1 - w) * src_g[k - 1] + w * src_g[k])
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
    task_desc = None
    if multi and i_g is not None:
        # ein Würfel je Objekt (am ersten Greifpunkt) und je unverfolgter Unterlage; Ziel je Schritt: Zielscheibe am
        # Ablegepunkt (frei) oder Oberseite des Bezugswürfels (auf)
        order = list(dict.fromkeys(run_obj))
        cube_of = {o: i for i, o in enumerate(order)}
        cubes_xy = [r[next(s for (s, _), oo in zip(grasp_runs, run_obj) if oo == o), :2] for o in order]
        steps, zones = [], []
        for (s, e), o, on in zip(grasp_runs, run_obj, run_on):
            if e >= len(r):
                continue  # nicht abgelegt
            if on is None or (on >= 0 and on not in cube_of):
                steps.append({"obj": cube_of[o], "goal": "zone", "ref": len(zones)})
                zones.append([float(v) for v in r[e, :2]])
            elif on == -1:
                cubes_xy.append(r[e, :2])
                steps.append({"obj": cube_of[o], "goal": "on", "ref": len(cubes_xy) - 1})
            else:
                steps.append({"obj": cube_of[o], "goal": "on", "ref": cube_of[on]})
        if steps and len(cubes_xy) <= len(SPEC_COLORS):
            task_desc = spec_task_desc(len(cubes_xy), steps)
            scene = {"cubes": {SPEC_COLORS[i]: [float(xy[0]), float(xy[1]), 0.0] for i, xy in enumerate(cubes_xy)},
                     "zones": zones}  # fmt: skip
            for i in range(len(cubes_xy)):
                for j in range(i + 1, len(cubes_xy)):
                    if np.linalg.norm(cubes_xy[i] - cubes_xy[j]) < 0.07:
                        warnings.append(f"Würfel {i + 1} und {j + 1} starten sehr nah beieinander.")
        else:
            warnings.append("Mehrschritt-Szene nicht darstellbar (kein Schritt abgelegt oder zu viele Objekte).")
    elif i_g is not None and i_l is not None:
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
        "retarget": {**asdict(cfg), "scale_used": cfg.scale * scale_fit, "grip_threshold_used": float(thr), "grip_source": grip_source,
                     "cameras": [c.to_dict() if c is not None else None for c in cameras], "shots": [list(x) for x in shots]},
    }
    if scene is not None:
        meta["scene"] = scene
    if task_desc is not None:
        meta["task_desc"] = task_desc
        meta["task"] = "spec"
    traj = Trajectory("ee_abs", cfg.dt, actions, meta, extras={"source_time": source_time})

    report = {
        "frames": len(track),
        "detection_rate": track.detection_rate,
        "duration_s": float(track.t[-1] - track.t[0]) if len(track) > 1 else 0.0,
        "max_gap_s": max_gap,
        "mean_depth_m": float(np.mean(depths)),
        "camera": (
            ("automatisch – " + " | ".join(cam_notes)) if cam_notes
            else f"vorgegeben – Neigung {cfg.pitch_deg:.0f}°, Bildwinkel {cfg.fov_deg:.0f}°"
        ),
        "shots": len(depths),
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
        "scene": {"cube": r[i_g, :2].tolist(), "goal": r[i_l, :2].tolist()} if scene and not task_desc else None,
        "task_desc": task_desc,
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
    frame = {"first": int(first), "shots": shot_frames, "scale": float(cfg.scale), "anchor": anchor_vec,
             "scale_fit": float(scale_fit), "target": target, "contact_idx": contact_idx, "contact_off": contact_off,
             "width": track.width, "height": track.height}  # fmt: skip
    if motion is not None and motion.any():
        frame["motion"] = motion
    if layout_map is not None:
        frame["layout"] = layout_map
    return RetargetResult(traj, report, track.t.copy(), f_closed, f_ap, f_pos, lifted, frame)


def contact_offset_at(frame: dict | None, t_track: np.ndarray, t: float) -> float | None:
    """Höhenkorrektur der Bahn (Kontaktkorrektur) zum Videozeitpunkt t; None ohne Korrektur."""
    if not frame or not frame.get("contact_idx"):
        return None
    i = min(int(np.searchsorted(t_track, t)), len(t_track) - 1) - frame["first"]
    return float(np.interp(i, frame["contact_idx"], frame["contact_off"]))


def placed_height(frame: dict | None, t_track: np.ndarray, t_grasp: float, t_release: float) -> float | None:
    """Wie viel höher die Hand beim Ablegen stand als beim Greifen [m] – ≈ Höhe einer Unterlage, auf die gestellt
    wurde (die Kontaktkorrektur zieht beide Ereignisse auf Tischhöhe; ihr Unterschied ist der Höhenunterschied der
    Hand, bis auf die Tiefendrift dazwischen). None ohne Korrektur."""
    a, b = contact_offset_at(frame, t_track, t_grasp), contact_offset_at(frame, t_track, t_release)
    if a is None or b is None:
        return None
    # nur innerhalb derselben Kamera vergleichbar (Einstellungen anderer Kameras sind nur grob aneinandergefügt)
    rot = []
    for t in (t_grasp, t_release):
        i = min(int(np.searchsorted(t_track, t)), len(t_track) - 1)
        sh = next((x for x in frame.get("shots", []) if x["a"] <= i < x["b"]), None)
        rot.append(None if sh is None else np.asarray(sh["R"]))
    if rot[0] is None or rot[1] is None or not np.allclose(rot[0], rot[1]):
        return None
    return a - b + PLACE_CLEARANCE


def image_to_robot(frame: dict, frame_index: int, uv, height: float = CUBE_HALF) -> np.ndarray | None:
    """Bildpunkt (u, v) [px] im Videoframe `frame_index` (Index der Handspur) → Position (x, y) im Roboterframe.

    Mit derselben Transformation wie die Handbahn (Kamera und Versatz der Einstellung, Verankerung, Maßstab): Der
    Sehstrahl wird mit der waagrechten Ebene in `height` über dem Tisch geschnitten (Standard: Würfelmitte – für die
    Mitte einer Objektbox). Die Tischhöhe folgt der Höhenkorrektur der Bahn (Tiefendrift der Hand). None, wenn der
    Frame in keiner verwendeten Einstellung liegt oder der Strahl die Ebene nicht trifft."""
    if not frame or not frame.get("shots"):
        return None
    if frame.get("motion") is not None:
        uv = frame["motion"].points(np.asarray(uv, float), int(np.clip(frame_index, 0, len(frame["motion"].M) - 1)))
    shots = frame["shots"]
    shot = next((sh for sh in shots if sh["a"] <= frame_index < sh["b"]), None)
    if shot is None:  # Frame in ausgelassener Einstellung: nächstgelegene Einstellung derselben Bahn
        shot = min(shots, key=lambda sh: min(abs(frame_index - sh["a"]), abs(frame_index - (sh["b"] - 1))))
    if frame.get("layout") is not None:  # Lagen aus dem Bild (image_layout)
        m = frame["layout"]
        q = _shot_point(shot, frame_index, uv, height)
        return None if q is None else (q - m["center"]) * m["scale"] + m["target"]
    fx, fy, cx, cy = shot["K"]
    d_cam = np.array([(uv[0] - cx) / fx, (uv[1] - cy) / fy, 1.0])
    sf = frame["scale"] * frame["scale_fit"]
    d_r = (np.asarray(shot["R"]) @ d_cam) * sf
    off = np.asarray(shot["offset"], float)
    if shot.get("ramp") is not None:  # über die Einstellung verteilter Versatz zum Anschluss an die nächste
        off = off + np.asarray(shot["ramp"], float) * np.clip((frame_index - shot["a"]) / max(shot["b"] - 1 - shot["a"], 1), 0, 1)
    o_r = (off - frame["anchor"]) * frame["scale_fit"] + frame["target"]
    i = frame_index - frame["first"]
    drift = float(np.interp(i, frame["contact_idx"], frame["contact_off"])) if frame["contact_idx"] else 0.0
    z_plane = height - drift  # vor der Höhenkorrektur lag der Tisch um `drift` verschoben
    if abs(d_r[2]) < 1e-9:
        return None
    lam = (z_plane - o_r[2]) / d_r[2]
    if lam <= 0:
        return None
    return (o_r + lam * d_r)[:2]


# Ruhende Hindernisse (Bezugsobjekte, die erst nach dem Retargeting bekannt sind): getragener Würfel bzw. offene Finger
# dürfen sie nicht streifen. Radien so, dass ein Ablegen direkt daneben (tasks.NEAR_MIN = 6,5 cm Mittenabstand) nicht
# angehoben wird.
OBST_CARRY = (0.055, 0.065)  # getragen: 5-cm-Würfel neben 5-cm-Würfel + Spiel
OBST_OPEN = (0.045, 0.06)  # offene Finger


def clear_obstacles(actions: np.ndarray, obstacles_xy, dt: float = 0.05, heights=None,
                    windows=None) -> tuple[np.ndarray, float]:  # fmt: skip
    """ee_abs-Aktionen (T, 8) so anheben, dass sie ruhende Würfel an obstacles_xy nicht streifen: innerhalb eines
    Zylinders um jedes Hindernis muss der TCP über dessen Oberkante (+ Fingerspitzen bzw. getragener Würfel) bleiben.
    heights: je Hindernis zusätzliche Höhe [m] (Würfel auf einer Unterlage); windows: je Hindernis (i0, i1) – nur in
    diesen Bahnschritten vorhanden. Die Mindesthöhe wird zeitlich geglättet (kein Sprung). Gibt (Aktionen, größte
    Anhebung [m]) zurück."""
    a = np.array(actions, float)
    if not len(obstacles_xy):
        return a, 0.0
    carry = a[:, 7] > 0.5
    floor = np.full(len(a), -np.inf)
    for j, o in enumerate(obstacles_xy):
        d = np.linalg.norm(a[:, :2] - np.asarray(o, float)[None], axis=1)
        r0 = np.where(carry, OBST_CARRY[0], OBST_OPEN[0])
        r1 = np.where(carry, OBST_CARRY[1], OBST_OPEN[1])
        w = 1.0 - _smoothstep((d - r0) / (r1 - r0))
        z = CLEAR_Z + np.where(carry, CARRY_EXTRA_Z, 0.0) + (0.0 if heights is None else float(heights[j]))
        f = np.where(w > 0, GRASP_Z + w * (z - GRASP_Z), -np.inf)
        if windows is not None:
            i0, i1 = windows[j]
            f[: max(int(i0), 0)] = -np.inf
            f[max(int(i1), 0):] = -np.inf
        floor = np.maximum(floor, f)
    # zeitlich glätten: Maximum über ±0,3 s, damit der Arm rechtzeitig steigt und erst danach sinkt
    k = max(1, int(round(0.3 / dt)))
    pad = np.pad(floor, k, mode="edge")
    floor = np.max(np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1), axis=1)
    lift = np.maximum(floor - a[:, 2], 0.0)
    a[:, 2] += lift
    return a, float(lift.max())
