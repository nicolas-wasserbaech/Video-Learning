"""Gesamtablauf Video → Roboter-Trajektorie als Bibliotheksfunktion (genutzt von scripts/video_to_trajectory.py und
scripts/evaluate_videos.py).

Zwischenergebnisse werden neben der Ausgabedatei zwischengespeichert:
<name>_hands.npz, <name>_detections.npz, <name>_object.npz, <name>_camera.json
Ergebnis: die Roboterbahn <name>.npz und die Aufgabenbeschreibung <name>_task.json (vidlearn.task.spec.TaskSpec).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.rollout import RolloutResult, run_trajectory
from vidlearn.task.spec import TaskSpec, spec_from_result
from vidlearn.video.camera import CameraEstimate, GeometryEstimator, estimate_camera, geometry_available
from vidlearn.video.detector import DEFAULT_MODEL, DEFAULT_PROMPT, OpenVocabDetector, detector_available, flat_terms, prompt_groups
from vidlearn.video.hands import HAND_TRACK_VERSION, HandTrack, extract_hand_track, video_info
from vidlearn.video.interaction import grip_from_object, grip_from_states
from vidlearn.video.object_states import (
    FrameDetections,
    apply_hand_choice,
    choose_interacting_hand,
    MAX_OBJECTS,
    combine_objects,
    detect_all,
    object_names,
    refine_events,
    track_object_states_shots,
    track_objects,
)
from vidlearn.video.objects import ObjectTrack, find_moved_object, select_object_interactive, track_object
from vidlearn.video.retarget import RetargetConfig, RetargetResult, retarget
from vidlearn.video.shots import camera_groups, detect_shots, shot_ranges

# Kameraschätzung gilt als unbrauchbar bei wenigen Ebenenpunkten oder starkem Rollen (z. B. Nahaufnahme der Hand
# ohne sichtbaren Tisch) – solche Einstellungen werden ausgelassen und überbrückt.
MIN_PLANE_INLIERS = 0.6
MAX_ROLL_DEG = 45.0

# "version" ändern, wenn sich die Objektverfolgung grundlegend ändert – alte Caches werden dann neu berechnet
OBJECT_CACHE_VERSION = 13
REF_CLEARANCE = 0.07  # Bezugsobjekt (Würfel) nur aufstellen, wenn es so weit von anderen Würfeln/Zielscheiben entfernt ist


@dataclass
class PipelineOptions:
    # Handerkennung / Ausschnitt
    hand: str = "auto"
    start: float = 0.0
    end: float | None = None
    stride: int = 1
    redetect: bool = False
    # Objekt
    object: str = "auto"  # auto | prompt | change | mark | none
    object_prompt: str = DEFAULT_PROMPT  # mehrere Objekte mit "/" trennen, Umschreibungen mit ","
    max_objects: str = "auto"  # "auto" = mehrere bewegte Objekte auch bei einem Prompt suchen, "1" = genau eins, "N"
    detector_model: str = DEFAULT_MODEL
    object_box: str | None = None
    object_time: float | None = None
    # Kamera & Retargeting (pitch/fov None = automatisch schätzen)
    task: str = "pick_place"
    pitch: float | None = None
    fov: float | None = None
    mirror: bool = False
    orientation: str = "fixed"
    scale: float = 1.0
    fit_workspace: bool = True
    time_scale: float = 1.0
    grip_threshold_cm: float | None = None
    grip_pause: float = 0.4
    contact_fix: bool = True


@dataclass
class PipelineResult:
    track: HandTrack
    obj: ObjectTrack | None
    ranges: list | None
    cameras: list | None
    cfg: RetargetConfig
    groups: list | None = None
    skip: set | None = None
    retarget: RetargetResult = None
    sim: RolloutResult = None
    frames: list | None = field(default=None, repr=False)  # Simulationsbilder (falls record_camera gesetzt)
    spec: TaskSpec | None = None  # Aufgabenbeschreibung (was im Video passiert)

    @property
    def t_grasp(self) -> float | None:
        return self.retarget.report["t_grasp"]

    @property
    def t_release(self) -> float | None:
        return self.retarget.report["t_release"]


def _same_range(meta: dict, opts) -> bool:
    return meta.get("start") == opts.start and meta.get("end") == opts.end and meta.get("stride") == opts.stride


def load_or_extract(video: Path, cache: Path, opts, cuts: list[float] = ()) -> HandTrack:
    """Handerkennung (beide Hände; Neuanfang an Schnitten), zwischengespeichert."""
    cuts = [round(float(c), 3) for c in cuts]
    if cache.exists() and not opts.redetect:
        track = HandTrack.load(cache)
        m = track.meta
        same_src = Path(m.get("source", "")).resolve() == Path(video).resolve()
        same_cuts = [round(float(c), 3) for c in m.get("cuts", [])] == cuts
        if same_src and _same_range(m, opts) and m.get("hand") == opts.hand and same_cuts and m.get("version") == HAND_TRACK_VERSION:
            print(f"Handerkennung aus Cache: {cache}")
            return track
    print(f"Handerkennung in {video} ...")
    track = extract_hand_track(video, hand=opts.hand, start=opts.start, end=opts.end, stride=opts.stride, cuts=cuts)
    track.save(cache)
    return track


def make_detector(opts):
    """YOLOE-Detektor mit den Prompts aus object_prompt, oder None (nicht installiert / nicht gewünscht)."""
    if opts.object in ("change", "none") or not detector_available():
        if opts.object == "prompt":
            raise SystemExit("--object prompt braucht Ultralytics: powershell -ExecutionPolicy Bypass -File setup.ps1")
        return None
    det = OpenVocabDetector(model=opts.detector_model)
    det.groups = prompt_groups(opts.object_prompt)
    det.set_prompts(flat_terms(det.groups))
    objs = " | ".join(", ".join(g) for g in det.groups)
    print(f"Objekterkennung: {opts.detector_model} auf {det.device}, " + (f"{len(det.groups)} Objekte: {objs}" if len(det.groups) > 1 else f"Prompt {det.prompts}"))
    return det


def load_or_detect(video: Path, det, cache: Path, opts) -> FrameDetections:
    """Objekterkennung auf allen Frames (zwischengespeichert; neu bei anderem Prompt/Modell/Ausschnitt)."""
    if cache.exists() and not opts.redetect:
        dets = FrameDetections.load(cache)
        m = dets.meta
        if _same_range(m, opts) and m.get("prompts") == det.prompts and m.get("model") == det.model_name:
            print(f"Objekterkennung aus Cache: {cache}")
            dets.meta["groups"] = [list(g) for g in det.groups]  # Gruppierung ändert die Erkennung nicht
            return dets
    print("Objekterkennung auf allen Frames ...")
    dets = detect_all(video, det, start=opts.start, end=opts.end, stride=opts.stride)
    dets.save(cache)
    return dets


def load_or_track_object(video: Path, track: HandTrack, out: Path, opts, ranges=None) -> tuple[ObjectTrack | None, HandTrack]:
    """Objekt bestimmen und verfolgen; Ergebnis zwischenspeichern. Gibt (Objektspur, Handspur) zurück – die
    Handspur ggf. mit der Hand, die mit dem Objekt hantiert (pro Einstellung gewählt).

    Mit Detektor: Erkennung auf allen Frames → hantierende Hand wählen → Zustandsfolge (ruht / in der Hand) per
    Viterbi mit physikalischen Regeln → Zeitpunkte lokal verfeinern. Nennt der Prompt mehrere Objekte ("a / b"),
    werden die bewegten Objekte nacheinander bestimmt (object_states.track_objects) und zu einer Spur mit
    Schrittfolge zusammengefasst. Bei nur einem Prompt (z. B. zwei gleichartige Würfel) wird ebenso gesucht
    (opts.max_objects "auto"), übernommen aber nur, wenn mindestens zwei Objekte bewegt werden – sonst der
    bewährte Ein-Objekt-Pfad. Ohne Detektor / ohne Treffer: Veränderungserkennung + CSRT."""
    ranges = ranges or [(0, len(track))]
    cache = out.with_name(f"{out.stem}_object.npz")
    wanted = {"object": opts.object, "prompt": opts.object_prompt, "model": opts.detector_model,
              "max_objects": str(opts.max_objects),
              "version": OBJECT_CACHE_VERSION, "shots": [list(r) for r in (ranges or [(0, len(track))])]}  # fmt: skip
    manual = bool(opts.object_box) or opts.object == "mark"
    if not manual and cache.exists() and not opts.redetect:
        obj = ObjectTrack.load(cache)
        if _same_range(obj.meta, opts) and len(obj) == len(track) and all(obj.meta.get(k) == v for k, v in wanted.items()):
            print(f"Objektverfolgung aus Cache: {cache} ({obj.meta.get('method')})")
            return obj, apply_hand_choice(track, ranges, obj.meta.get("hand_choice", []))

    det = make_detector(opts)
    t_ref = opts.object_time if opts.object_time is not None else opts.start
    found, method = None, None
    if opts.object_box:
        found, method = (tuple(float(v) for v in opts.object_box.split(",")), t_ref), "vorgegeben"
    elif opts.object == "mark":
        found, method = select_object_interactive(video, t_ref), "markiert"
        if found is None:
            print("Keine Markierung – Objektverfolgung übersprungen.")
            return None, track

    if det is not None:
        dets = load_or_detect(video, det, out.with_name(f"{out.stem}_detections.npz"), opts)
        width, height, fps, _ = video_info(video)
        hand_track, choice = choose_interacting_hand(track, dets, ranges)
        if "andere" in choice:
            print("Hantierende Hand je Einstellung: " + ", ".join(choice))
        n_max = MAX_OBJECTS if str(opts.max_objects) == "auto" else int(opts.max_objects)
        if (len(det.groups) > 1 or n_max > 1) and not found:
            # ein Prompt für alle Objekte: nur übernehmen, wenn wirklich mehrere bewegt werden
            obj = _track_several(video, dets, hand_track, (width, height), fps, ranges, max(n_max, len(det.groups)),
                                 min_objects=1 if len(det.groups) > 1 else 2)  # fmt: skip
            if obj is not None:
                obj.meta.update(wanted, method="Zustände, mehrere Objekte", hand_choice=choice)
                obj.save(cache)
                return obj, hand_track
            if len(det.groups) > 1:
                print("  Keine bewegten Objekte gefunden – versuche ein einzelnes Objekt.")
        res = track_object_states_shots(dets, hand_track, (width, height), fps, ranges,
                                        start_box=found[0] if found else None)  # fmt: skip
        if res is not None:
            refine_events(video, res, dets, hand=hand_track)
            obj = res.track
            obj.meta.update(wanted, method="Zustände" + (f", {method}" if method else ""), hand_choice=choice)
            p0 = res.places[res.start_place]
            print(f"Objekt: Startort {[round(v) for v in p0.box]}, {len(res.places)} Orte erkannt")
            for kind, te, k in res.events:
                where = f"(Ort {[round(v) for v in res.places[k].center]})" if k >= 0 else ""
                print(f"  {kind:9s} bei {te:5.2f} s  {where}")
            obj.save(cache)
            return obj, hand_track
        print("  Kein greifbares Objekt in Handnähe erkannt – Rückfall auf Veränderungserkennung.")

    if found is None and opts.object in ("auto", "change"):
        print("Suche das bewegte Objekt über Veränderungserkennung ...")
        res = find_moved_object(video, track)
        if res is not None:
            found, method = res[:2], "change"
    if found is None:
        print("Kein Objekt gefunden – mit --object mark von Hand markieren oder --object-prompt anpassen.")
        return None, track
    box, t_init = found
    print(f"Objekt ({method}): Box {[round(v) for v in box]} bei t = {t_init:.2f} s")
    obj = track_object(video, box, t_init, start=opts.start, end=opts.end, stride=opts.stride)
    obj.meta.update(wanted, method=method)
    obj.save(cache)
    return obj, track


def _track_several(video, dets, hand, size, fps, ranges, max_objects: int = MAX_OBJECTS,
                   min_objects: int = 1) -> ObjectTrack | None:  # fmt: skip
    """Mehrere bewegte Objekte verfolgen, Zeitpunkte verfeinern, zu einer Spur mit Schrittfolge zusammenfassen.
    None, wenn weniger als min_objects bewegte Objekte gefunden werden."""
    results = track_objects(dets, hand, size, fps, ranges, max_objects=max_objects)
    if len(results) < max(1, min_objects):
        return None
    for r in results:
        refine_events(video, r, dets, hand=hand)
    groups = object_names(results, dets)
    obj = combine_objects(results, groups, dets.meta.get("groups") or [dets.meta.get("prompts", [])])
    names = [o["name"] for o in obj.meta["objects"]]
    print(f"Objekte: {len(results)} bewegt – " + ", ".join(names))
    for k, st in enumerate(obj.meta["steps"]):
        where = "frei" if st["on"] is None else ("auf unverfolgtem Objekt" if st["on"] < 0 else f"auf '{names[st['on']]}'")
        tg = f"{st['t_grasp']:5.2f}" if st["t_grasp"] is not None else "  ?  "
        tr = f"{st['t_release']:5.2f}" if st["t_release"] is not None else "  ?  "
        print(f"  Schritt {k + 1}: '{names[st['obj']]}' greifen {tg} s, ablegen {tr} s ({where})")
    return obj


def obj_signature(obj) -> list | None:
    """Kennung der Objektverfolgung, von der die Kameraschätzung abhängt (Ruhezeiten/Boxen)."""
    if obj is None:
        return None
    return [len(obj), round(float(obj.t[0]), 3), round(float(obj.t[-1]), 3), str(obj.meta.get("method")),
            [round(float(v), 1) for v in obj.boxes[0]]]  # fmt: skip


def camera_reliable(cam) -> bool:
    return cam is not None and cam.inlier_ratio >= MIN_PLANE_INLIERS and abs(cam.roll_deg) <= MAX_ROLL_DEG


def load_or_estimate_cameras(video: Path, track: HandTrack, obj, out: Path, opts, ranges, groups=None) -> list[CameraEstimate | None]:
    """Kamerageometrie (Neigung, Rollen, Bildwinkel) je Einstellung automatisch schätzen; Cache <name>_camera.json.
    Einstellungen derselben Kameragruppe erhalten die zuverlässigste Schätzung der Gruppe."""
    cache = out.with_name(f"{out.stem}_camera.json")
    groups = groups or list(range(len(ranges)))
    key = {"object_cache": obj_signature(obj), "shots": [list(r) for r in ranges], "groups": list(groups)}
    if cache.exists() and not opts.redetect:
        data = json.loads(cache.read_text(encoding="utf-8"))
        if all(data.get(k) == v for k, v in key.items()):
            print(f"Kamerageometrie aus Cache: {cache}")
            return [CameraEstimate(**c) if c else None for c in data["cameras"]]
    if not geometry_available():
        print("WARNUNG: Kamerageometrie-Schätzung nicht installiert (MoGe) – Neigung 30° angenommen, mit --pitch angeben.")
        return [None] * len(ranges)
    print(f"Schätze Kamerageometrie (MoGe-2) für {len(ranges)} Einstellung(en) ...")
    est = GeometryEstimator()
    cams = []
    for i, r in enumerate(ranges):
        if track.valid[r[0] : r[1]].sum() < 3:  # z. B. schwarzer Vorspann, Zwischenschnitt ohne Hand
            print(f"  Einstellung {i + 1} ({track.t[r[0]]:.1f}–{track.t[r[1] - 1]:.1f} s): keine Hand – übersprungen")
            cams.append(None)
            continue
        cam = estimate_camera(video, track, obj, est, frame_range=r)
        if cam is None:
            print(f"  Einstellung {i + 1}: keine geeigneten Bilder – Neigung 30° angenommen (mit --pitch angeben).")
        else:
            print(f"  Einstellung {i + 1} ({track.t[r[0]]:.1f}–{track.t[r[1] - 1]:.1f} s): Neigung {cam.pitch_deg:.1f}°, "
                  f"Rollen {cam.roll_deg:.1f}°, Bildwinkel {cam.fov_deg:.1f}° ({cam.inlier_ratio * 100:.0f} % Ebenenpunkte)")  # fmt: skip
        cams.append(cam)
    # gleiche Kamera → beste Schätzung der Gruppe für alle Einstellungen der Gruppe
    for gid in set(groups):
        members = [i for i, g in enumerate(groups) if g == gid and cams[i] is not None]
        if len(members) > 1:
            best = max(members, key=lambda i: (camera_reliable(cams[i]), cams[i].inlier_ratio))
            for i in members:
                cams[i] = cams[best]
    cache.write_text(json.dumps({**key, "cameras": [c.to_dict() if c else None for c in cams]}, indent=1), encoding="utf-8")
    return cams


def process_track(
    track: HandTrack,
    obj: ObjectTrack | None,
    opts: PipelineOptions,
    ranges=None,
    cameras=None,
    record_camera: str | None = None,
    groups=None,
) -> PipelineResult:
    """Greifphasen → Retargeting → Bewertung in der Simulation (headless)."""
    skip = set()
    if cameras is not None and ranges is not None and len(ranges) > 1:
        for i, c in enumerate(cameras):
            if not camera_reliable(c) and track.valid[ranges[i][0] : ranges[i][1]].sum() >= 3:
                skip.add(i)
                print(f"  Einstellung {i + 1}: Kamerageometrie unbrauchbar – wird überbrückt.")
    usable = [c for i, c in enumerate(cameras or []) if c is not None and i not in skip]
    camera = usable[0] if usable else None
    closed, source = None, "Daumen-Zeigefinger-Abstand"
    if obj is not None:
        grip = grip_from_states(obj) if obj.state is not None else grip_from_object(track, obj)
        if grip.segments:
            closed, source = grip.closed, f"Objektbewegung ({obj.meta.get('method', '?')})"
            print("Objekt getragen: " + ", ".join(f"{a:.1f}-{b:.1f} s" for a, b, _ in grip.segments))
        else:
            print("Objekt verfolgt, aber keine Tragebewegung erkannt – Greifen über Daumen-Zeigefinger-Abstand.")
    cfg = RetargetConfig(
        task=opts.task, fov_deg=opts.fov or (camera.fov_deg if camera else 66.0),
        pitch_deg=opts.pitch if opts.pitch is not None else (camera.pitch_deg if camera else 30.0),
        mirror=opts.mirror, orientation=opts.orientation, scale=opts.scale, fit_workspace=opts.fit_workspace,
        time_scale=opts.time_scale, grip_threshold=opts.grip_threshold_cm / 100 if opts.grip_threshold_cm else None,
        grip_pause=opts.grip_pause, contact_fix=opts.contact_fix,
    )  # fmt: skip
    steps_info = obj.meta.get("steps") if obj is not None and obj.obj_state is not None else None
    res = retarget(track, cfg, closed_override=closed, grip_source=source, camera=camera, shots=ranges, cameras=cameras,
                   groups=groups, skip=skip, steps_info=steps_info)  # fmt: skip
    sim, frames = simulate(res.trajectory, cfg.task, record_camera)
    return PipelineResult(track, obj, ranges, cameras, cfg, groups, skip, res, sim, frames)


def simulate(traj, task: str = "pick_place", record_camera: str | None = None):
    """Bahn in der nachgestellten Szene abspielen (meta["scene"], ggf. Mehrschritt-Aufgabe meta["task_desc"])."""
    env = TabletopEnv(task=traj.meta.get("task_desc") or task, render_mode=None, max_steps=None)
    env.reset(seed=0, options=traj.meta.get("scene"))
    frames: list | None = [] if record_camera else None
    sim = run_trajectory(env, traj, hold_s=1.0, record=frames, record_camera=record_camera or "front")
    env.close()
    return sim, frames


def add_reference_objects(result: PipelineResult, spec: TaskSpec) -> list[str]:
    """Bezugsobjekte der TaskSpec ("neben X", nie bewegt – z. B. die Maus) an ihrer Lage aus dem Video als ruhende
    Würfel in die nachgestellte Szene stellen; der Schritt wird zu "near" (Ziel relativ zu X). Ändert meta["scene"]
    und meta["task_desc"] der Bahn. Liegt X näher bzw. ferner als tasks.NEAR_MIN/NEAR_MAX am Ablagepunkt, wird X
    entlang der Verbindungslinie verschoben (Ablagepunkt bleibt, Würfel überlappen nicht). Gibt Hinweise zurück."""
    from vidlearn.sim.tasks import NEAR_MAX, NEAR_MIN, SPEC_COLORS, spec_task_desc

    traj = result.retarget.trajectory
    acts = traj.actions
    placed = [st for st in spec.steps if st.t_release is not None and st.traj_idx and st.traj_idx[1] is not None]
    wanted = [st for st in placed if st.goal_type == "next_to" and st.goal.get("ref_xy") is not None
              and spec.objects[st.goal["ref"]].role == "reference"]  # fmt: skip
    if not wanted:
        return []
    meta, scene = traj.meta, dict(traj.meta.get("scene") or {})
    if meta.get("task_desc"):  # Mehrschritt: Schritte der Beschreibung = Schritte mit Ablegen, in Reihenfolge
        desc = meta["task_desc"]
        steps = [dict(x) for x in desc["steps"]]
        cubes = [list(v) for v in scene["cubes"].values()]
        zones = [list(z) for z in scene.get("zones", [])]
        if len(steps) != len(placed):
            return ["Bezugsobjekte nicht eingesetzt (Schritte passen nicht zur Szene)."]
    elif scene.get("goal") is not None and len(placed) >= 1:  # ein Objekt: Pick-and-Place-Szene umwandeln
        cubes = [list(scene["cubes"]["red"])]
        zones = [list(scene["goal"][:2])]
        steps = [{"obj": 0, "goal": "zone", "ref": 0}]
        placed = placed[-1:]  # (Pick-and-Place-Szene: Ziel = letzter Ablegepunkt)
        wanted = [st for st in wanted if st is placed[0]]
        if not wanted:
            return []
    else:
        return []
    notes, cube_of_ref = [], {}
    for k, st in enumerate(placed):
        if st not in wanted:
            continue
        ref = st.goal["ref"]
        release = acts[st.traj_idx[1], :2]
        off = release - np.asarray(st.goal["ref_xy"], float)
        d = float(np.linalg.norm(off))
        off = off / max(d, 1e-6) * float(np.clip(d, NEAR_MIN, NEAR_MAX))
        if abs(d - float(np.linalg.norm(off))) > 0.01:
            notes.append(f"'{spec.objects[ref].name}': Abstand {d * 100:.0f} cm auf {np.linalg.norm(off) * 100:.0f} cm "
                         "gesetzt (Würfel-Stellvertreter).")  # fmt: skip
        if ref not in cube_of_ref:
            if len(cubes) >= len(SPEC_COLORS):
                notes.append("Zu viele Objekte für die Szene – Bezugsobjekt ausgelassen.")
                continue
            xy = release - off
            # nur mit *anderen* Objekten vergleichen: Zielscheiben von Schritten, die selbst zu "neben X" werden,
            # liegen per Definition neben X
            other_zones = [zones[st2["ref"]] for j, st2 in enumerate(steps)
                           if st2["goal"] == "zone" and placed[j] not in wanted]  # fmt: skip
            clash = [c for c in cubes if np.linalg.norm(np.asarray(c[:2]) - xy) < REF_CLEARANCE]
            clash += [z for z in other_zones if np.linalg.norm(np.asarray(z[:2]) - xy) < REF_CLEARANCE]
            if clash:  # Stellvertreter würden sich überlappen (oft ein Schein-Bezug): Schritt bleibt freie Ablage
                notes.append(f"Bezugsobjekt '{spec.objects[ref].name}' läge auf einem anderen Objekt – nicht aufgestellt, "
                             "Ablage frei.")  # fmt: skip
                continue
            cube_of_ref[ref] = len(cubes)
            cubes.append([float(xy[0]), float(xy[1]), 0.0])
            notes.append(f"Bezugsobjekt '{spec.objects[ref].name}' als ruhender Würfel bei "
                         f"({xy[0]:.2f}, {xy[1]:.2f}) m.")  # fmt: skip
        steps[k] = {"obj": steps[k]["obj"], "goal": "near", "ref": cube_of_ref[ref], "offset": [float(v) for v in off]}
    # Zielscheiben neu nummerieren (nur noch für "zone"-Schritte)
    new_zones = []
    for st in steps:
        if st["goal"] == "zone":
            new_zones.append(zones[st["ref"]])
            st["ref"] = len(new_zones) - 1
    meta["task_desc"] = spec_task_desc(len(cubes), steps)
    meta["task"] = "spec"
    from vidlearn.video.retarget import clear_obstacles

    obstacles = [cubes[i][:2] for i in cube_of_ref.values()]
    traj.actions, lift = clear_obstacles(traj.actions, obstacles, traj.dt)
    if lift > 0.005:
        notes.append(f"Bahn über Bezugsobjekten angehoben (max. {lift * 100:.0f} cm).")
    meta["scene"] = {"cubes": {SPEC_COLORS[i]: c for i, c in enumerate(cubes)}, "zones": new_zones}
    return notes


def run_video(video: Path, out: Path, opts: PipelineOptions, record_camera: str | None = None) -> PipelineResult:
    """Kompletter Ablauf für eine Videodatei: Hand, Schnitte, Objekt, Kamera, Retargeting, Simulation."""
    video, out = Path(video), Path(out)
    shots = detect_shots(video, opts.start, opts.end)
    track = load_or_extract(video, out.with_name(f"{out.stem}_hands.npz"), opts, cuts=[s for s, _ in shots[1:]])
    ranges = shot_ranges(shots, track.t)
    if len(ranges) > 1:
        print(f"{len(ranges)} Einstellungen (Schnitte bei " + ", ".join(f"{track.t[a]:.1f} s" for a, _ in ranges[1:]) + ")")
    obj = None
    if opts.object != "none" or opts.object_box:
        obj, track = load_or_track_object(video, track, out, opts, ranges)
    groups = camera_groups(video, ranges, track)
    if len(set(groups)) < len(groups):
        print("Kameragruppen je Einstellung: " + ", ".join(str(g + 1) for g in groups) + " (gleiche Nummer = gleiche Kamera)")
    cameras = load_or_estimate_cameras(video, track, obj, out, opts, ranges, groups) if opts.pitch is None else None
    if record_camera == "auto":
        cam = next((c for c in cameras if c is not None), None) if cameras else None
        pitch = opts.pitch if opts.pitch is not None else (cam.pitch_deg if cam else 30.0)
        record_camera = "overhead" if pitch >= 60 else "front"
    result = process_track(track, obj, opts, ranges, cameras, record_camera, groups)
    result.spec = make_spec(result, video, out, opts)
    notes = add_reference_objects(result, result.spec)  # Bezugsobjekte ("neben X") an ihrer Lage aus dem Video
    if notes:
        for n in notes:
            print("  " + n)
        result.sim, result.frames = simulate(result.retarget.trajectory, result.cfg.task, record_camera)
        result.spec.meta["sim_success"] = bool(result.sim.success)
        result.spec.meta.setdefault("notes", []).extend(notes)
        result.spec.save(out.with_name(f"{out.stem}_task.json"))
        print(f"Szene mit Bezugsobjekten: Simulation {'Erfolg' if result.sim.success else 'gescheitert'}")
    result.retarget.trajectory.save(out)  # Roboterbahn (Quelle für die Datenmaschine in Phase 3)
    return result


def make_spec(result: PipelineResult, video: Path | None, out: Path | None, opts: PipelineOptions) -> TaskSpec:
    """Aufgabenbeschreibung erzeugen (mit Bezugsobjekten, falls Video + Detektor vorhanden) und als
    <name>_task.json speichern."""
    det = None
    if video is not None and result.obj is not None and opts.object not in ("change", "none") and detector_available():
        try:
            det = OpenVocabDetector(model=opts.detector_model)
        except Exception as e:  # Bezugsobjekte sind optional
            print(f"Kontext-Erkennung nicht verfügbar: {e}")
    spec = spec_from_result(result, video, det, opts.object_prompt)
    if out is not None:
        spec.save(Path(out).with_name(f"{Path(out).stem}_task.json"))
    return spec
