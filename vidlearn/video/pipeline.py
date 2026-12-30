"""Gesamtablauf Video → Roboter-Trajektorie als Bibliotheksfunktion (genutzt von scripts/video_to_trajectory.py und
scripts/evaluate_videos.py).

Zwischenergebnisse werden neben der Ausgabedatei zwischengespeichert:
<name>_hands.npz, <name>_detections.npz, <name>_object.npz, <name>_camera.json
Ergebnis: die Roboterbahn <name>.npz und die Aufgabenbeschreibung <name>_task.json (vidlearn.task.spec.TaskSpec).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.rollout import RolloutResult, run_trajectory
from vidlearn.task.language import save_text
from vidlearn.task.spec import TaskSpec, spec_from_result
from vidlearn.video.camera import BODY_PROMPTS, CameraEstimate, GeometryEstimator, estimate_camera, face_person, geometry_available
from vidlearn.video.detector import (DEFAULT_MODEL, DEFAULT_PROMPT, OpenVocabDetector, detector_available, flat_terms,
                                     normalize_prompt, prompt_groups)  # fmt: skip
from vidlearn.video.hands import HAND_TRACK_VERSION, HandTrack, extract_hand_track, video_info
from vidlearn.video.interaction import grip_from_object, grip_from_states
from vidlearn.video.object_states import (
    FrameDetections,
    apply_hand_choice,
    choose_interacting_hand,
    MAX_OBJECTS,
    combine_objects,
    detect_all,
    enforce_one_hand,
    object_names,
    refine_events,
    track_object_states_shots,
    track_objects,
)
from vidlearn.video.objects import ObjectTrack, find_moved_object, select_object_interactive, track_object
from vidlearn.video.retarget import RetargetConfig, RetargetResult, retarget
from vidlearn.video.storyboard import prompt_from_story, storyboard
from vidlearn.video.shots import camera_groups, detect_shots, merge_same_camera, shot_ranges

# Eine Einstellung wird nur verworfen, wenn MoGe praktisch keine Tischebene findet. Der Ebenenanteil liegt bei gültigen
# Ansichten zwischen ≈ 0,2 (Nahaufnahme mit viel Hand/Arm) und 1,0 und schwankt zwischen Läufen; er dient sonst nur zur
# Rangfolge innerhalb einer Kameragruppe. Früher: ≥ 0,6 und |Rollwinkel| ≤ 45° – das verwarf alle eingeblendeten
# Hochkant-Aufnahmen (MoGe sah die schwarzen Balken) und normale Schräg-/Seitenansichten (T20 komplett).
MIN_PLANE_INLIERS = 0.2
CAMERA_VERSION = 4  # Cache-Schlüssel der Kamerageometrie (2: schwarze Balken abgeschnitten; 3: plausible Ebene; 4: Raumlage aus Tischkanten)

# "version" ändern, wenn sich die Objektverfolgung grundlegend ändert – alte Caches werden dann neu berechnet
CARRIES_VERSION = 16  # Cache-Schlüssel der greifzentrierten Verfolgung (vidlearn/video/carries.py)
REPLAY_CACHE_VERSION = 2  # zusätzlich für <name>_carries_replay.pkl (Verfolgung mit übersprungenen Wiederholungen)
OBJECT_CACHE_VERSION = 18  # 14: Handwahl, Mindestdauern, Hand-Puffer, gleiches Objekt; 15: Ereignisse am Schnitt, eine Hand; 16: Ablegen am Schnitt; 17: Handgröße robust gegen Verkürzung; 18: "steht auf" braucht klare Überlappung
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
    # "greifen" = greifzentriert (Standard seit 01.12.; carries: Tragephasen aus der Hand, SAM 2, gemeinsame
    # Zuordnung – braucht das Extra segment, sonst automatisch der Zustands-Tracker); "zustaende" = Zustands-Tracker
    # (object_states: genannte Objekte, Viterbi)
    tracker: str = "greifen"
    # nie bewegte Objekte (Tasse, Maus, Buch …) am Clipanfang erkennen und als ruhende Würfel in die Szene stellen
    kamerabewegung: bool = True  # Schwenk/Zoom der Kamera herausrechnen (camera_motion.py; nur mit verstehen "netz")
    umzuege: bool = True  # jeden erkannten Gegenstand einzeln verfolgen (movers.py; nur mit Drehbuch): schnelle Serien in Schritte teilen
    bestand: bool = True  # laufende Bestandsaufnahme der Plätze (inventory.py; nur mit Drehbuch): verschmolzene Schritte teilen
    static_objects: bool = False
    # zeitverzögerte Schnitte erkennen (die neue Einstellung wiederholt ein Stück der Handlung) und überspringen
    replays: bool = True
    # Schritte über Schnitte absichern (Standard seit 14.12.): eine am Schnitt offene Tragephase ohne Fortsetzung an einer
    # erkannten Hand wird über das Objekt selbst fortgesetzt (carries.object_continuations), statt am Schnitt abzulegen
    zustandswechsel: bool = True
    # fehlende Schritte aus bleibenden Ortswechseln ergänzen (Standard seit 16.12.): die Objekterkennung sieht ein Objekt erst hier, dann dort
    # ruhen, ohne dass eine Tragephase dazu gefunden wurde (carries.relocations)
    ortswechsel: bool = True
    # Loslassen auch am Öffnen der Hand erkennen (interaction.hand_opening_time): langsames Loslassen bewegt den Handteller
    # kaum, die Finger öffnen sich aber am Objekt
    oeffnen: bool = False  # Option (Nutzer 21.12.), nicht Standard
    # wer entscheidet, wann gegriffen und abgelegt wird: "netz" (Standard seit 24.12.) = das Gremium aus zwei unabhängigen Modellen
    # mit gelernter Auswertung (understand/apply.py), das Objekt je Schritt bestimmt dann step_carries; "regeln" = carries.find_carries
    # (auch der Rückfall, wenn ein Modell fehlt)
    verstehen: str = "netz"
    # Drehbuch (storyboard.py; nur ohne vorgegebene Namen und mit "netz"): erst je gelerntem Schritt den gegriffenen Gegenstand
    # bestimmen, danach Hand und Objekte suchen – statt alle Objekte des Clips auf einmal aufzählen zu lassen
    drehbuch: bool = True
    # wer entscheidet, ob *auf* etwas abgelegt wurde: "netz" = das Video-Modell mit gelernter Auswertung (understand/relation.py; nur mit
    # verstehen "netz"), "regeln" = Kästen im Bild (task/spec.py, auch der Rückfall). Welcher Gegenstand der Bezug ist, sagt immer das Bild
    relation: str = "netz"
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
    vlm: dict | None = None  # Antwort des lokalen Bild-Sprach-Modells (Objekte, Unterlagen, Bezüge), falls vorhanden
    replays: list | None = None  # erkannte Wiederholungen nach Schnitten (replay.py)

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


def load_or_track_object(video: Path, track: HandTrack, out: Path, opts, ranges=None,
                         groups=None, learned: dict | None = None,
                         named: list | None = None) -> tuple[ObjectTrack | None, HandTrack]:  # fmt: skip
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
    if opts.tracker != "zustaende":  # (nur dann im Schlüssel – bestehende Zwischenergebnisse bleiben gültig)
        wanted.update(tracker=opts.tracker, carries_version=CARRIES_VERSION, groups=list(groups) if groups else None)
    if opts.zustandswechsel:  # (nur, wenn eingeschaltet – Zwischenergebnisse ohne bleiben für --no-zustandswechsel gültig)
        wanted.update(zustandswechsel=True)
    if opts.ortswechsel:
        wanted.update(ortswechsel=True)
    if learned is None and uses_net(opts):
        learned = learned_steps(video, track, out, opts, ranges)
    if learned:
        wanted.update(verstehen=learned["model"])
    manual = bool(opts.object_box) or opts.object == "mark"
    # greifzentriert: Objektspur immer aus den (zwischengespeicherten) Tragephasen neu ableiten – billig, und
    # Änderungen an Zuordnung/Handspur wirken ohne neuen SAM-Lauf
    if not manual and cache.exists() and not opts.redetect and opts.tracker != "greifen":
        obj = ObjectTrack.load(cache)
        if _same_range(obj.meta, opts) and len(obj) == len(track) and all(obj.meta.get(k) == v for k, v in wanted.items()):
            print(f"Objektverfolgung aus Cache: {cache} ({obj.meta.get('method')})")
            hc = cache.with_name(f"{out.stem}_hands_carries.npz")
            if obj.meta.get("method") == "Tragephasen" and hc.exists():  # greifzentriert: Hand an der Objektmaske
                h2 = HandTrack.load(hc)
                if len(h2) == len(track):
                    return obj, h2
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
        if opts.tracker == "greifen" and not found:
            from vidlearn.video.carries import track_objects_by_carries
            from vidlearn.video.segment import segmenter_available

            if segmenter_available():
                print("Greifzentrierte Objektverfolgung (Tragephasen aus der Hand, SAM 2) ...")
                ckey = {"version": CARRIES_VERSION, "shots": [list(r) for r in ranges], "n": len(track),
                        "hand_version": HAND_TRACK_VERSION, "prompt": opts.object_prompt, "model": opts.detector_model}
                if opts.zustandswechsel and len(ranges) > 1:  # (wirkt nur an Schnitten; nur dann im Schlüssel –
                    ckey["zustandswechsel"] = 3  # Zwischenspeicher ohne Option bzw. ohne Schnitt bleiben gültig)
                if opts.oeffnen:  # (nur eingeschaltet im Schlüssel – Zwischenspeicher ohne bleiben gültig)
                    ckey["oeffnen"] = 1
                cfile = out.with_name(f"{out.stem}_carries.pkl")
                steps = moved = None
                if learned:  # Schritte und Zeiten vom Gremium statt aus Regeln (eigener Zwischenspeicher)
                    from vidlearn.video.step_carries import STEP_CARRY_VERSION, STORY_CARRY_VERSION

                    cam = None
                    if opts.kamerabewegung:
                        from vidlearn.video import camera_motion

                        cam = camera_motion.load_or_estimate(video, track, ranges, out.with_name(f"{out.stem}_kamerabewegung.npz"),
                                                             opts.redetect)  # fmt: skip
                        if cam.any():
                            print("  Kamera bewegt sich (bis " + ", ".join(f"{s:.0%}" for s, m in zip(cam.shift, cam.moving) if m)
                                  + " der Bildbreite) – wird herausgerechnet")
                            dets.cam = cam
                    if opts.umzuege and named is not None:  # jeder Gegenstand einzeln: schnell nacheinander umgestellt = mehrere Schritte
                        from vidlearn.video import movers

                        parts, owner = movers.refine_steps(learned["steps"], movers.moves(dets, ranges, width))
                        if any("umzug" in s for s in parts):
                            print("  Mehrere Gegenstände schnell nacheinander umgestellt: " + ", ".join(
                                f"{s['t_grasp']:.1f}-{s['t_release']:.1f} s" for s in parts if "umzug" in s))
                            named = [s["umzug"].group if "umzug" in s else named[k] for s, k in zip(parts, owner)]
                            learned = {**learned, "steps": parts}
                    if opts.bestand and named is not None:  # zwei neue Gegenstände nach einem Schritt = zwei Schritte
                        from vidlearn.video.inventory import split_steps

                        parts, owner = split_steps(learned["steps"], dets, ranges, width)
                        if len(parts) > len(learned["steps"]):
                            print("  Mehrere Gegenstände in einem Schritt dazugekommen – geteilt: " + ", ".join(
                                f"{s['t_grasp']:.1f}-{s['t_release']:.1f} s" for s in parts if s.get("geteilt")))
                            learned, named = {**learned, "steps": parts}, [named[k] for k in owner]
                    steps = [(s["t_grasp"], s["t_release"]) for s in learned["steps"]]
                    moved = [s.get("umzug") for s in learned["steps"]]
                    ckey = {k: v for k, v in ckey.items() if k not in ("zustandswechsel", "oeffnen")}
                    ckey.update(schritte=[[round(x, 3) for x in s] for s in steps], schritt_version=STEP_CARRY_VERSION)
                    if named is not None:
                        ckey["drehbuch"] = [STORY_CARRY_VERSION, named]
                    if any(m is not None for m in moved):  # (nur dann im Schlüssel – alle anderen Clips bleiben gleich)
                        ckey["umzuege"] = [movers.VERSION, [m is not None for m in moved]]
                    if dets.cam is not None:  # (nur dann im Schlüssel – mit stehender Kamera ändert sich nichts)
                        ckey["kamera"] = camera_motion.VERSION
                    cfile = out.with_name(f"{out.stem}_carries_netz.pkl")
                if opts.redetect:
                    from vidlearn.video.carries import mask_cache_path

                    for f in (cfile, cfile.with_name(f"{cfile.stem}_ortswechsel.pkl"), mask_cache_path(cfile)):
                        f.unlink(missing_ok=True)
                # mit Wiederholungserkennung entfallen wiederholte Ablagen erst, wenn keine Wiederholung gefunden wird –
                # detect_replays braucht das doppelte Ereignis als Beleg (TT2)
                defer = opts.zustandswechsel and opts.replays
                obj, hand2, choice2, carries = track_objects_by_carries(video, dets, hand_track, ranges, groups,
                                                                        cache=cfile, key=ckey,
                                                                        by_object=opts.zustandswechsel,
                                                                        drop_repeats=opts.zustandswechsel and not defer,
                                                                        relocate=opts.ortswechsel, opening=opts.oeffnen,
                                                                        steps=steps, named=named if learned else None, moved=moved)  # fmt: skip
                replay_info = None
                if obj is not None and opts.replays:
                    # zeitverzögerte Schnitte: wiederholt die neue Einstellung ein Stück der Handlung, wird sie dort
                    # geteilt, die Wiederholung übersprungen und erneut verfolgt (eigener Zwischenspeicher)
                    from vidlearn.video.replay import detect_replays, split_for_replays

                    assign = [int(c_["object"]) for c_ in obj.meta.get("carries", [])]
                    reps = detect_replays(hand2, ranges, carries, assign) if len(assign) == len(carries) else []
                    if reps:
                        r2, g2, skip2 = split_for_replays(ranges, groups, track.t, reps)
                        if dets.cam is not None:
                            dets.cam = dets.cam.split(r2)
                        ckey2 = {**ckey, "shots": [list(r) for r in r2], "ignore": sorted(skip2),
                                 "replay_version": REPLAY_CACHE_VERSION}
                        cfile2 = cfile.with_name(f"{cfile.stem}_replay.pkl")
                        if opts.redetect:
                            for f in (cfile2, cfile2.with_name(f"{cfile2.stem}_ortswechsel.pkl")):
                                f.unlink(missing_ok=True)
                        obj_r, hand_r, choice_r, _ = track_objects_by_carries(video, dets, hand_track, r2, g2, cache=cfile2,
                                                                              key=ckey2, ignore=skip2,
                                                                              by_object=opts.zustandswechsel,
                                                                              relocate=opts.ortswechsel, opening=opts.oeffnen,
                                                                              steps=steps, named=named if learned else None, moved=moved)  # fmt: skip
                        if obj_r is not None:
                            obj, hand2, choice2 = obj_r, hand_r, choice_r
                            replay_info = {"replays": [{"shot": r.shot, "t_cut": round(r.t_cut, 3), "delay": round(r.delay, 3),
                                                        "motion": round(r.motion, 3), "note": r.note} for r in reps],
                                           "replay_groups": [int(g) for g in g2], "replay_skip": sorted(int(x) for x in skip2),
                                           "shots": [list(map(int, r)) for r in r2]}  # fmt: skip
                    elif defer:  # keine Wiederholung: jetzt wiederholte Ablagen verwerfen (Tragephasen aus dem Zwischenspeicher)
                        obj, hand2, choice2, carries = track_objects_by_carries(video, dets, hand_track, ranges, groups,
                                                                                cache=cfile, key=ckey, by_object=True,
                                                                                drop_repeats=True,
                                                                                relocate=opts.ortswechsel, opening=opts.oeffnen,
                                                                                steps=steps, named=named if learned else None, moved=moved)  # fmt: skip
                if obj is not None:
                    # Wahl relativ zur Rohspur: andere Hand, wenn genau eine der beiden Wahlen getauscht hat
                    final = (["andere" if (a == "andere") != (b == "andere") else "haupt" for a, b in zip(choice, choice2)]
                             if len(choice) == len(choice2) else list(choice2))  # fmt: skip
                    obj.meta.update(wanted, hand_choice=final)
                    if learned:
                        obj.meta["gremium"] = {**learned, "steps": [{**s, "umzug": True} if "umzug" in s else s for s in learned["steps"]]}
                    if replay_info:
                        obj.meta.update(replay_info)
                    obj.save(cache)
                    from vidlearn.video.inventory import in_sight

                    obj.motion = dets.cam  # (für Retargeting und Bildpunkte → Roboter; nicht gespeichert)
                    obj.in_sight = in_sight(dets, obj)  # (nur für die Vorschau, nicht gespeichert)
                    hand2.save(cache.with_name(f"{out.stem}_hands_carries.npz"))  # Hand am Objekt (Retargeting)
                    return obj, hand2
                print("  Keine Tragephase gefunden – Zustands-Tracker.")
            else:
                print("WARNUNG: SAM 2 nicht installiert (python scripts/setup_assets.py) – Zustands-Tracker.")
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


def uses_net(opts) -> bool:
    """Entscheidet das gelernte Verstehen, wann gegriffen und abgelegt wird?"""
    return opts.verstehen == "netz" and opts.tracker == "greifen"


def learned_steps(video: Path, track: HandTrack, out: Path, opts, ranges) -> dict | None:
    """Schritte des Gremiums (understand/apply.py): {"steps": [{"t_grasp", "t_release", "einig", "p"}], "quelle", "model"};
    None, wenn ein Modell fehlt oder es keinen Schritt sieht – dann entscheiden wie bisher die Regeln."""
    from vidlearn.understand import apply

    why = apply.available()
    if why:
        print(f"WARNUNG: gelerntes Verstehen nicht verfügbar ({why}) – die Regeln entscheiden.")
        return None
    r = apply.understand(video, track.t, ranges, out.with_name(f"{out.stem}_blicke.pkl"))
    known = "Netze, die diesen Clip nicht kennen" if r["quelle"] == "ungesehen" else "fertiges Modell"
    print(f"Gremium (Qwen + V-JEPA 2, {known}): {len(r['steps'])} Schritte")
    for n, s in enumerate(r["steps"]):
        print(f"  Schritt {n + 1}: {s['t_grasp']:5.2f} bis {s['t_release']:5.2f} s, {s['einig']} von 2 Agenten einig")
    return r if r["steps"] else None


def learned_relations(video: Path, track: HandTrack, obj: ObjectTrack, out: Path) -> None:
    """Je Schritt entscheidet das Video-Modell, ob *auf* etwas abgelegt wurde: meta["placed_on"] = [[Ablegezeit, ja/nein], …]. Sah die
    Objektverfolgung einen Stapel, das Video-Modell aber keinen, gilt das Video-Modell (in Schrägsicht sieht "dahinter" wie "darauf" aus)."""
    from vidlearn.understand import apply
    from vidlearn.video.carries import stack_levels

    several = obj.meta.get("steps") or []
    steps = [s for s in several or obj.meta.get("carries") or [] if s["t_release"] is not None]  # (ein Gegenstand: nur Tragephasen)
    on = apply.placed_on(video, track.t, out.with_name(f"{out.stem}_blicke.pkl"), [s["t_release"] for s in steps])
    if on is None:
        return
    obj.meta["placed_on"] = [[s["t_release"], o] for s, o in zip(steps, on)]
    for s, o in zip(steps, on):
        if several and not o:
            s["on"] = None
    stack_levels(several)
    if steps:
        print("Ablage laut Video-Modell: " + ", ".join(f"{s['t_release']:.1f} s {'auf etwas' if o else 'frei oder daneben'}" for s, o in zip(steps, on)))


def _track_several(video, dets, hand, size, fps, ranges, max_objects: int = MAX_OBJECTS,
                   min_objects: int = 1) -> ObjectTrack | None:  # fmt: skip
    """Mehrere bewegte Objekte verfolgen, Zeitpunkte verfeinern, zu einer Spur mit Schrittfolge zusammenfassen.
    None, wenn weniger als min_objects bewegte Objekte gefunden werden."""
    results = track_objects(dets, hand, size, fps, ranges, max_objects=max_objects)
    if len(results) < max(1, min_objects):
        return None
    for r in results:
        refine_events(video, r, dets, hand=hand)
    if enforce_one_hand(results):
        print("  Tragephasen überlappten nach der Verfeinerung – schwächer belegtes Objekt verschoben (eine Hand).")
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
    return cam is not None and cam.inlier_ratio >= MIN_PLANE_INLIERS and getattr(cam, "plausible", True)


def load_or_estimate_cameras(video: Path, track: HandTrack, obj, out: Path, opts, ranges, groups=None) -> list[CameraEstimate | None]:
    """Kamerageometrie (Neigung, Rollen, Bildwinkel) je Einstellung automatisch schätzen; Cache <name>_camera.json.
    Einstellungen derselben Kameragruppe erhalten die zuverlässigste Schätzung der Gruppe."""
    cache = out.with_name(f"{out.stem}_camera.json")
    groups = groups or list(range(len(ranges)))
    key = {"object_cache": obj_signature(obj), "shots": [list(r) for r in ranges], "groups": list(groups),
           "version": CAMERA_VERSION}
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
    body = None
    if detector_available():
        body = OpenVocabDetector(model=opts.detector_model)
        body.set_prompts(BODY_PROMPTS)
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
                  f"Rollen {cam.roll_deg:.1f}°, Bildwinkel {cam.fov_deg:.1f}° ({cam.inlier_ratio * 100:.0f} % Ebenenpunkte)"
                  + ("" if cam.plausible else " – UNPLAUSIBEL (Kamera kopfüber/gekippt)"))  # fmt: skip
        cams.append(cam)
    # gleiche Kamera → beste Schätzung der Gruppe für alle ihre Einstellungen; wo die Person sitzt, sagen alle zusammen
    for gid in set(groups):
        members = [i for i, g in enumerate(groups) if g == gid and cams[i] is not None]
        if members:
            best = max(members, key=lambda i: (cams[i].plausible, camera_reliable(cams[i]), cams[i].inlier_ratio))
            cam = face_person(cams[best], video, track, [ranges[i] for i in members], est, body)
            for i in members:
                cams[i] = cam
    cache.write_text(json.dumps({**key, "cameras": [c.to_dict() if c else None for c in cams]}, indent=1), encoding="utf-8")
    return cams


def step_places(track: HandTrack, obj: ObjectTrack | None, steps: list[dict] | None, ranges=None) -> list[dict] | None:
    """Je Tragephase {t, obj, at}: at = (Frame, Box) des Gegenstands kurz vor dem Greifen und kurz nach dem Ablegen (retarget: Lagen aus dem Bild).
    Box None, wenn sie in dieser Einstellung nicht gemessen ist. None ohne Objektverfolgung."""
    if obj is None or obj.state is None:
        return None
    boxes = obj.boxes[:, None] if obj.obj_state is None else obj.obj_boxes
    if obj.obj_state is None or not steps:
        held = np.flatnonzero(np.diff(np.concatenate([[0], (np.asarray(obj.state) == -1).astype(int), [0]])))
        spans = [(0, int(a), int(b)) for a, b in zip(held[::2], held[1::2])]
    else:
        spans = [(int(s["obj"]), int(np.searchsorted(track.t, s["t_grasp"])),
                  len(track) if s.get("t_release") is None else int(np.searchsorted(track.t, s["t_release"])))
                 for s in steps if s.get("t_grasp") is not None]  # fmt: skip
    last = len(track) - 1
    shot = np.zeros(len(track), int)
    for k, (a, b) in enumerate(ranges or []):
        shot[a:b] = k

    def box(i, o):
        b = np.asarray(boxes[i, o], float)
        return b if np.isfinite(b).all() and b[2] > 0 and b[3] > 0 else None

    out = []
    for o, g, e in spans:
        g, before = min(g, last), max(min(g, last) - 1, 0)
        held, after = min(max(e - 1, 0), last), min(e + 1, last)
        out.append({"t": float(track.t[g]), "obj": o, "at": (
            (before, box(before, o)) if shot[before] == shot[g] else (g, None),  # am Schnitt gegriffen: Ort davor aus einer anderen Kamera
            (after if shot[after] == shot[held] else held, box(after, o) if e <= last else None),
        )})  # fmt: skip
    return out or None


def process_track(
    track: HandTrack,
    obj: ObjectTrack | None,
    opts: PipelineOptions,
    ranges=None,
    cameras=None,
    record_camera: str | None = None,
    groups=None,
    extra_skip=None,
) -> PipelineResult:
    """Greifphasen → Retargeting → Bewertung in der Simulation (headless). extra_skip: Einstellungen, die nur eine
    Wiederholung zeigen (replay.py) – überbrückt, der Roboter wartet."""
    skip = set()
    if cameras is not None and ranges is not None and len(ranges) > 1:
        with_hand = [i for i in range(len(ranges)) if track.valid[ranges[i][0] : ranges[i][1]].sum() >= 3]
        bad = [i for i in with_hand if not camera_reliable(cameras[i])]
        if bad and len(bad) == len(with_hand):  # nie alle verwerfen: die beste Schätzung bleibt
            keep = max((i for i in bad if cameras[i] is not None), key=lambda i: cameras[i].inlier_ratio, default=None)
            bad = [i for i in bad if i != keep]
        for i in bad:
            skip.add(i)
            why = "unplausible Tischebene (Kamera kopfüber/gekippt)" if cameras[i] is not None and not cameras[i].plausible                 else "keine Tischebene gefunden"
            print(f"  Einstellung {i + 1}: {why} – wird überbrückt.")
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
    replay_skips = set(extra_skip or ())
    skip |= replay_skips
    res = retarget(track, cfg, closed_override=closed, grip_source=source, camera=camera, shots=ranges, cameras=cameras,
                   groups=groups, skip=skip, steps_info=steps_info, replay_skips=replay_skips,
                   motion=getattr(obj, "motion", None), places=step_places(track, obj, steps_info, ranges))  # fmt: skip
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


PLATFORM_H_DEFAULT = 0.03  # Höhe einer Unterlage, wenn sie sich aus der Handbahn nicht messen lässt [m]
PLATFORM_H_RANGE = (0.01, 0.08)  # plausible gemessene Höhen [m]
PLATFORM_MAX_SHIFT = 0.05  # nur für "auf" aus dem gemessenen Abstand (ON_MAX_OFFSET): liegt der Ablagepunkt weiter neben
# der gemessenen Unterlage, bleibt es bei "neben" [m]; sagt das Bild "auf" (spec._rests_on), zählt das Bild
ON_MAX_OFFSET = 0.0325  # "neben X" näher als die halbe Sim-Mindestentfernung (tasks.NEAR_MIN) an der Mitte von X → "auf X" [m]
STATIC_MAX_SHIFT = 0.05  # nie bewegtes Objekt höchstens so weit verschieben, um Platz für die Finger zu lassen [m]


def _platform(result: PipelineResult, st, release_xy, name: str, notes: list[str], max_shift: float | None = None):
    """Unterlage eines "auf X"-Schritts (X nie bewegt, z. B. eine flache Verpackung) als Quader messen.

    Höhe: Die Hand legt auf X höher ab, als sie vom Tisch greift – die Kontaktkorrektur zieht das Ablegen auf
    Tischhöhe; der Unterschied der Korrekturen beim Greifen und Ablegen ist die Höhe von X (sonst PLATFORM_H_DEFAULT).
    Grundfläche: untere Ecken der Bildbox von X auf dem Tisch, obere auf Höhe h (projiziert wie die Handbahn,
    retarget.image_to_robot). Der Ablagepunkt der Bahn muss auf der Oberseite liegen – die Mitte wird notfalls
    dorthin verschoben. Handbahn und Bildprojektion weichen um bis zu ~15 cm voneinander ab (Maßstab aus der Handgröße);
    das widerlegt ein im Bild gesehenes "auf" nicht (Set B: TT5, TT6, TT8 wurden so fälschlich zu "neben").
    max_shift: größte erlaubte Verschiebung, darüber "neben". Gibt (Mitte xy, Gierwinkel, hx, hy, h), "neben" oder None."""
    from vidlearn.video.retarget import image_to_robot, placed_height

    frame, track = result.retarget.frame, result.track
    box, t_ref = st.goal.get("ref_box"), st.goal.get("ref_t")
    if not frame or box is None or t_ref is None:
        return None
    # (die Ablegehöhe aus der Handbahn ist Rauschen – siehe spec.spec_from_result; Höhe angenommen)
    h, measured = PLATFORM_H_DEFAULT, False
    i = min(int(np.searchsorted(track.t, t_ref)), len(track) - 1)
    x, y, w, hb = box
    pts = [image_to_robot(frame, i, (x, y + hb), 0.0), image_to_robot(frame, i, (x + w, y + hb), 0.0),
           image_to_robot(frame, i, (x, y), h), image_to_robot(frame, i, (x + w, y), h)]  # fmt: skip
    if any(p is None for p in pts):
        return None
    bl, br, tl, tr = (np.asarray(p, float) for p in pts)
    across, depth = br - bl, 0.5 * (tl + tr) - 0.5 * (bl + br)
    yaw = float(np.arctan2(across[1], across[0]))
    hx = float(np.clip(np.linalg.norm(across) / 2, 0.035, 0.2))
    hy = float(np.clip(np.linalg.norm(depth) / 2, 0.035, 0.2))
    center = (bl + br + tl + tr) / 4
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    local = rot.T @ (np.asarray(release_xy, float) - center)
    lim = np.array([hx, hy]) - 0.03  # Objektmitte mindestens 3 cm innerhalb der Kante
    shift = local - np.clip(local, -lim, lim)
    if max_shift is not None and np.linalg.norm(shift) > max_shift:
        notes.append(f"'{name}': Ablagepunkt {np.linalg.norm(shift) * 100:.0f} cm neben der gemessenen Unterlage – "
                     "'auf' unplausibel, als 'neben' behandelt.")  # fmt: skip
        return "neben"
    center = center + rot @ shift
    note = (f"Unterlage '{name}' als Quader {2 * hx * 100:.0f} x {2 * hy * 100:.0f} x {h * 100:.1f} cm "
            + ("(Höhe aus der Handbahn)" if measured else "(Höhe angenommen)"))  # fmt: skip
    if np.linalg.norm(shift) > 0.01:
        note += f", Mitte um {np.linalg.norm(shift) * 100:.0f} cm unter den Ablagepunkt verschoben"
    notes.append(note + ".")
    return center, yaw, hx, hy, h


def add_reference_objects(result: PipelineResult, spec: TaskSpec) -> list[str]:
    """Bezugsobjekte der TaskSpec an ihrer Lage aus dem Video in die nachgestellte Szene stellen:
    - "neben X" (X nie bewegt, z. B. die Maus): X als ruhender Würfel, der Schritt wird zu "near" (Ziel relativ zu X).
      Liegt X näher bzw. ferner als tasks.NEAR_MIN/NEAR_MAX am Ablagepunkt, wird X entlang der Verbindungslinie
      verschoben (Ablagepunkt bleibt, Würfel überlappen nicht).
    - "auf X" (X nie bewegt, z. B. eine flache Verpackung): X als Quader mit gemessenen Maßen (_platform), der Schritt
      wird "on X"; die Bahn legt auf der Oberseite ab (und greift dort wieder, wenn das Objekt später von X genommen
      wird).
    Ändert meta["scene"], meta["task_desc"] und die Bahn. Gibt Hinweise zurück."""
    from vidlearn.sim.tasks import NEAR_MAX, NEAR_MIN, SPEC_COLORS, spec_task_desc

    traj = result.retarget.trajectory
    acts = traj.actions
    placed = [st for st in spec.steps if st.t_release is not None and st.traj_idx and st.traj_idx[1] is not None]

    def is_ref(st, kind):
        return (st.goal_type == kind and st.goal.get("ref") is not None
                and spec.objects[st.goal["ref"]].role == "reference")  # fmt: skip

    near_steps = [st for st in placed if is_ref(st, "next_to") and st.goal.get("ref_xy") is not None]
    on_steps = [st for st in placed if is_ref(st, "on") and st.goal.get("ref_box") is not None]
    by_distance = []  # "auf" nur aus dem gemessenen Abstand, nicht aus dem Bild
    for st in list(near_steps):
        # praktisch auf der Mitte von X abgelegt: nicht daneben, sondern darauf – flache Unterlagen (Teller) sehen in
        # Schrägsicht nicht nach "darauf" aus (TT7: Orange 2 cm neben der Tellermitte). Passt die gemessene Unterlage
        # nicht (_platform), bleibt es bei "neben".
        d = float(np.linalg.norm(acts[st.traj_idx[1], :2] - np.asarray(st.goal["ref_xy"], float)))
        if d < ON_MAX_OFFSET and st.goal.get("ref_box") is not None and not st.goal.get("learned"):
            st.goal["type"] = "on"
            near_steps.remove(st)
            on_steps.append(st)
            by_distance.append(st)
    if not near_steps and not on_steps:
        return []
    meta, scene = traj.meta, dict(traj.meta.get("scene") or {})
    if meta.get("task_desc"):  # Mehrschritt: Schritte der Beschreibung = Schritte mit Ablegen, in Reihenfolge
        desc = meta["task_desc"]
        steps = [dict(x) for x in desc["steps"]]
        cubes = [list(v) for v in scene["cubes"].values()]
        zones = [list(z) for z in scene.get("zones", [])]
        sizes = list(desc.get("sizes") or [None] * len(cubes))
        if len(steps) != len(placed):
            return ["Bezugsobjekte nicht eingesetzt (Schritte passen nicht zur Szene)."]
    elif scene.get("goal") is not None and len(placed) >= 1:  # ein Objekt: Pick-and-Place-Szene umwandeln
        cubes = [list(scene["cubes"]["red"])]
        zones = [list(scene["goal"][:2])]
        sizes = [None]
        steps = [{"obj": 0, "goal": "zone", "ref": 0}]
        placed = placed[-1:]  # (Pick-and-Place-Szene: Ziel = letzter Ablegepunkt)
        near_steps = [st for st in near_steps if st is placed[0]]
        on_steps = [st for st in on_steps if st is placed[0]]
        if not near_steps and not on_steps:
            return []
    else:
        return []
    wanted = near_steps + on_steps
    notes, cube_of_ref, on_platform = [], {}, {}  # on_platform: Schritt k → Höhe der Unterlage
    for k, st in enumerate(placed):
        if st not in wanted:
            continue
        ref = st.goal["ref"]
        name = spec.objects[ref].name
        release = acts[st.traj_idx[1], :2]
        # nur mit *anderen* Objekten vergleichen: Zielscheiben von Schritten, die selbst einen Bezug bekommen, liegen
        # per Definition neben bzw. auf X
        other_zones = [zones[st2["ref"]] for j, st2 in enumerate(steps) if st2["goal"] == "zone" and placed[j] not in wanted]
        if st in on_steps:
            if ref in cube_of_ref:  # schon aufgestellt: als Unterlage ("da") oder als Würfel neben dem Ablagepunkt
                pf = "da" if sizes[cube_of_ref[ref]] is not None else "neben"
            elif len(cubes) >= len(SPEC_COLORS):
                notes.append("Zu viele Objekte für die Szene – Unterlage ausgelassen.")
                continue
            else:
                pf = _platform(result, st, release, name, notes,
                               max_shift=PLATFORM_MAX_SHIFT if st in by_distance else None)  # fmt: skip
            if pf is None:
                notes.append(f"Unterlage '{name}' nicht messbar – Ablage frei.")
                continue
            if pf == "neben" and st.goal.get("ref_xy") is None:
                notes.append(f"Lage von '{name}' nicht bestimmbar – Ablage frei.")
                continue
        if st in on_steps and pf == "neben":  # "auf" unplausibel: weiter wie "neben X" (Lage aus dem Video)
            st.goal["type"] = "next_to"
        elif st in on_steps:
            if pf != "da":
                center, yaw, hx, hy, h = pf
                c, s = np.cos(yaw), np.sin(yaw)
                inside = lambda p: (np.abs(np.array([[c, s], [-s, c]]) @ (np.asarray(p[:2], float) - center))  # noqa: E731
                                    < np.array([hx, hy]) + 0.03).all()  # fmt: skip
                if any(inside(cu) for cu in cubes) or any(inside(z) for z in other_zones):
                    notes.append(f"Unterlage '{name}' läge unter einem anderen Objekt – nicht aufgestellt, Ablage frei.")
                    continue
                cube_of_ref[ref] = len(cubes)
                cubes.append([float(center[0]), float(center[1]), yaw, h / 2])
                sizes.append([hx, hy, h / 2])
                obj = spec.objects[ref]
                obj.xy, obj.half_size, obj.yaw = [round(float(v), 3) for v in center], [round(hx, 3), round(hy, 3), round(h / 2, 3)], round(yaw, 3)
            on_platform[k] = sizes[cube_of_ref[ref]][2] * 2
            steps[k] = {"obj": steps[k]["obj"], "goal": "on", "ref": cube_of_ref[ref]}
            continue
        off = release - np.asarray(st.goal["ref_xy"], float)
        d = float(np.linalg.norm(off))
        if d > NEAR_MAX + 0.01:
            # weiter als die Sim-Aufgabe "neben" erlaubt (großes Bezugsobjekt: Mitte weit von der Kante, TT1-Buch 24 cm):
            # X bleibt an seiner gemessenen Lage stehen, die Ablage wird ein freies Ziel am Ablagepunkt ("neben" bleibt
            # in der TaskSpec) – statt X an den Ablagepunkt heranzurücken
            xy = np.asarray(st.goal["ref_xy"], float)
            if ref not in cube_of_ref and len(cubes) < len(SPEC_COLORS) and not any(
                    np.linalg.norm(np.asarray(cu[:2]) - xy) < REF_CLEARANCE for cu in cubes + zones):  # fmt: skip
                cube_of_ref[ref] = len(cubes)
                cubes.append([float(xy[0]), float(xy[1]), 0.0])
                sizes.append(None)
                notes.append(f"'{name}': {d * 100:.0f} cm vom Ablagepunkt – an seiner Lage aufgestellt, Ablage als freies Ziel.")
            continue
        off = off / max(d, 1e-6) * float(np.clip(d, NEAR_MIN, NEAR_MAX))
        if abs(d - float(np.linalg.norm(off))) > 0.01:
            notes.append(f"'{name}': Abstand {d * 100:.0f} cm auf {np.linalg.norm(off) * 100:.0f} cm "
                         "gesetzt (Würfel-Stellvertreter).")  # fmt: skip
        if ref not in cube_of_ref:
            if len(cubes) >= len(SPEC_COLORS):
                notes.append("Zu viele Objekte für die Szene – Bezugsobjekt ausgelassen.")
                continue
            xy = release - off
            clash = [cu for cu in cubes if np.linalg.norm(np.asarray(cu[:2]) - xy) < REF_CLEARANCE]
            clash += [z for z in other_zones if np.linalg.norm(np.asarray(z[:2]) - xy) < REF_CLEARANCE]
            if clash:  # Stellvertreter würden sich überlappen (oft ein Schein-Bezug): Schritt bleibt freie Ablage
                notes.append(f"Bezugsobjekt '{name}' läge auf einem anderen Objekt – nicht aufgestellt, Ablage frei.")
                continue
            cube_of_ref[ref] = len(cubes)
            cubes.append([float(xy[0]), float(xy[1]), 0.0])
            sizes.append(None)
            notes.append(f"Bezugsobjekt '{name}' als ruhender Würfel bei ({xy[0]:.2f}, {xy[1]:.2f}) m.")
        steps[k] = {"obj": steps[k]["obj"], "goal": "near", "ref": cube_of_ref[ref], "offset": [float(v) for v in off]}
    if not cube_of_ref:
        return notes
    # Zielscheiben neu nummerieren (nur noch für "zone"-Schritte)
    new_zones = []
    for st in steps:
        if st["goal"] == "zone":
            new_zones.append(zones[st["ref"]])
            st["ref"] = len(new_zones) - 1
    meta["task_desc"] = spec_task_desc(len(cubes), steps, sizes)
    meta["task"] = "spec"
    if on_platform:  # Ablegen auf der Unterlage (und späteres Greifen von dort) um ihre Höhe anheben
        idx, off = [], []
        on_top: dict[int, float] = {}  # Objekt → Höhe der Unterlage, auf der es gerade steht
        for k, st in enumerate(placed):
            s_i, e_i = st.traj_idx
            o = steps[k]["obj"]
            if s_i is not None:
                idx.append(int(s_i))
                off.append(on_top.pop(o, 0.0))
            # auf einen Gegenstand, der selbst auf der Unterlage steht: ebenso höher (YT1: Turm auf einer Unterlage)
            h = on_platform.get(k, on_top.get(steps[k]["ref"], 0.0) if steps[k]["goal"] == "on" else 0.0)
            idx.append(int(e_i))
            off.append(h)
            if h > 0:
                on_top[o] = h
        order = np.argsort(idx, kind="stable")
        idx_a, off_a = np.asarray(idx, float)[order], np.asarray(off, float)[order]
        traj.actions[:, 2] += np.interp(np.arange(len(traj.actions)), idx_a, off_a)
    from vidlearn.video.retarget import OBST_OPEN, clear_obstacles

    obstacles = [cubes[i][:2] for r, i in cube_of_ref.items() if sizes[i] is None]
    heights, windows = [0.0] * len(obstacles), [(0, len(traj.actions))] * len(obstacles)
    # Ein Objekt auf einer Unterlage ragt um deren Höhe höher auf, als der Sicherheitsabstand des Retargetings annahm
    # (TT15: der getragene zweite Würfel stieß den ersten vom Schwamm). Hindernis ab dem Moment, in dem die Hand nach
    # dem Ablegen dessen Umgebung verlassen hat, bis sie zum erneuten Greifen (oder Stapeln darauf) zurückkommt
    T = len(traj.actions)
    for k, h in on_platform.items():
        o, e_i = steps[k]["obj"], int(placed[k].traj_idx[1])
        later = [int(placed[j].traj_idx[0]) for j in range(k + 1, len(placed)) if placed[j].traj_idx[0] is not None
                 and (steps[j]["obj"] == o or (steps[j]["goal"] == "on" and steps[j]["ref"] == o))]  # fmt: skip
        end = min(later) if later else T
        xy = traj.actions[e_i, :2].copy()
        far = np.flatnonzero(np.linalg.norm(traj.actions[e_i:end, :2] - xy, axis=1) > OBST_OPEN[1])
        if not len(far):
            continue
        i1 = e_i + int(far[-1]) + 1 if later else T
        obstacles.append(xy)
        heights.append(h)
        windows.append((e_i + int(far[0]), i1))
    if obstacles:
        traj.actions, lift = clear_obstacles(traj.actions, obstacles, traj.dt, heights, windows)
        if lift > 0.005:
            notes.append(f"Bahn über Bezugsobjekten angehoben (max. {lift * 100:.0f} cm).")
    meta["scene"] = {"cubes": {SPEC_COLORS[i]: cu for i, cu in enumerate(cubes)}, "zones": new_zones}
    return notes


def add_static_objects(result: PipelineResult, spec: TaskSpec) -> list[str]:
    """Nie bewegte Objekte der TaskSpec (role "static", am Clipanfang erkannt) als ruhende Würfel an ihrer Lage aus
    dem Video in die Szene stellen (z. B. die zweite Tasse in TT1). Wo gegriffen oder abgelegt wird und an den
    übrigen Würfeln brauchen die Finger Platz (retarget.SCENE_MIN_DIST): Ein Objekt wird dafür höchstens
    STATIC_MAX_SHIFT verschoben, sonst ausgelassen. Die Bahn wird darüber angehoben (clear_obstacles). Ändert
    meta["scene"]/["task_desc"] und die Bahn; gibt Hinweise zurück."""
    from vidlearn.sim.tasks import SPEC_COLORS, spec_task_desc
    from vidlearn.video.retarget import SCENE_MIN_DIST, WS_HI, WS_LO, _keep_clear, clear_obstacles

    statics = [o for o in spec.objects if o.role == "static" and o.xy is not None]
    if not statics:
        return []
    traj = result.retarget.trajectory
    meta, scene, acts = traj.meta, dict(traj.meta.get("scene") or {}), traj.actions
    if meta.get("task_desc"):
        desc = meta["task_desc"]
        steps = [dict(x) for x in desc["steps"]]
        cubes = [list(v) for v in scene["cubes"].values()]
        zones = [list(z) for z in scene.get("zones", [])]
        sizes = list(desc.get("sizes") or [None] * len(cubes))
    elif scene.get("goal") is not None and "red" in scene.get("cubes", {}):  # Pick-and-Place-Szene umwandeln
        cubes, zones, sizes = [list(scene["cubes"]["red"])], [list(scene["goal"][:2])], [None]
        steps = [{"obj": 0, "goal": "zone", "ref": 0}]
    else:
        return []
    grip = acts[:, 7] > 0.5
    events = np.flatnonzero(np.diff(grip.astype(int)) != 0) + 1  # Greifen/Loslassen
    avoid = [np.asarray(c[:2], float) for c in cubes] + [np.asarray(z[:2], float) for z in zones]
    avoid += [acts[i, :2].copy() for i in events]
    notes, placed = [], []
    for o in statics:
        if len(cubes) >= len(SPEC_COLORS):
            notes.append("Zu viele Objekte für die Szene – weitere nie bewegte Objekte ausgelassen.")
            break
        xy = np.asarray(o.xy, float)
        if not ((xy >= WS_LO) & (xy <= WS_HI)).all():
            continue  # außerhalb des Arbeitsraums: für den Roboter ohne Belang
        p = _keep_clear(xy, avoid, SCENE_MIN_DIST)
        if np.linalg.norm(p - xy) > STATIC_MAX_SHIFT:
            notes.append(f"Nie bewegtes Objekt '{o.name}' stünde dort, wo gegriffen oder abgelegt wird – ausgelassen.")
            continue
        cubes.append([float(p[0]), float(p[1]), 0.0])
        sizes.append(None)
        avoid.append(p)
        placed.append(p)
        o.xy = [round(float(v), 3) for v in p]
        notes.append(f"Nie bewegtes Objekt '{o.name}' als ruhender Würfel bei ({p[0]:.2f}, {p[1]:.2f}) m.")
    if not placed:
        return notes
    meta["task_desc"] = spec_task_desc(len(cubes), steps, sizes)
    meta["task"] = "spec"
    meta["scene"] = {"cubes": {SPEC_COLORS[i]: cu for i, cu in enumerate(cubes)}, "zones": zones}
    traj.actions, lift = clear_obstacles(traj.actions, placed, traj.dt)
    if lift > 0.005:
        notes.append(f"Bahn über nie bewegten Objekten angehoben (max. {lift * 100:.0f} cm).")
    return notes


VLM_FRAMES = 6  # Schlüsselbilder für das Bild-Sprach-Modell


def vlm_keyframes(video: Path, track: HandTrack, n: int = VLM_FRAMES) -> list:
    """Schlüsselbilder für das Bild-Sprach-Modell: erstes und letztes Bild (Anfangs-/Endzustand der Szene) und
    dazwischen gleichmäßig Bilder, in denen die Hand zu sehen ist (dort wird hantiert)."""
    from vidlearn.video.objects import _read_frame

    valid = np.flatnonzero(track.valid)
    inner = valid[np.linspace(0, len(valid) - 1, max(n - 2, 1)).astype(int)] if len(valid) else []
    times = [float(track.t[0])] + [float(track.t[i]) for i in inner] + [float(track.t[-1])]
    frames = [f for f in (_read_frame(video, t) for t in times) if f is not None]
    return frames


def vlm_answer(video: Path, track: HandTrack, out: Path, opts: PipelineOptions) -> dict | None:
    """Antwort des lokalen Bild-Sprach-Modells (Qwen3.5, vidlearn/video/vlm.py) zu den Schlüsselbildern: bewegte
    Objekte (für --object-prompt auto), Unterlagen und Bezüge (erweitern den Wortschatz der Kontext-Erkennung).
    Zwischengespeichert in <name>_vlm.json; None ohne Modell (dann wie bisher)."""
    from vidlearn.video.vlm import DEFAULT_VLM, LocalVLM, name_objects, prompt_from_answer, vlm_available

    cache = out.with_name(f"{out.stem}_vlm.json")
    if cache.exists() and not opts.redetect:
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("model") == DEFAULT_VLM:
            return data
    if not vlm_available():
        if opts.object_prompt.strip().lower() == "auto":
            print("WARNUNG: --object-prompt auto, aber kein lokales Bild-Sprach-Modell (pip install -e \".[vlm]\" und "
                  "scripts/setup_assets.py) – Würfel-Standardprompt.")  # fmt: skip
        return None
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    frames = vlm_keyframes(video, track)
    vlm = LocalVLM()
    try:
        ans = name_objects(vlm, frames)
    finally:
        vlm.close()  # Grafikspeicher frei für Objekterkennung und Kamerageometrie
    data = {"model": DEFAULT_VLM, "prompt": prompt_from_answer(ans), **ans}
    cache.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    return data


def tell_story(video: Path, out: Path, opts, steps: list[dict]) -> list[dict] | None:
    """Drehbuch (storyboard.py): Gegenstand je gelerntem Schritt, bevor Hand und Objekte gesucht werden."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    told = storyboard(video, [(s["t_grasp"], s["t_release"]) for s in steps], out.with_name(f"{out.stem}_drehbuch.json"), redo=opts.redetect)
    if told:
        print("Reihenfolge der Gegenstände: " + ", ".join(" ".join(s["names"][0][:2]).strip() if s["names"] else "?" for s in told))
    return told


def run_video(video: Path, out: Path, opts: PipelineOptions, record_camera: str | None = None) -> PipelineResult:
    """Kompletter Ablauf für eine Videodatei: Hand, Schnitte, Objekt, Kamera, Retargeting, Simulation."""
    video, out = Path(video), Path(out)
    opts = replace(opts, object_prompt=normalize_prompt(opts.object_prompt))  # Schreibweisen, Würfel-Prompt
    shots = detect_shots(video, opts.start, opts.end)
    track = load_or_extract(video, out.with_name(f"{out.stem}_hands.npz"), opts, cuts=[s for s, _ in shots[1:]])
    ranges = shot_ranges(shots, track.t)
    groups = camera_groups(video, ranges, track)
    shots_m, groups_m, n_merged = merge_same_camera(shots, groups)
    if n_merged:  # Belichtungssprünge/Schatten innerhalb einer Kamera sind keine Schnitte: Handspur ohne sie neu
        print(f"{n_merged} Schnitt(e) innerhalb derselben Kamera zusammengefasst (Belichtung/Schatten)")
        shots = shots_m
        track = load_or_extract(video, out.with_name(f"{out.stem}_hands.npz"), opts, cuts=[s for s, _ in shots[1:]])
        ranges = shot_ranges(shots, track.t)
        groups = groups_m if len(groups_m) == len(ranges) else camera_groups(video, ranges, track)
    if len(ranges) > 1:
        print(f"{len(ranges)} Einstellungen (Schnitte bei " + ", ".join(f"{track.t[a]:.1f} s" for a, _ in ranges[1:]) + ")")
    vlm = vlm_answer(video, track, out, opts)  # lokales Bild-Sprach-Modell (falls installiert): Objekte, Unterlagen
    learned = named = None
    if opts.object_prompt.strip().lower() == "auto":  # ohne Annotation: das Modell benennt die bewegten Objekte
        from vidlearn.video.vlm import prompt_from_answer

        prompt = prompt_from_answer(vlm) if vlm else None
        if opts.drehbuch and uses_net(opts):  # erst das ganze Video: was wird in welcher Reihenfolge gegriffen?
            learned = learned_steps(video, track, out, opts, ranges)
            told = tell_story(video, out, opts, learned["steps"]) if learned else None
            by_step, owner = prompt_from_story(told, prompt) if told else (None, None)
            prompt, named = (by_step, owner) if by_step else (prompt, None)
        prompt = prompt or DEFAULT_PROMPT
        print(f"Objekte (lokales Bild-Sprach-Modell): {prompt}")
        opts = replace(opts, object_prompt=normalize_prompt(prompt))
    obj = None
    if opts.object != "none" or opts.object_box:
        obj, track = load_or_track_object(video, track, out, opts, ranges, groups, learned, named)
    if obj is not None and opts.relation == "netz" and uses_net(opts):
        learned_relations(video, track, obj, out)
    replay_skip: set[int] = set()
    if obj is not None and obj.meta.get("replays"):  # Einstellungen nach Wiederholungen geteilt (load_or_track_object)
        ranges = [tuple(r) for r in obj.meta["shots"]]
        groups = list(obj.meta["replay_groups"])
        replay_skip = set(obj.meta["replay_skip"])
        for r in obj.meta["replays"]:
            print(f"Wiederholung nach dem Schnitt bei {r['t_cut']:.1f} s erkannt ({r['delay']:.1f} s; {r['note']}) – "
                  "übersprungen, der Roboter wartet")  # fmt: skip
    if len(set(groups)) < len(groups):
        print("Kameragruppen je Einstellung: " + ", ".join(str(g + 1) for g in groups) + " (gleiche Nummer = gleiche Kamera)")
    cameras = load_or_estimate_cameras(video, track, obj, out, opts, ranges, groups) if opts.pitch is None else None
    if record_camera == "auto":
        cam = next((c for c in cameras if c is not None), None) if cameras else None
        pitch = opts.pitch if opts.pitch is not None else (cam.pitch_deg if cam else 30.0)
        record_camera = "overhead" if pitch >= 60 else "front"
    result = process_track(track, obj, opts, ranges, cameras, record_camera, groups, extra_skip=replay_skip)
    result.vlm = vlm
    result.replays = obj.meta.get("replays") if obj is not None else None
    result.spec = make_spec(result, video, out, opts, twins=named is not None)
    notes = add_reference_objects(result, result.spec)  # Bezugsobjekte ("neben X") an ihrer Lage aus dem Video
    if opts.static_objects:  # nie bewegte Objekte mit in die Szene (Option)
        notes += add_static_objects(result, result.spec)
    if notes:
        for n in notes:
            print("  " + n)
        result.sim, result.frames = simulate(result.retarget.trajectory, result.cfg.task, record_camera)
        result.spec.meta["sim_success"] = bool(result.sim.success)
        result.spec.meta.setdefault("notes", []).extend(notes)
        result.spec.save(out.with_name(f"{out.stem}_task.json"))
        print(f"Szene mit Bezugsobjekten: Simulation {'Erfolg' if result.sim.success else 'gescheitert'}")
    save_text(result.spec, out.with_name(f"{out.stem}_schritte.txt"), video.stem)  # dieselben Schritte in Worten
    result.retarget.trajectory.save(out)  # Roboterbahn (Quelle für die Datenmaschine in Phase 3)
    return result


def make_spec(result: PipelineResult, video: Path | None, out: Path | None, opts: PipelineOptions, twins: bool = False) -> TaskSpec:
    """Aufgabenbeschreibung erzeugen (mit Bezugsobjekten, falls Video + Detektor vorhanden) und als
    <name>_task.json speichern."""
    det = None
    if video is not None and result.obj is not None and opts.object not in ("change", "none") and detector_available():
        try:
            det = OpenVocabDetector(model=opts.detector_model)
        except Exception as e:  # Bezugsobjekte sind optional
            print(f"Kontext-Erkennung nicht verfügbar: {e}")
    extra = []  # Unterlagen und Bezüge, die das Bild-Sprach-Modell genannt hat (z. B. "cutting board")
    for e in ((result.vlm or {}).get("supports") or []) + ((result.vlm or {}).get("references") or []):
        extra += [e["name"], *e.get("synonyms", [])[:2]]
    names = tuple(dict.fromkeys(x for g in prompt_groups(opts.object_prompt) for x in g)) if twins else ()
    spec = spec_from_result(result, video, det, opts.object_prompt, context_extra=extra, static=opts.static_objects,
                            twins=names)  # fmt: skip
    if out is not None:
        spec.save(Path(out).with_name(f"{Path(out).stem}_task.json"))
    return spec
