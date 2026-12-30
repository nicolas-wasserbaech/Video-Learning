"""Tests für Evaluations-Set, Kontaktzeitpunkte, Zwei-Hand-Verfolgung, Kameragruppen und überbrückte Einstellungen."""

import numpy as np
import pytest

from vidlearn.video.evaluation import EvalRow, annotation_table, format_markdown, format_time, load_annotations, parse_time, summarize
from vidlearn.video.interaction import contact_grasp_time, contact_release_time, hand_opening_time, motion_onset

SPREADSHEET = """<?xml version="1.0"?>
<?mso-application progid="Excel.Sheet"?>
<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet" xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">
 <Worksheet ss:Name="Tabelle1"><Table>
  <Row><Cell ss:Index="2"><Data ss:Type="String">Aufnahme</Data></Cell><Cell><Data ss:Type="String">Ablage</Data></Cell></Row>
  <Row><Cell><Data ss:Type="String">Video_1</Data></Cell><Cell><Data ss:Type="String">00:04.04</Data></Cell>
       <Cell><Data ss:Type="String">00:11.33</Data></Cell></Row>
  <Row><Cell><Data ss:Type="String">Clip.mp4</Data></Cell><Cell><Data ss:Type="String">01:02.50</Data></Cell>
       <Cell><Data ss:Type="String"></Data></Cell></Row>
 </Table></Worksheet>
</Workbook>
"""


def test_parse_time_formats():
    assert parse_time("00:04.04") == pytest.approx(4.04)
    assert parse_time("01:02:03.5") == pytest.approx(3723.5)
    assert parse_time("4,2") == pytest.approx(4.2)
    assert parse_time("") is None
    with pytest.raises(ValueError):
        parse_time("4 s")


def test_load_spreadsheet_xml_and_csv(tmp_path):
    xml = tmp_path / "a.xml"
    xml.write_text(SPREADSHEET, encoding="utf-8")
    anns = load_annotations(xml)
    assert anns["Video_1"].grasp == pytest.approx(4.04) and anns["Video_1"].release == pytest.approx(11.33)
    assert anns["Clip"].grasp == pytest.approx(62.5) and anns["Clip"].release is None  # Endung entfernt, leer = None
    csv = tmp_path / "a.csv"
    csv.write_text("Video;Aufnahme;Ablage;Prompt\nTasse;00:01.5;00:03.0;mug,cup\n", encoding="utf-8")
    a = load_annotations(csv)["Tasse"]
    assert (a.grasp, a.release, a.prompt) == (1.5, 3.0, "mug,cup")


def test_written_table_reads_back_the_same(tmp_path):
    """Was die Oberfläche schreibt, ist dasselbe Format wie die von Hand gepflegte Tabelle."""
    a, b = tmp_path / "a.xml", tmp_path / "b.xml"
    a.write_text(SPREADSHEET, encoding="utf-8")
    first = load_annotations(a)
    b.write_text(annotation_table(first.values()), encoding="utf-8")
    assert load_annotations(b) == first
    assert [parse_time(format_time(t)) for t in (0.0, 4.04, 59.999, 61.5, 754.3)] == [0.0, 4.04, 60.0, 61.5, 754.3] and format_time(None) == ""


def test_summary_and_report():
    from vidlearn.video.evaluation import Annotation

    rows = [EvalRow("a", Annotation("a", 1.0, 5.0), 1.2, 4.6, True), EvalRow("b", Annotation("b", 2.0, 6.0), 1.9, None, False)]
    s = summarize(rows, tolerance=0.5)
    assert s["grasp"]["mae"] == pytest.approx(0.15) and s["grasp"]["bias"] == pytest.approx(0.05)
    assert s["release"]["mae"] == pytest.approx(0.4) and s["release"]["missing"] == 1
    assert s["sim_success"] == pytest.approx(0.5)
    assert "**gescheitert**" in format_markdown(rows, s)


def test_reference_object_is_rated_by_annotated_name():
    """Bezug richtig: deutscher Name aus der Annotation gegen den englischen der TaskSpec; mehrere Bezüge – einer
    genügt; "blau"/"bunt" trennen zwei Würfel; kein erkannter Bezug = falsch; unbekannter Name / "frei" = nicht bewertet."""
    from vidlearn.video.evaluation import Annotation, annotated_refs, ref_matches

    assert annotated_refs("neben Orange, auf Schneidebrett") == [("next_to", "orange"), ("on", "schneidebrett")]
    assert annotated_refs("neben Schwamm, Küchenschwamm") == [("next_to", "schwamm"), ("next_to", "küchenschwamm")]
    assert annotated_refs("frei") == []
    assert ref_matches("handyverpackung mit rubics cube drauf", "mobile phone packaging")
    assert not ref_matches("handyverpackung mit rubics cube drauf", "toy cube")  # früheste Nennung zählt
    assert ref_matches("blauer würfel", "blue rubik's cube") and not ref_matches("bunter würfel", "blue rubik's cube")
    assert ref_matches("bunter würfel", "toy cube") and ref_matches("computermaus", "computer mouse")
    assert ref_matches("teekanne", "teapot") is None
    assert annotated_refs("in socket") == [("on", "socket")]  # Steckzylinder in der Fassung zählt als "auf"
    assert ref_matches("socket", "wooden socket") and ref_matches("dunkelblauen stein", "dark blue stone")

    def row(goal, ref, det="next_to"):
        return EvalRow("x", Annotation("x", 1.0, 2.0, None, goal), 1.0, 2.0, True, goal_detected=det, ref_detected=ref)

    rows = [row("neben Orange, auf Schneidebrett", "cutting board", "on"), row("neben Tasse", "computer mouse"),
            row("neben Tasse", None, "free"), row("frei", "laptop"), row("neben Teekanne", "teapot")]  # fmt: skip
    assert [r.ref_correct for r in rows] == [True, False, False, None, None]
    s = summarize(rows)
    assert s["ref"] == {"n": 3, "correct": 1, "missing": 1, "accuracy": pytest.approx(1 / 3)}
    md = format_markdown(rows, s)
    assert "Bezug 'computer mouse' **falsch**" in md and "1/3 richtig (1 ohne erkannten Bezug)" in md


def test_clip_verdict_funnel_and_end_to_end(tmp_path):
    """Ganz verstanden = alle Schritte, Zeiten ±1 s, Relation (frei = neben physisch gleich, „auf“ nicht); ehrliche
    Ende-zu-Ende-Zahl = Policy-Erfolg nur verstandener Clips, Clip ohne Szene = 0; CSV-Bericht liefert dasselbe."""
    import csv

    from vidlearn.video.evaluation import Annotation, AnnStep, attach_yield, clips_from_csv, clips_from_rows, funnel

    def rows(name, steps, n_det):  # steps: (Fehler Greifen, Fehler Ablegen, Ziel annotiert, Ziel erkannt)
        anns = [AnnStep(1.0, 3.0, g) for _, _, g, _ in steps]
        out = []
        for k, (eg, er, goal, det) in enumerate(steps):
            nm = name if len(steps) == 1 else f"{name} #{k + 1}"
            a = Annotation(nm, 1.0, 3.0, None, goal, anns)
            out.append(EvalRow(nm, a, None if eg is None else 1.0 + eg, None if er is None else 3.0 + er, True,
                               goal_detected=det, steps_detected=n_det if k == 0 else None))  # fmt: skip
        return out

    all_rows = (rows("frei_neben", [(0.2, -0.3, "frei", "next_to"), (0.1, 0.4, "auf Buch", "on")], 2)  # physisch ok
                + rows("auf_verfehlt", [(0.0, 0.0, "auf Teller", "next_to")], 1)  # auch physisch falsch
                + rows("zeit", [(0.1, 1.6, "frei", "free")], 1)  # Ablegen 1,6 s daneben
                + rows("schritt_fehlt", [(0.0, 0.0, "frei", "free"), (None, None, "frei", None)], 1)
                + rows("ohne_szene", [(0.0, 0.1, "neben Maus", "next_to")], 1))  # fmt: skip
    clips = clips_from_rows(all_rows)
    assert [c.stage for c in clips] == ["verstanden", "Relation", "Zeiten", "Schritte", "verstanden"]
    assert clips[0].relation_ok and not clips[0].relation_strict_ok
    attach_yield(clips, [{"video": "frei_neben", "policy": [0.8, 0.6], "replay": True},
                         {"video": "auf_verfehlt", "policy": [1.0]}, {"video": "zeit", "policy": [1.0]},
                         {"video": "schritt_fehlt", "policy": [1.0]}])  # fmt: skip
    assert clips[4].stage == "keine Szene" and clips[4].end_to_end == 0.0
    f = funnel(clips)
    assert (f["n"], f["steps"], f["times"], f["understood"], f["understood_strict"]) == (5, 4, 3, 2, 1)
    assert f["yield_reported"] == pytest.approx(0.925) and f["yield_all"] == pytest.approx(0.74)
    assert f["end_to_end"] == pytest.approx(0.7 / 5)  # nur "frei_neben" zählt
    assert summarize(all_rows)["clips"]["understood"] == 2
    assert "Clips ganz verstanden" in format_markdown(all_rows, summarize(all_rows))

    def write(path, with_column):  # Format von evaluate_videos.py; alte Berichte ohne "schritte_erkannt"
        head = ["video", "delta_aufnahme", "delta_ablage", "ablage_erkannt", "ziel_annotiert", "ziel_erkannt",
                "simulation_erfolg", "hinweis"] + (["schritte_erkannt"] if with_column else [])  # fmt: skip
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(head)
            for r in all_rows:
                first = not r.name.endswith("#2")
                note = "2 Greifphasen" if r.name == "frei_neben #1" else ""
                w.writerow([r.name, r.err_grasp, r.err_release, r.t_release, r.annotation.goal, r.goal_detected,
                            r.success, note] + ([r.steps_detected if first else ""] if with_column else []))  # fmt: skip

    for with_column in (True, False):
        p = tmp_path / f"r{with_column}.csv"
        write(p, with_column)
        assert [c.stage for c in clips_from_csv(p)] == ["verstanden", "Relation", "Zeiten", "Schritte", "verstanden"]


# ------------------------------------------------------------------ Kontaktzeitpunkte
def _profile(segments, dt=1 / 30):
    """Geschwindigkeitsprofil aus (Dauer, Wert)-Abschnitten."""
    v = np.concatenate([np.full(int(round(d / dt)), x) for d, x in segments])
    return np.arange(len(v)) * dt, v


def test_contact_grasp_is_middle_of_dwell():
    # Annäherung 1 s schnell, 1 s Ruhe an der Hand, kurzes Rucken 0,3 s, dann Anheben (Bewegungsbeginn bei 2,3 s)
    t, v = _profile([(1.0, 1.2), (1.0, 0.2), (0.3, 0.8), (1.0, 1.5)])
    assert contact_grasp_time(t, v, onset=2.3, lo=0.0) == pytest.approx(0.5 * (1.0 + 2.3), abs=0.05)
    t2, v2 = _profile([(2.0, 1.2), (1.0, 1.5)])  # keine Ruhephase → Bewegungsbeginn
    assert contact_grasp_time(t2, v2, onset=2.0, lo=0.0) == pytest.approx(2.0)


def test_contact_release_waits_for_hand_to_settle_and_leave():
    # Objekt kommt bei 1,0 s zur Ruhe, Hand noch 0,3 s in Bewegung, hält dann 1 s (unruhig 0,4), zieht bei 2,3 s weg
    t, v = _profile([(1.0, 1.0), (0.3, 1.0), (1.0, 0.4), (1.0, 1.5)])
    assert contact_release_time(t, v, rest=1.0, hi=t[-1]) == pytest.approx(2.3, abs=0.05)
    t2, v2 = _profile([(1.0, 1.0), (2.0, 0.2)])  # Hand bleibt → Ruhezeitpunkt des Objekts
    assert contact_release_time(t2, v2, rest=1.0, hi=t2[-1]) == pytest.approx(1.0)


def test_slow_release_is_found_by_the_opening_hand():
    """Langsames Loslassen: der Handteller bleibt am ruhenden Objekt fast stehen (kein Wegbewegen), aber Daumen und
    Zeigefinger öffnen sich ab 2,0 s von 4 auf 9 cm – das ist das Loslassen. Öffnet sich die Hand fern vom Objekt,
    greift sie schon nach dem nächsten: kein Loslassen."""
    from vidlearn.video.hands import HandTrack

    n, W, H = 120, 640, 360
    t = np.arange(n) / 30
    img = np.zeros((n, 21, 3))
    img[:, :, 0], img[:, :, 1] = 0.5, 0.5  # Hand (alle Landmarks) in der Bildmitte = am Objekt
    world = np.zeros((n, 21, 3))
    world[:, 8, 0] = np.where(t < 2.0, 0.04, np.minimum(0.09, 0.04 + (t - 2.0) * 0.25))
    hand = HandTrack(t, np.arange(n), np.ones(n, bool), img, world, np.ones(n), W, H, 30.0, {})
    box = np.array([300.0, 160.0, 40.0, 40.0])  # um (320, 180)
    assert contact_release_time(t, np.full(n, 0.1), rest=1.0, hi=t[-1], fallback=None) is None
    assert hand_opening_time(hand, rest=1.0, hi=t[-1], box=box, size=40.0) == pytest.approx(2.0, abs=0.07)
    far = np.array([20.0, 20.0, 40.0, 40.0])  # Objekt weit weg von der Hand
    assert hand_opening_time(hand, rest=1.0, hi=t[-1], box=far, size=40.0) is None
    assert hand_opening_time(hand, rest=1.0, hi=1.8, box=box, size=40.0) is None  # nach der Obergrenze


def test_motion_onset_ignores_nudge():
    """Kurzer Stups (kaum Verschiebung) bei 1 s, eigentliches Anheben bei 3 s."""
    t = np.arange(0, 5, 1 / 30)
    c = np.zeros((len(t), 2))
    c[(t > 1.0) & (t < 1.2), 0] = np.linspace(0, 10, int(((t > 1.0) & (t < 1.2)).sum()))  # 10 px Stups …
    c[(t >= 1.2), 0] = 10.0  # … bleibt um 10 px versetzt
    lift = t >= 3.0
    c[lift, 1] = (t[lift] - 3.0) * 200  # Anheben: 200 px/s
    speed = np.r_[0, np.linalg.norm(np.diff(c, axis=0), axis=1) * 30] / 100.0  # Objektgröße 100 px
    assert motion_onset(t, speed) == pytest.approx(1.0, abs=0.1)  # ohne Verschiebungsprüfung: Stups
    assert motion_onset(t, speed, centers=c, size=100.0) == pytest.approx(3.0, abs=0.1)


# ------------------------------------------------------------------ Zwei Hände
def _cand(label, x, y, score=0.9):
    lm = np.zeros((21, 3), np.float32)
    lm[:, 0], lm[:, 1] = x, y
    return (label, lm, lm.copy(), score)


def test_follow_keeps_identity_across_label_flips_and_gaps():
    from vidlearn.video.hands import _follow

    times = np.arange(40) / 30
    cands = []
    for i in range(40):
        active = _cand("left" if i % 7 else "right", 0.3 + 0.005 * i, 0.5)  # Label wechselt zwischendurch
        idle = _cand("right", 0.85, 0.6)
        cands.append([] if 15 <= i < 25 else [active, idle] if i % 5 else [idle, active])  # Lücke 15–24
    track = _follow(cands, times, 0, 40, "left")
    xs = [c[1][0, 0] for c in track if c is not None]
    assert all(x < 0.6 for x in xs)  # springt nie zur ruhenden Hand bei x = 0.85
    assert track[30] is not None  # nach der Lücke wieder aufgenommen


def test_follow_does_not_take_over_the_other_hand_after_a_gap():
    """TT4: die greifende rechte Hand verlässt oben das Bild, die linke ruht sichtbar auf dem Tisch. Nach der Lücke
    springt die Spur der rechten Hand nicht auf die linke, sondern nimmt die rechte wieder auf, sobald sie zurückkommt."""
    from vidlearn.video.hands import _follow_both

    times = np.arange(60) / 10
    cands = []
    for i in range(60):
        idle = _cand("left", 0.55, 0.65)
        active = _cand("right", 0.9 - 0.004 * i, 0.3) if i < 15 or i >= 40 else None  # Lücke 1,5–4 s
        cands.append([c for c in (active, idle) if c is not None])
    f = _follow_both(cands, times, 0, 60)
    right = [None if c is None else round(float(c[1][0, 0]), 2) for c in f["right"]]
    assert all(x is None for x in right[15:40]), right  # verloren statt auf die ruhende Hand
    assert right[45] is not None and right[45] > 0.7  # zurück an der rechten Hand
    assert all(c is not None and c[1][0, 0] == pytest.approx(0.55) for c in f["left"])
    # nur eine Hand mit wechselndem Label: eine Spur folgt ihr durchgehend, die andere startet nicht auf ihr
    one = [[_cand("left" if i % 3 else "right", 0.3 + 0.005 * i, 0.5)] for i in range(60)]
    g = _follow_both(one, times, 0, 60)
    n = sorted(sum(c is not None for c in g[lab]) for lab in ("left", "right"))
    assert n == [0, 60]


def test_duplicate_hand_detections_are_merged():
    """MediaPipe meldet dieselbe Hand gelegentlich zweimal (leicht versetzt) – zusammengefasst; zwei verschiedene,
    sich berührende Hände bleiben getrennt."""
    from vidlearn.video.hands import _dedupe_hands

    def hand(label, x, y, score, size=0.1):
        lm = np.zeros((21, 3), np.float32)
        lm[:, 0] = x + np.linspace(0, size, 21)
        lm[:, 1] = y + np.linspace(0, size, 21) ** 2 * 10
        return (label, lm, lm.copy(), score)

    a, dup = hand("right", 0.60, 0.40, 0.9), hand("left", 0.605, 0.41, 0.6)
    assert _dedupe_hands([dup, a]) == [a]
    b = hand("left", 0.66, 0.40, 0.9)  # zweite Hand berührt die erste (Boxen überlappen etwas)
    assert len(_dedupe_hands([a, b])) == 2


def test_other_hand_never_duplicates_main_hand():
    """Andere Hand: beste übrige Erkennung; ohne Haupthand die Spur der anderen; nie dieselbe Erkennung wie die Haupthand
    (beide Spuren können sich bei nur einer Hand eine Erkennung teilen)."""
    from vidlearn.video.hands import _other_hand

    active, idle = _cand("right", 0.1, 0.3), _cand("left", 0.7, 0.45)
    assert _other_hand([active, idle], idle, idle) is active
    assert _other_hand([idle], idle, idle) is None  # nur die Haupthand erkannt – nicht verdoppeln
    assert _other_hand([idle], None, idle) is idle  # Haupthand aus dem Bild: ruhende Hand bleibt erhalten


def test_hand_swap_per_shot():
    from vidlearn.video.hands import HandTrack

    n = 10
    main = np.zeros((n, 21, 3), np.float32)
    alt = np.ones((n, 21, 3), np.float32)
    h = HandTrack(np.arange(n) / 30, np.arange(n), np.ones(n, bool), main, main.copy(), np.ones(n, np.float32), 640, 360,
                  30.0, {}, np.ones(n, bool), alt, alt.copy(), np.ones(n, np.float32))  # fmt: skip
    s = h.swapped(3, 6)
    assert s.image_lm[4, 0, 0] == 1 and s.alt_image_lm[4, 0, 0] == 0 and s.image_lm[2, 0, 0] == 0
    assert h.image_lm[4, 0, 0] == 0  # Original unverändert


# ------------------------------------------------------------------ Kameragruppen und Überbrücken
def test_camera_groups_recognises_return_to_main_camera(tmp_path):
    import imageio.v2 as imageio

    from vidlearn.sim.env import TabletopEnv
    from vidlearn.video.shots import camera_groups

    env = TabletopEnv(task="pick_place", control_mode="joint_pos")
    env.reset(seed=1)
    frames = []
    for cam in ("front", "side", "front"):  # Hauptkamera → andere Kamera → zurück
        for i in range(20):
            env.step(np.append(env.q_cmd + 0.01 * np.sin(i / 4), 0.0))
            frames.append(env.render_rgb(cam, (180, 320)))
    path = tmp_path / "groups.mp4"
    imageio.mimwrite(path, frames, fps=30, macro_block_size=1)

    class _Time:  # camera_groups braucht nur die Zeitachse
        t = np.arange(60) / 30
        valid = np.zeros(60, bool)

    assert camera_groups(path, [(0, 20), (20, 40), (40, 60)], _Time()) == [0, 1, 0]


def test_skipped_shot_keeps_task_geometry():
    """Hauptkamera → Nahaufnahme (unbrauchbar, ausgelassen) → Hauptkamera: Über die gemeinsame Kamera wird korrekt
    überbrückt – auch die Strecke, die während der Nahaufnahme zurückgelegt wurde, bleibt erhalten."""
    from vidlearn.video.camera import CameraEstimate, pitch_roll
    from vidlearn.video.retarget import RetargetConfig, retarget
    from vidlearn.video.synthetic import make_synthetic_track

    track, truth = make_synthetic_track(noise_px=0.5, seed=6)
    K, (R, _) = truth["K"], truth["cameras"][0]
    pitch, roll = pitch_roll(R[2])
    cam = CameraEstimate(K.fx, K.fy, K.cx, K.cy, R[2].tolist(), 1.0, R.tolist(), pitch, roll, 66.0, [0.0], 1.0)
    closed = (track.t >= 2.5) & (track.t <= 5.2)
    n = len(track)
    i1, i2 = int(np.searchsorted(track.t, 3.0)), int(np.searchsorted(track.t, 4.6))  # "Nahaufnahme" 3,0–4,6 s
    shots = [(0, i1), (i1, i2), (i2, n)]
    ref = retarget(track, RetargetConfig(), closed_override=closed, camera=cam)
    res = retarget(track, RetargetConfig(), closed_override=closed, shots=shots, cameras=[cam, None, cam],
                   groups=[0, 1, 0], skip={1})  # fmt: skip
    a, b = ref.trajectory.meta["scene"], res.trajectory.meta["scene"]
    np.testing.assert_allclose(b["cubes"]["red"][:2], a["cubes"]["red"][:2], atol=0.01)
    np.testing.assert_allclose(b["goal"][:2], a["goal"][:2], atol=0.01)
    assert any("überbrückt" in w for w in res.report["warnings"])
