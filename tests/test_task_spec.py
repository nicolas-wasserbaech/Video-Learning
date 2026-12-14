"""Tests für Aufgabenverständnis (TaskSpec), Zuordnung zur Simulation (Grounding) und Annotationen mit Schritten."""

import numpy as np
import pytest

from vidlearn.sim.scene import CUBE_HALF
from vidlearn.task.grounding import ground
from vidlearn.task.spec import SpecObject, SpecStep, TaskSpec, choose_reference, relation_from_boxes


def _spec(goal_type="free", n_steps=1, objs=(0,)):
    objects = [SpecObject("toy cube"), SpecObject("computer mouse", role="reference")]
    steps = [SpecStep(objs[k % len(objs)], 1.0 + 5 * k, 4.0 + 5 * k, {"type": goal_type, "ref": 1 if goal_type != "free" else None,
                      "offset_xy": None}, [10, 50]) for k in range(n_steps)]  # fmt: skip
    return TaskSpec(objects, steps, "test.mp4")


# ------------------------------------------------------------------ Bezugsobjekte
def test_choose_reference_picks_nearby_object_and_ignores_self_large_and_far():
    obj = (400.0, 250.0, 120.0, 220.0)  # stehende Figur
    frames = [
        [("keys", (395.0, 248.0, 125.0, 222.0), 0.4),  # das Objekt selbst unter anderem Namen
         ("laptop", (0.0, 100.0, 1300.0, 900.0), 0.8),  # zu groß
         ("computer mouse", (180.0, 290.0, 190.0, 220.0), 0.6),  # daneben
         ("mug", (1500.0, 0.0, 300.0, 300.0), 0.6)],  # weit weg
        [("computer mouse", (182.0, 288.0, 188.0, 224.0), 0.5)],
    ]  # fmt: skip
    ref = choose_reference(obj, frames, max_size=500.0)
    assert ref is not None and ref["label"] == "computer mouse" and ref["relation"] == "next_to"
    assert choose_reference(obj, [[("mug", (1500.0, 0.0, 300.0, 300.0), 0.6)]], 500.0) is None


def test_large_flat_support_is_used_despite_reference_size_limit():
    """Set B: Schneidebrett/Teller/Buch unter dem Objekt sind größer als die Schranke für Bezüge (gegen Tastaturen als
    "neben"-Bezug), aber höchstens SUPPORT_MAX_REL × das Objekt und enthalten es waagerecht – sie zählen als Unterlage
    ("auf") und gehen vor."""
    obj = (400.0, 300.0, 200.0, 180.0)  # Objektgröße ≈ 190 px
    board = ("cutting board", (300.0, 380.0, 520.0, 220.0), 0.45)  # ≈ 1,8 × das Objekt, liegt darunter
    mouse = ("computer mouse", (650.0, 320.0, 120.0, 90.0), 0.7)  # daneben
    ref = choose_reference(obj, [[board, mouse]] * 3, max_size=250.0, max_dim=400.0)
    assert ref["label"] == "cutting board" and ref["relation"] == "on"
    table = ("laptop", (0.0, 0.0, 1300.0, 1000.0), 0.8)  # Box über das ganze Bild (≈ 6 ×): keine Unterlage
    ref = choose_reference(obj, [[table, mouse]] * 3, 250.0, max_dim=400.0)
    assert ref["label"] == "computer mouse" and ref["relation"] == "next_to"
    weak = ("cutting board", board[1], 0.18)  # übergroß und schwach erkannt: zählt nicht
    assert choose_reference(obj, [[weak, mouse]] * 3, 250.0, max_dim=400.0)["label"] == "computer mouse"
    assert choose_reference(obj, [[board, mouse]] * 3, 250.0, raised=False, max_dim=400.0)["relation"] == "next_to"
    behind = ("computer keyboard", (450.0, 300.0, 600.0, 200.0), 0.5)  # T6: Tastatur dahinter, Objekt ragt links heraus
    assert choose_reference(obj, [[behind, mouse]] * 3, 250.0, max_dim=400.0)["label"] == "computer mouse"
    huge = ("toy", (200.0, 200.0, 800.0, 700.0), 0.19)  # Video_9: schwach, 3,9 × das Objekt – keine Unterlage
    assert choose_reference(obj, [[huge, mouse]] * 3, 2000.0)["label"] == "computer mouse"


def test_relation_on_when_object_sits_on_reference():
    ref = (300.0, 300.0, 200.0, 150.0)
    assert relation_from_boxes((330.0, 190.0, 130.0, 140.0), ref) == "on"  # Unterkante im oberen Teil, überlappt
    assert relation_from_boxes((60.0, 300.0, 130.0, 140.0), ref) == "next_to"


def test_spec_json_roundtrip_and_description(tmp_path):
    spec = _spec("next_to")
    spec.steps[0].goal["offset_xy"] = [0.01, -0.05]
    p = spec.save(tmp_path / "x_task.json")
    back = TaskSpec.load(p)
    assert back.to_dict() == spec.to_dict()
    assert "neben 'computer mouse'" in back.describe()


def test_spec_from_synthetic_pipeline_result():
    """Synthetische Handbewegung → Pipeline → TaskSpec: 1 Schritt, Zeiten passen zur Wahrheit, Verweis auf die Bahn."""
    from vidlearn.task.spec import spec_from_result
    from vidlearn.video.pipeline import PipelineOptions, process_track
    from vidlearn.video.synthetic import make_synthetic_track

    track, truth = make_synthetic_track(noise_px=1.0, seed=3)
    res = process_track(track, truth["object_track"], PipelineOptions(pitch=30.0, fov=66.0))
    spec = spec_from_result(res)
    assert len(spec.steps) == 1 and spec.steps[0].goal_type == "free"
    s = spec.steps[0]
    acts = res.retarget.trajectory.actions
    assert acts[s.traj_idx[0], 7] > 0.5 and acts[s.traj_idx[0] - 1, 7] < 0.5  # Index = erster geschlossener Schritt
    assert s.t_grasp == pytest.approx(res.t_grasp, abs=0.06) and s.t_release == pytest.approx(res.t_release, abs=0.06)
    assert np.linalg.norm(s.displacement_xy) > 0.05


def test_hand_extent_of_the_camera_after_a_cut():
    """Schnitt auf eine doppelt so nahe Kamera: die Größenschranke für Bezüge zählt die Hand dieser Kamera (TT6: Buch in
    der nahen Ansicht galt als zu groß); ohne genug Bilder mit Hand dort gilt der ganze Clip."""
    from vidlearn.video.object_states import hand_extent
    from vidlearn.video.synthetic import make_synthetic_track

    track, _ = make_synthetic_track(noise_px=0.0, seed=3)
    far = hand_extent(track)
    i = int(len(track) * 0.7)  # ab hier nahe Kamera
    c = track.image_lm[i:, :, :2].mean(axis=1, keepdims=True)
    track.image_lm[i:, :, :2] = c + 2.0 * (track.image_lm[i:, :, :2] - c)
    t_cut = float(track.t[i])
    near = hand_extent(track, lambda t: t >= t_cut)
    assert near == pytest.approx(2 * far, rel=0.2)
    assert hand_extent(track) < 1.3 * far  # über den ganzen Clip zählt die Mehrheit
    track.valid[i + 3 :] = False
    assert hand_extent(track, lambda t: t >= t_cut) == hand_extent(track)


# ------------------------------------------------------------------ Grounding
def test_grounding_maps_relations_to_tasks():
    g = ground(_spec("free"), "pick_place")
    assert (g.target, g.goal_kind, g.motion_transfer) == ("red", "zone", False)
    assert ground(_spec("next_to"), "pick_place").motion_transfer is False
    gs = ground(_spec("free"), "stack")
    assert gs.goal_kind == "on" and gs.motion_transfer and gs.notes
    assert ground(_spec("on"), "stack").motion_transfer is False
    with pytest.raises(ValueError):
        ground(_spec("free"), "stack", allow_motion_transfer=False)
    with pytest.raises(ValueError):  # zwei verschiedene Objekte → Mehrschritt (Meilenstein 3.2)
        ground(_spec("free", n_steps=2, objs=(0, 1)), "pick_place")
    assert ground(_spec("free", n_steps=2), "pick_place").notes  # zwei Greifphasen desselben Objekts: Hinweis


def test_grounding_goal_positions():
    cubes = ("red", "blue")
    obs = {"goal": np.array([0.5, 0.1, 0.0]), "object_poses": np.array([[0.4, 0.0, CUBE_HALF, 1, 0, 0, 0],
                                                                         [0.45, -0.1, CUBE_HALF, 1, 0, 0, 0]])}  # fmt: skip
    np.testing.assert_allclose(ground(None, "pick_place").goal_from_obs(obs, cubes), [0.5, 0.1, CUBE_HALF])
    np.testing.assert_allclose(ground(None, "stack").goal_from_obs(obs, cubes), [0.45, -0.1, 3 * CUBE_HALF])


# ------------------------------------------------------------------ Annotationen mit Schritten und Zielrelation
SHEET = """<?xml version="1.0"?>
<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet" xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">
 <Worksheet ss:Name="T"><Table>
  <Row><Cell ss:Index="2"><Data ss:Type="String">Aufnahme 1.Lauf / 2. Lauf</Data></Cell>
       <Cell><Data ss:Type="String">Ablage 1. Lauf / 2. Lauf</Data></Cell><Cell><Data ss:Type="String">Label</Data></Cell>
       <Cell><Data ss:Type="String">Ziel</Data></Cell></Row>
  <Row><Cell><Data ss:Type="String">Car</Data></Cell><Cell><Data ss:Type="String">00:02.91 / 00:10.42</Data></Cell>
       <Cell><Data ss:Type="String">00:06.20 / 00:12.66</Data></Cell><Cell><Data ss:Type="String">Toy Car, Small Car</Data></Cell>
       <Cell><Data ss:Type="String">frei / neben Maus</Data></Cell></Row>
  <Row><Cell><Data ss:Type="String">Cube</Data></Cell><Cell><Data ss:Type="String">00:04.04</Data></Cell>
       <Cell><Data ss:Type="String">00:11.33</Data></Cell><Cell><Data ss:Type="String">rubics cube</Data></Cell></Row>
 </Table></Worksheet>
</Workbook>
"""


def test_annotations_with_runs_in_one_cell_label_and_goal(tmp_path):
    from vidlearn.video.evaluation import load_annotations, parse_goal

    p = tmp_path / "a.xml"
    p.write_text(SHEET, encoding="utf-8")
    anns = load_annotations(p)
    car = anns["Car"]
    assert [(s.grasp, s.release) for s in car.steps] == [(2.91, 6.2), (10.42, 12.66)]
    assert [s.goal_type for s in car.steps] == ["free", "next_to"] and car.prompt == "Toy Car, Small Car"
    assert len(anns["Cube"].steps) == 1 and anns["Cube"].goal_type is None
    csv = tmp_path / "b.csv"  # alternatives Format: eine Zeile je Schritt
    csv.write_text("Video;Aufnahme;Ablage;Ziel\nX;1.0;2.0;frei\nX;3.0;4.0;auf Würfel\n", encoding="utf-8")
    x = load_annotations(csv)["X"]
    assert [(s.grasp, s.goal_type) for s in x.steps] == [(1.0, "free"), (3.0, "on")]
    with pytest.raises(ValueError):
        parse_goal("irgendwo")


def test_summary_counts_goal_and_steps():
    from vidlearn.video.evaluation import Annotation, AnnStep, EvalRow, summarize

    a = Annotation("a", 1.0, 2.0, None, "neben Maus", [AnnStep(1.0, 2.0, "neben Maus")])
    b = Annotation("b", 1.0, 2.0, None, "frei", [AnnStep(1.0, 2.0, "frei"), AnnStep(3.0, 4.0)])
    s = summarize([EvalRow("a", a, 1.1, 2.1, True, goal_detected="next_to", steps_detected=1),
                   EvalRow("b", b, 1.1, 2.1, True, goal_detected="next_to", steps_detected=1)])  # fmt: skip
    assert s["goal"] == {"n": 2, "correct": 1, "accuracy": 0.5}
    assert s["steps"]["correct"] == 1 and s["steps"]["n"] == 2
