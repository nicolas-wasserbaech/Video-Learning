"""Verstandene Schritte in Alltagssprache (vidlearn/task/language.py) und ihre Tafel im Vergleichsvideo."""

from vidlearn.task.language import as_text, main, phrase, step_texts
from vidlearn.task.spec import SpecObject, SpecStep, TaskSpec


def _goal(kind, ref=None):
    return {"type": kind, "ref": ref, "offset_xy": None}


def test_sentences_name_objects_relations_and_times():
    spec = TaskSpec(
        [SpecObject("toy cube"), SpecObject("blue rubik's cube"), SpecObject("bottle"), SpecObject("book", role="reference")],
        [SpecStep(0, 3.52, 7.26), SpecStep(1, 10.0, 13.0, _goal("on", 0)), SpecStep(2, 15.0, 18.0, _goal("next_to", 3)),
         SpecStep(0, 20.0, 21.0, _goal("on")), SpecStep(2, 25.0, None)],
    )  # fmt: skip
    assert as_text(spec, "Clip").splitlines() == [
        "Clip",
        "1. Die Hand nimmt den Würfel und legt ihn an einer freien Stelle ab. (3,5–7,3 s)",
        "2. Die Hand nimmt den blauen Zauberwürfel und legt ihn auf den Würfel. (10,0–13,0 s)",
        "3. Die Hand nimmt die Flasche und stellt sie neben das Buch. (15,0–18,0 s)",
        "4. Die Hand nimmt den Würfel noch einmal und legt ihn auf eine Unterlage. (20,0–21,0 s)",
        "5. Die Hand nimmt die Flasche noch einmal und hält sie am Ende des Videos noch fest. (ab 25,0 s)",
    ]
    assert as_text(TaskSpec([], [])) == "Kein vollständiger Schritt erkannt."


def test_same_german_name_stays_distinguishable():
    spec = TaskSpec([SpecObject("cup"), SpecObject("mug"), SpecObject("orange"), SpecObject("orange", role="reference")],
                    [SpecStep(0, 1.0, 2.0, _goal("next_to", 1)), SpecStep(2, 3.0, 4.0, _goal("next_to", 3))])  # fmt: skip
    a, b = (s.text for s in step_texts(spec))
    assert a == "Die Hand nimmt die Tasse 1 und stellt sie neben die Tasse 2."
    assert b == "Die Hand nimmt die Orange und legt sie neben eine andere Orange."


def test_phrases_with_numbers_adjectives_and_unknown_names():
    assert phrase("toy cube 2").the == "den Würfel 2"
    assert phrase("silver gaming controller 3").the == "den silbernen Controller 3"
    assert phrase("orange").the == "die Orange" and phrase("orange rock").the == "den orangefarbenen Stein"
    assert phrase("flux capacitor").the == "das Objekt „flux capacitor“"


def test_panel_highlights_the_running_step_and_fits_many_steps():
    from vidlearn.video.preview import PANEL_NOW, step_panel

    steps = step_texts(TaskSpec([SpecObject("toy cube")], [SpecStep(0, 10.0 * k + 1, 10.0 * k + 5) for k in range(20)]))
    assert [steps[0].status(t) for t in (0.0, 1.0, 4.9, 5.0)] == ["kommt noch", "läuft", "läuft", "erledigt"]
    running = lambda t: (step_panel(steps, t, 480) == PANEL_NOW).all(-1).any()  # noqa: E731
    assert not running(0.0) and running(2.0) and running(192.0)  # auch der letzte von 20 Schritten ist sichtbar
    assert step_panel([], 0.0, 120).shape[0] == 120


def test_texts_for_already_processed_videos(tmp_path):
    TaskSpec([SpecObject("cup")], [SpecStep(0, 1.0, 2.0)]).save(tmp_path / "T1_task.json")
    assert main([str(tmp_path)]) == 0
    text = (tmp_path / "T1_schritte.txt").read_text(encoding="utf-8")
    assert text == "T1\n1. Die Hand nimmt die Tasse und stellt sie an einer freien Stelle ab. (1,0–2,0 s)\n"


def test_names_from_the_storyboard_are_translated():
    from vidlearn.task.language import phrase

    assert phrase("silver tin can 2").the == "die silberne Blechdose 2"
    assert phrase("light brown block").the == "den hellbraunen Klotz"
    assert phrase("light wood disk").the == "die helle hölzerne Scheibe"
    assert phrase("black and white rubik's cube").the == "den schwarz-weißen Zauberwürfel"
