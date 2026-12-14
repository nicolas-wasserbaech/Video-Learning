"""Lokales Bild-Sprach-Modell: Antwort-Parsing (ohne Modell) und Offline-Betrieb (nur mit geladenen Gewichten)."""

import socket

import numpy as np
import pytest

from vidlearn.video.vlm import parse_json_answer, prompt_from_answer, vlm_available


def test_parse_json_answer_tolerates_code_fences_quotes_and_commas():
    text = "```json\n{'moved': [{'name': 'Mug', 'synonyms': ['cup', 'coffee mug',]}], 'supports': [],}\n```"
    ans = parse_json_answer(text)
    assert ans["moved"][0]["name"] == "Mug"
    assert parse_json_answer("keine Ahnung") == {}
    # Qwen3.5 antwortet oft mit einer Liste (je Bild ein Objekt) – zusammenführen; Apostroph im Namen bleibt
    listed = '```json\n[{"moved": [{"name": "Rubik\'s cube", "synonyms": ["3x3 cube"]}]}, {"supports": [{"name": "book"}]},' \
             ' {"moved": [{"name": "blue box", "synonyms": []}]}]\n```'
    ans = parse_json_answer(listed)
    assert [e["name"] for e in ans["moved"]] == ["Rubik's cube", "blue box"] and ans["supports"][0]["name"] == "book"


def test_prompt_from_answer_builds_detector_groups():
    ans = {"moved": [{"name": "Mug", "synonyms": ["cup", "coffee mug"]}, "flashlight",
                     {"name": "mug", "synonyms": []}], "supports": [{"name": "book"}]}  # fmt: skip
    assert prompt_from_answer(ans) == "mug,cup,coffee mug / flashlight"  # doppelte Tasse zusammengefasst
    assert prompt_from_answer({"moved": []}) is None


@pytest.mark.skipif(not vlm_available(), reason="Bild-Sprach-Modell nicht installiert (scripts/setup_assets.py)")
def test_vlm_runs_offline_without_network(monkeypatch):
    """Datensicherheit: Mit blockierten Sockets lädt und antwortet das Modell trotzdem (alles lokal)."""

    def no_network(*args, **kwargs):
        raise OSError("Netzzugriff im Test verboten")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    from vidlearn.video.vlm import LocalVLM

    vlm = LocalVLM()
    img = np.full((240, 320, 3), 200, np.uint8)
    img[80:160, 120:200] = [200, 30, 30]  # roter Würfel auf hellem Tisch
    text = vlm.ask([img], "What color is the square in the middle? Answer with one word.", max_new_tokens=5)
    vlm.close()
    assert "red" in text.lower()
