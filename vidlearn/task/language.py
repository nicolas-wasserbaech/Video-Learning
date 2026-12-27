"""Verstandene Schritte in Alltagssprache: TaskSpec → deutsche Sätze.

    "Die Hand nimmt den Zauberwürfel und legt ihn auf das Schneidebrett."

Die Sätze entstehen nur aus der TaskSpec (Objekte, Greif-/Ablegezeiten, Zielrelation), nichts wird dazuerfunden: Was die
Pipeline falsch versteht, steht hier genauso falsch – daran lässt sich das Verstehen auf einen Blick prüfen. Verwendet in der
Tafel des Vergleichsvideos (`preview.write_comparison`) und in <name>_schritte.txt neben <name>_task.json. Für schon
verarbeitete Videos (schreibt die Textdateien und zeigt sie an):

    python -m vidlearn.task.language data/from_video_setb

Objektnamen kommen englisch aus der Objekterkennung. NOUNS übersetzt sie (Geschlecht, Hauptwort, stehend abgestellt?),
ADJECTIVES davorstehende Eigenschaften; unbekannte Namen bleiben unübersetzt in Anführungszeichen stehen.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from vidlearn.task.spec import TaskSpec

# englischer Begriff → (Geschlecht m/f/n/p = Plural, Hauptwort im 4. Fall, wird gestellt statt gelegt)
NOUNS: dict[str, tuple[str, str, bool]] = {
    "toy cube": ("m", "Würfel", False), "cube": ("m", "Würfel", False), "puzzle cube": ("m", "Zauberwürfel", False),
    "rubik's cube": ("m", "Zauberwürfel", False), "rubik": ("m", "Zauberwürfel", False), "block": ("m", "Klotz", False),
    "spongy block": ("m", "Schaumstoffklotz", False), "cuboid": ("m", "Quader", False), "square": ("n", "Quadrat", False),
    "cylinder": ("m", "Zylinder", True), "ball": ("m", "Ball", False), "star": ("m", "Stern", False),
    "soap bubbles": ("f", "Seifenblasendose", True), "toy": ("n", "Spielzeug", False), "toy car": ("n", "Spielzeugauto", False),
    "action figure": ("f", "Actionfigur", True), "small figurine": ("f", "kleine Figur", True), "figurine": ("f", "Figur", True),
    "toy figure": ("f", "Spielfigur", True), "crab": ("f", "Krabbe", False), "wooden disc": ("f", "Holzscheibe", False),
    "disc": ("f", "Scheibe", False), "wooden ring": ("m", "Holzring", False), "ring": ("m", "Ring", False),
    "rock": ("m", "Stein", False), "stone": ("m", "Stein", False), "pebble": ("m", "Kieselstein", False),
    "cup": ("f", "Tasse", True), "mug": ("f", "Tasse", True), "glass": ("n", "Glas", True), "drinking glass": ("n", "Trinkglas", True),
    "bottle": ("f", "Flasche", True), "beer bottle": ("f", "Bierflasche", True), "can": ("f", "Dose", True),
    "bowl": ("f", "Schüssel", True), "plate": ("m", "Teller", False), "orange": ("f", "Orange", False),
    "knife": ("n", "Messer", False), "scissors": ("f", "Schere", False), "pen": ("m", "Stift", False),
    "sponge": ("m", "Schwamm", False), "napkin": ("f", "Serviette", False), "towel": ("n", "Handtuch", False),
    "cutting board": ("n", "Schneidebrett", False), "chopping board": ("n", "Schneidebrett", False),
    "wooden board": ("n", "Holzbrett", False), "tray": ("n", "Tablett", False), "coaster": ("m", "Untersetzer", False),
    "placemat": ("n", "Platzdeckchen", False), "basket": ("m", "Korb", False), "container": ("m", "Behälter", True),
    "box": ("f", "Schachtel", False), "lid": ("m", "Deckel", False), "book": ("n", "Buch", False), "notebook": ("n", "Heft", False),
    "magazine": ("f", "Zeitschrift", False), "folder": ("m", "Ordner", False), "hole punch": ("m", "Locher", True),
    "headphones": ("m", "Kopfhörer", False), "headset": ("m", "Kopfhörer", False), "kopfhörer": ("m", "Kopfhörer", False),
    "keys": ("m", "Schlüsselbund", False), "wallet": ("m", "Geldbeutel", False), "smartwatch": ("f", "Smartwatch", False),
    "controller": ("m", "Controller", False), "game controller": ("m", "Controller", False),
    "gaming controller": ("m", "Controller", False), "gamepad": ("m", "Controller", False),
    "remote control": ("f", "Fernbedienung", False), "charger": ("n", "Ladegerät", False), "flashlight": ("f", "Taschenlampe", False),
    "mouse": ("f", "Computermaus", False), "computer mouse": ("f", "Computermaus", False), "keyboard": ("f", "Tastatur", False),
    "laptop": ("m", "Laptop", False), "mobile phone": ("n", "Handy", False), "phone": ("n", "Handy", False),
    "phone packaging": ("f", "Handyverpackung", False), "mobile phone packaging": ("f", "Handyverpackung", False),
    "tin can": ("f", "Blechdose", True), "beer": ("n", "Bier", True), "disk": ("f", "Scheibe", False), "blocks": ("p", "Klötze", False),
    "stack of discs": ("m", "Scheibenstapel", False), "stack of rings": ("m", "Ringstapel", False), "peg": ("m", "Stab", False),
    "pin": ("m", "Stift", False), "stick": ("m", "Stab", False), "weight": ("n", "Gewicht", True), "cookie": ("m", "Keks", False),
    "candy": ("n", "Bonbon", False), "hammer": ("m", "Hammer", False), "ruler": ("n", "Lineal", False), "key": ("m", "Schlüssel", False),
    "keychain": ("m", "Schlüsselanhänger", False), "stapler": ("m", "Tacker", False), "file": ("f", "Feile", False),
    "paper": ("n", "Papier", False), "card": ("f", "Karte", False), "novel": ("n", "Buch", False), "watch": ("f", "Uhr", False),
    "glove": ("m", "Handschuh", False), "lemon": ("f", "Zitrone", False), "strawberry": ("f", "Erdbeere", False),
    "carrot": ("f", "Karotte", False), "cigarette": ("f", "Zigarette", False), "vr headset": ("f", "VR-Brille", False),
    "bus": ("m", "Bus", False), "boat": ("n", "Boot", False), "bear": ("m", "Bären", False), "chess piece": ("f", "Schachfigur", True),
    "desk": ("m", "Tisch", False), "table": ("m", "Tisch", False), "washer": ("f", "Unterlegscheibe", False),
    "sunglasses": ("f", "Sonnenbrille", False), "glasses": ("f", "Brille", False), "glasses case": ("n", "Brillenetui", False),
}  # fmt: skip
ADJECTIVES = {"black": "schwarz", "white": "weiß", "blue": "blau", "red": "rot", "green": "grün", "yellow": "gelb", "orange": "orangefarben",
              "silver": "silbern", "grey": "grau", "gray": "grau", "brown": "braun", "pink": "rosafarben", "small": "klein",
              "large": "groß", "big": "groß", "wooden": "hölzern", "wood": "hölzern", "gold": "golden", "golden": "golden",
              "beige": "beigefarben", "purple": "violett", "clear": "durchsichtig", "light": "hell", "dark": "dunkl"}  # fmt: skip
COLORS = {"black", "blue", "red", "green", "yellow", "grey", "gray", "brown"}
SHADES = {"light": "hell", "dark": "dunkel"}
_THE = {"m": "den", "f": "die", "n": "das", "p": "die"}  # 4. Fall
_OTHER = {"m": "einen anderen", "f": "eine andere", "n": "ein anderes", "p": "andere"}
_IT = {"m": "ihn", "f": "sie", "n": "es", "p": "sie"}
_ENDING = {"m": "en", "f": "e", "n": "e", "p": "en"}


@dataclass(frozen=True)
class Phrase:
    """Objekt im 4. Fall ("den blauen Würfel 2") mit passendem Fürwort und Verb."""

    gender: str
    words: str  # ohne Artikel
    upright: bool = False

    @property
    def the(self) -> str:
        return f"{_THE[self.gender]} {self.words}"

    @property
    def other(self) -> str:
        return f"{_OTHER[self.gender]} {self.words}"

    @property
    def it(self) -> str:
        return _IT[self.gender]

    @property
    def puts(self) -> str:
        return "stellt" if self.upright else "legt"


@dataclass(frozen=True)
class StepText:
    number: int
    text: str
    t_grasp: float | None
    t_release: float | None

    @property
    def times(self) -> str:
        a, b = (f"{t:.1f}".replace(".", ",") if t is not None else "?" for t in (self.t_grasp, self.t_release))
        return f"{a}–{b} s" if self.t_release is not None else f"ab {a} s"

    def status(self, t: float) -> str:
        """"kommt noch" | "läuft" | "erledigt" zur Videozeit t."""
        if self.t_grasp is not None and t < self.t_grasp:
            return "kommt noch"
        return "läuft" if self.t_release is None or t < self.t_release else "erledigt"


def phrase(name: str) -> Phrase:
    """Englischer Objektname → deutsche Bezeichnung; eine laufende Nummer am Ende ("toy cube 2") bleibt erhalten."""
    m = re.fullmatch(r"\s*(.*?)(?:\s+(\d+))?\s*", str(name))
    base, number = m.group(1), f" {m.group(2)}" if m.group(2) else ""
    words, adjectives = base.lower().split(), []
    while words and " ".join(words) not in NOUNS and words[0] in ADJECTIVES:
        first = words.pop(0)
        if first in SHADES and words and words[0] in COLORS:  # "light brown" → "hellbraun"
            adjectives.append(SHADES[first] + ADJECTIVES[words.pop(0)])
        elif len(words) > 1 and words[0] == "and" and words[1] in ADJECTIVES:  # "black and white" → "schwarz-weiß"
            adjectives.append(f"{ADJECTIVES[first]}-{ADJECTIVES[words[1]]}")
            words = words[2:]
        else:
            adjectives.append(ADJECTIVES[first])
    hit = NOUNS.get(" ".join(words))
    if hit is None:
        return Phrase("n", f"Objekt „{base}“{number}")
    g, noun, upright = hit
    return Phrase(g, " ".join([a + _ENDING[g] for a in adjectives] + [noun]) + number, upright)


def _phrases(spec: TaskSpec) -> list[Phrase]:
    """Bezeichnung je Objekt; bewegte Objekte, die auf Deutsch gleich heißen ("cup"/"mug"), werden durchnummeriert."""
    out = [phrase(o.name) for o in spec.objects]
    moved: dict[str, list[int]] = {}
    for i, o in enumerate(spec.objects):
        if o.role == "moved":
            moved.setdefault(out[i].words, []).append(i)
    for words, idx in moved.items():
        if len(idx) > 1:
            for k, i in enumerate(idx):
                out[i] = Phrase(out[i].gender, f"{words} {k + 1}", out[i].upright)
    return out


def step_texts(spec: TaskSpec) -> list[StepText]:
    """Ein Satz je Schritt, in der Reihenfolge des Videos."""
    names, seen, out = _phrases(spec), set(), []
    moved = {names[i].words for i, o in enumerate(spec.objects) if o.role == "moved"}
    for k, s in enumerate(spec.steps):
        p, again = names[s.obj], " noch einmal" if s.obj in seen else ""
        seen.add(s.obj)
        if s.t_release is None:
            text = f"Die Hand nimmt {p.the}{again} und hält {p.it} am Ende des Videos noch fest."
        else:
            ref = s.goal.get("ref")
            word = {"on": "auf", "next_to": "neben"}.get(s.goal_type)
            if word is None:
                where = "an einer freien Stelle ab"
            elif ref is None:  # Beziehung erkannt, Gegenstand nicht
                where = "auf eine Unterlage" if word == "auf" else "neben einen anderen Gegenstand"
            else:
                r = names[ref]
                # Bezug heißt wie ein bewegtes Objekt, ist aber keines davon: "neben eine andere Tasse"
                where = f"{word} {r.other if spec.objects[ref].role != 'moved' and r.words in moved else r.the}"
            text = f"Die Hand nimmt {p.the}{again} und {p.puts} {p.it} {where}."
        out.append(StepText(k + 1, text, s.t_grasp, s.t_release))
    return out


def as_text(spec: TaskSpec, title: str = "") -> str:
    """Mehrzeiliger Text: Überschrift und nummerierte Schritte mit Zeiten im Video."""
    steps = step_texts(spec)
    lines = [title] if title else []
    if not steps:
        return "\n".join(lines + ["Kein vollständiger Schritt erkannt."])
    return "\n".join(lines + [f"{s.number}. {s.text} ({s.times})" for s in steps])


def save_text(spec: TaskSpec, path: str | Path, title: str = "") -> Path:
    path = Path(path)
    path.write_text(as_text(spec, title) + "\n", encoding="utf-8")
    return path


def main(folders: list[str]) -> int:
    if not folders:
        print("Aufruf: python -m vidlearn.task.language <Ordner mit *_task.json> [weitere Ordner]")
        return 2
    for folder in folders:
        for f in sorted(Path(folder).glob("*_task.json")):
            name = f.name.removesuffix("_task.json")
            spec = TaskSpec.load(f)
            save_text(spec, f.with_name(f"{name}_schritte.txt"), name)
            print(as_text(spec, name) + "\n")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    sys.exit(main(sys.argv[1:]))
