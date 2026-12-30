"""Auswertung gegen von Hand annotierte Zeitpunkte (Evaluations-Set).

Annotationen: Tabelle mit einer Zeile pro Video (erste Spalte = Videoname ohne Endung) und Spalten
"Aufnahme" (Greifen) und "Ablage" (Loslassen), optional "Label"/"Prompt" (Objektbegriffe, englisch, kommagetrennt),
"Ziel" (Zielrelation: "frei", "neben <Objekt>", "auf <Objekt>") und "Schnitt" (Anzahl Schnitte/Perspektivwechsel).
Spaltennamen werden am Anfang erkannt ("Aufnahme 1. Lauf / 2. Lauf" = Aufnahme). Mehrere Durchgänge (Schritte)
eines Videos: Zeiten in einer Zelle mit "/" getrennt ("00:02.91 / 00:10.42") oder mehrere Zeilen mit demselben
Videonamen. Label und Ziel ebenso je Schritt mit "/" getrennt ("rubics cube / blue rubics cube"); ein einzelner
Eintrag gilt für alle Schritte (dasselbe Objekt mehrmals bewegt).
Unterstützt Excel-XML-Tabellen ("XML-Kalkulationstabelle 2003", .xml) und CSV (Trennzeichen ; oder ,).
Zeiten als mm:ss.hh (z. B. 00:04.04 = 4,04 s), hh:mm:ss.hh oder Sekunden.
"""

from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

GRASP_NAMES = ("aufnahme", "greifen", "grasp", "pick", "pickup")
RELEASE_NAMES = ("ablage", "ablegen", "loslassen", "release", "place")
PROMPT_NAMES = ("prompt", "label", "objekt", "object")
GOAL_NAMES = ("ziel", "relation", "goal")
CUT_NAMES = ("schnitt", "schnitte", "cuts", "perspektivwechsel")
REMARK_NAMES = ("besonderheiten", "besonderheit", "bemerkung", "anmerkung", "notes", "remarks")


def parse_goal(text) -> str | None:
    """'frei' → free, 'neben Maus' / 'vor bzw. neben X' → next_to, 'auf blauer Würfel' → on; leer → None.
    Lageangaben wie vor/hinter/links/rechts zählen als "neben", "in X" (Steckzylinder in der Fassung) als "auf" (die
    TaskSpec kennt nur frei / neben / auf)."""
    s = str(text or "").strip().lower()
    if not s:
        return None
    first = s.split()[0]
    if first in ("frei", "free", "-", "keins", "keine"):
        return "free"
    if first in ("neben", "next", "next_to", "bei", "an", "vor", "hinter", "links", "rechts", "beside", "near"):
        return "next_to"
    if first in ("auf", "on", "oben", "in", "into"):
        return "on"
    raise ValueError(f"Zielrelation nicht lesbar: {text!r} (erwartet: frei | neben <Objekt> | auf/in <Objekt>)")


def parse_goals(text) -> set[str] | None:
    """Alle Relationen eines Ziels, mit "," getrennt: "neben Orange, auf Schneidebrett" → {next_to, on} (jede davon
    zählt als richtig); Teile ohne Relationswort ("neben Schwamm, Küchenschwamm") gehören zum vorigen. None, wenn leer
    oder kein Teil lesbar ist (unbekannt – wird nicht bewertet)."""
    out = set()
    for part in str(text or "").split(","):
        try:
            g = parse_goal(part)
        except ValueError:
            continue
        if g is not None:
            out.add(g)
    return out or None


# Bezugsnamen der Annotationen (deutsch) → Begriffe der Objekterkennung (englisch, Teilstring, klein). Gesucht wird der
# früheste Schlüssel im annotierten Namen ("Handyverpackung mit Rubics cube drauf" → Handyverpackung). Ein Bezug, den
# die Erkennung richtig findet, aber falsch benennt (T21: Verpackung als "keyboard"), zählt als falsch.
REF_TERMS = {
    "buch": ("book", "notebook"),
    "heft": ("notebook", "booklet", "book", "notepad"),
    "tasse": ("cup", "mug"),
    "teller": ("plate", "dish"),
    "schneidebrett": ("cutting board", "chopping board", "board"),
    "küchenschwamm": ("sponge", "spongy"),
    "schwamm": ("sponge", "spongy"),
    "computermaus": ("mouse",),
    "maus": ("mouse",),
    "kopfhörer": ("headphone", "headset"),
    "handyverpackung": ("phone packaging", "phone box", "packaging", "package", "mobile phone", "box"),
    "bürolocher": ("hole punch", "puncher"),
    "locher": ("hole punch", "puncher"),
    "taschenlampe": ("flashlight", "torch"),
    "orange": ("orange",),
    "sonnenbrille": ("sunglasses", "glasses"),
    "controller": ("controller", "gamepad", "joystick"),
    "würfel": ("cube", "rubik"),
    "rubics cube": ("cube", "rubik"),
    "rubik": ("cube", "rubik"),
    "cube": ("cube", "block"),  # ab hier YouTube-Clips; Farben und Größen werden nicht geprüft
    "scheibe": ("disc", "disk", "ring"),
    "zylinder": ("cylinder",),
    "quader": ("cuboid", "block", "brick"),
    "stein": ("stone", "rock", "pebble"),
    "dose": ("can", "tin"),
    "socket": ("socket", "holder", "cylinder block"),
    "feuerwehrauto": ("fire truck", "firetruck", "fire engine", "truck"),
    "erdbeere": ("strawberry",),
    "schiff": ("ship", "boat"),
    "bär": ("bear",),
}


def annotated_refs(text) -> list[tuple[str, str]]:
    """Bezüge eines annotierten Ziels als [(Relation, Name)]: "neben Orange, auf Schneidebrett" → [("next_to",
    "orange"), ("on", "schneidebrett")]; Teile ohne Relationswort ("neben Schwamm, Küchenschwamm") sind weitere Namen
    des vorigen Bezugs; "frei" hat keinen."""
    out: list[tuple[str, str]] = []
    for part in str(text or "").split(","):
        p = part.strip()
        if not p:
            continue
        try:
            g = parse_goal(p)
        except ValueError:
            g = None
        if g is None:
            if out:
                out.append((out[-1][0], p.lower()))
        elif g != "free":
            words = p.split(None, 1)
            out.append((g, words[1].lower() if len(words) > 1 else ""))
    return out


def ref_matches(name: str, detected) -> bool | None:
    """Passt der erkannte Bezugsname (englisch) zum annotierten (deutsch)? None, wenn der annotierte Name unbekannt
    ist (REF_TERMS ergänzen). "blau…" verlangt "blue", "bunt…" verbietet es (zwei Würfel in Video_16–19)."""
    s = str(name).lower()
    hits = [(s.find(k), -len(k), k) for k in REF_TERMS if k in s]
    if not hits:
        return None
    d = str(detected or "").lower()
    if ("blau" in s and "blue" not in d) or ("bunt" in s and "blue" in d):
        return False
    return any(t in d for t in REF_TERMS[min(hits)[2]])


@dataclass
class AnnStep:
    grasp: float | None
    release: float | None
    goal: str | None = None  # Freitext, z. B. "neben Maus"
    label: str | None = None  # Objektbegriffe dieses Schritts (englisch, kommagetrennt)

    @property
    def goal_type(self) -> str | None:
        """Relation für Anzeige/Zusammenfassung (bei mehreren: auf vor neben vor frei); alle erlaubten: goal_types."""
        g = parse_goals(self.goal)
        return None if not g else next(r for r in ("on", "next_to", "free") if r in g)

    @property
    def goal_types(self) -> set[str] | None:
        return parse_goals(self.goal)


@dataclass
class Annotation:
    name: str
    grasp: float | None  # erster Schritt
    release: float | None
    prompt: str | None = None
    goal: str | None = None
    steps: list[AnnStep] = field(default_factory=list)  # alle Schritte (mindestens der erste)
    cuts: int | None = None  # annotierte Anzahl Schnitte / Perspektivwechsel
    remark: str | None = None  # Spalte "Besonderheiten" (Freitext, z. B. "Schnitte zeitverzögert")

    @property
    def goal_type(self) -> str | None:
        g = parse_goals(self.goal)
        return None if not g else next(r for r in ("on", "next_to", "free") if r in g)

    @property
    def goal_types(self) -> set[str] | None:
        return parse_goals(self.goal)

    @property
    def objects(self) -> list[str]:
        """Verschiedene Objekt-Labels in der Reihenfolge ihres ersten Auftretens (ein Eintrag je Objekt)."""
        out: list[str] = []
        for st in self.steps:
            lab = (st.label or self.prompt or "").strip()
            if lab and lab.lower() not in [o.lower() for o in out]:
                out.append(lab)
        return out


def parse_time(text) -> float | None:
    """'00:04.04' → 4.04, '01:02:03.5' → 3723.5, '4.2' / '4,2' → 4.2; leer → None."""
    if text is None:
        return None
    s = str(text).strip().replace(",", ".")
    if not s:
        return None
    parts = s.split(":")
    if not all(re.fullmatch(r"\d+(\.\d+)?", p) for p in parts):
        raise ValueError(f"Zeitangabe nicht lesbar: {text!r}")
    value = 0.0
    for p in parts:
        value = value * 60 + float(p)
    return value


def _rows_from_spreadsheet_xml(path: Path) -> list[list[str]]:
    ns = {"ss": "urn:schemas-microsoft-com:office:spreadsheet"}
    root = ET.parse(path).getroot()
    table = root.find(".//ss:Worksheet/ss:Table", ns)
    if table is None:
        raise ValueError(f"Keine Tabelle in {path}")
    rows = []
    for row in table.findall("ss:Row", ns):
        cells: dict[int, str] = {}
        col = 0
        for cell in row.findall("ss:Cell", ns):
            idx = cell.get(f"{{{ns['ss']}}}Index")
            if idx is not None:
                col = int(idx) - 1
            data = cell.find("ss:Data", ns)
            cells[col] = (data.text or "") if data is not None else ""
            col += 1
        rows.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
    return rows


def _rows_from_csv(path: Path) -> list[list[str]]:
    text = path.read_text(encoding="utf-8-sig")
    dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=";,\t")
    return [row for row in csv.reader(text.splitlines(), dialect)]


def load_annotations(path: str | Path) -> dict[str, Annotation]:
    path = Path(path)
    rows = _rows_from_spreadsheet_xml(path) if path.suffix.lower() == ".xml" else _rows_from_csv(path)
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return {}
    header = [c.strip().lower() for c in rows[0]]

    def col(names) -> int | None:  # Spaltenname beginnt mit einem der Begriffe ("Aufnahme 1. Lauf / 2. Lauf")
        return next((i for i, h in enumerate(header) if h.split(" ")[0] in names), None)

    def times(text) -> list[float | None]:
        return [parse_time(t) for t in str(text or "").split("/")] if text and str(text).strip() else [None]

    def per_step(text, n: int) -> list[str | None]:
        """'a / b / c' → je Schritt ein Eintrag; ein einzelner Eintrag gilt für alle Schritte."""
        parts = [x.strip() or None for x in str(text or "").split("/")]
        if len(parts) == 1:
            return parts * n
        return [parts[k] if k < len(parts) else None for k in range(n)]

    cg, cr, cp, cz, cc = col(GRASP_NAMES), col(RELEASE_NAMES), col(PROMPT_NAMES), col(GOAL_NAMES), col(CUT_NAMES)
    cb = col(REMARK_NAMES)
    if cg is None or cr is None:
        raise ValueError(f"Spalten 'Aufnahme' und 'Ablage' nicht gefunden (Kopfzeile: {rows[0]})")
    out: dict[str, Annotation] = {}
    for r in rows[1:]:
        if not r or not r[0].strip():
            continue
        get = lambda i: r[i] if i is not None and i < len(r) else None  # noqa: E731
        name = Path(r[0].strip()).stem
        prompt = " ".join((get(cp) or "").split()) or None
        tg, tr = times(get(cg)), times(get(cr))
        if len(tg) != len(tr):
            raise ValueError(f"{name}: {len(tg)} Aufnahme- aber {len(tr)} Ablagezeiten")
        goals, labels = per_step(get(cz), len(tg)), per_step(prompt, len(tg))
        for g in goals:
            if g and parse_goals(g) is None:  # nicht abbrechen: unbekannt, wird nicht bewertet
                print(f"  Hinweis: Ziel '{g}' von {name} nicht lesbar (frei | neben X | auf X) – nicht bewertet")
        cut_text = (get(cc) or "").strip()
        cuts = int(float(cut_text)) if re.fullmatch(r"\d+(\.0*)?", cut_text) else None
        remark = " ".join((get(cb) or "").split()) or None
        steps = [AnnStep(a, b, goals[k], labels[k]) for k, (a, b) in enumerate(zip(tg, tr))]
        if name in out:  # weitere Zeile desselben Videos = weitere Schritte
            out[name].steps += steps
            out[name].prompt = out[name].prompt or prompt
        else:
            out[name] = Annotation(name, steps[0].grasp, steps[0].release, prompt, steps[0].goal, steps, cuts, remark)
    return out


HEADER = ("Video", "Aufnahme 1.Lauf / 2. Lauf / 3. Lauf", "Ablage 1. Lauf / 2. Lauf / 3. Lauf", "Label", "Ziel 1 / Ziel 2 / Ziel 3",
          "Schnitt / Perspektivwechsel", "Besonderheiten")  # fmt: skip
WIDTHS = (160, 289, 252, 160, 420, 140, 300)
_WORKBOOK = """<?xml version="1.0" encoding="UTF-8"?>
<?mso-application progid="Excel.Sheet"?>
<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet" xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">
 <Styles>
  <Style ss:ID="Default" ss:Name="Normal"><Alignment ss:Vertical="Bottom"/></Style>
  <Style ss:ID="text"><NumberFormat ss:Format="@"/></Style>
  <Style ss:ID="kopf"><Font ss:Bold="1"/></Style>
 </Styles>
 <Worksheet ss:Name="Tabelle1">
  <Table>
%s
  </Table>
 </Worksheet>
</Workbook>
"""


def format_time(t: float | None) -> str:
    """Gegenstück zu parse_time: 4.04 → '00:04.04', None → ''."""
    if t is None:
        return ""
    c = int(round(float(t) * 100))
    return f"{c // 6000:02d}:{c // 100 % 60:02d}.{c % 100:02d}"


def annotation_table(anns) -> str:
    """Annotationen als Excel-Tabelle (XML-Kalkulationstabelle 2003), dasselbe Format wie die von Hand gepflegten: load_annotations liest sie
    unverändert zurück. "/" trennt Schritte und kann deshalb in keinem Namen stehen."""
    from xml.sax.saxutils import escape

    def one(text) -> str:
        return " ".join(str(text or "").replace("/", " ").split())

    def cell(value, style: str) -> str:
        kind = "Number" if isinstance(value, int) else "String"
        return f'    <Cell ss:StyleID="{style}"><Data ss:Type="{kind}">{escape(str(value))}</Data></Cell>'

    rows = [[*HEADER]]
    for a in anns:
        labels = [one(s.label or a.prompt) for s in a.steps]
        rows.append([a.name, " / ".join(format_time(s.grasp) for s in a.steps), " / ".join(format_time(s.release) for s in a.steps),
                     labels[0] if len(set(labels)) == 1 else " / ".join(labels), " / ".join(one(s.goal) for s in a.steps),
                     "" if a.cuts is None else int(a.cuts), " ".join(str(a.remark or "").split())])  # fmt: skip
    out = [f'   <Column ss:StyleID="text" ss:AutoFitWidth="0" ss:Width="{w}"/>' for w in WIDTHS]
    for i, r in enumerate(rows):
        out += ["   <Row>", *(cell(v, "text" if i else "kopf") for v in r), "   </Row>"]
    return _WORKBOOK % "\n".join(out)


@dataclass
class EvalRow:
    name: str
    annotation: Annotation
    t_grasp: float | None
    t_release: float | None
    success: bool | None
    tracking_max_mm: float | None = None
    note: str = ""
    goal_detected: str | None = None  # "free" | "next_to" | "on" (TaskSpec)
    steps_detected: int | None = None
    obj_correct: bool | None = None  # Mehrere Objekte: richtiges Objekt in diesem Schritt (Label-Gruppe)
    ref_detected: str | None = None  # Name des erkannten Bezugs (TaskSpec), None = keiner

    @property
    def goal_correct(self) -> bool | None:
        a = self.annotation.goal_types  # mehrere Relationen ("neben Orange, auf Schneidebrett"): jede zählt
        return None if not a or self.goal_detected is None else self.goal_detected in a

    @property
    def ref_correct(self) -> bool | None:
        """Richtiger Bezugs-Gegenstand (einer der annotierten genügt)? Nur bei annotiertem Bezug bewertet; kein
        erkannter Bezug zählt als falsch, ein unbekannter annotierter Name wird nicht bewertet."""
        names = [n for _, n in annotated_refs(self.annotation.goal)]
        if not names or self.goal_detected is None:
            return None
        if self.ref_detected is None:
            return False
        res = [ref_matches(n, self.ref_detected) for n in names]
        if any(r is True for r in res):
            return True
        return None if all(r is None for r in res) else False

    @property
    def err_grasp(self) -> float | None:
        a = self.annotation.grasp
        return None if a is None or self.t_grasp is None else self.t_grasp - a

    @property
    def err_release(self) -> float | None:
        a = self.annotation.release
        return None if a is None or self.t_release is None else self.t_release - a


def summarize(rows: list[EvalRow], tolerance: float = 0.5) -> dict:
    """Mittlerer absoluter Fehler, Verzerrung (positiv = zu spät), Maximum, Trefferquote innerhalb ±tolerance s."""
    out = {"n": len(rows), "tolerance_s": tolerance}
    for key in ("grasp", "release"):
        e = np.array([getattr(r, f"err_{key}") for r in rows if getattr(r, f"err_{key}") is not None], float)
        missing = sum(getattr(r, f"err_{key}") is None for r in rows)
        out[key] = {
            "mae": float(np.mean(np.abs(e))) if len(e) else None,
            "bias": float(np.mean(e)) if len(e) else None,
            "max_abs": float(np.max(np.abs(e))) if len(e) else None,
            "within_tol": float(np.mean(np.abs(e) <= tolerance)) if len(e) else None,
            "missing": missing,
        }
    s = [r.success for r in rows if r.success is not None]
    out["sim_success"] = float(np.mean(s)) if s else None
    g = [r.goal_correct for r in rows if r.goal_correct is not None]
    out["goal"] = {"n": len(g), "correct": int(sum(g)), "accuracy": float(np.mean(g)) if g else None}
    rf = [r for r in rows if r.ref_correct is not None]
    out["ref"] = {"n": len(rf), "correct": int(sum(r.ref_correct for r in rf)),
                  "missing": int(sum(r.ref_detected is None for r in rf)),
                  "accuracy": float(np.mean([r.ref_correct for r in rf])) if rf else None}  # fmt: skip
    st = [r.steps_detected == len(r.annotation.steps) for r in rows if r.steps_detected is not None and r.annotation.steps]
    out["steps"] = {"n": len(st), "correct": int(sum(st)), "accuracy": float(np.mean(st)) if st else None}
    ob = [r.obj_correct for r in rows if r.obj_correct is not None]
    out["objects"] = {"n": len(ob), "correct": int(sum(ob)), "accuracy": float(np.mean(ob)) if ob else None}
    out["clips"] = funnel(clips_from_rows(rows))
    return out


# ------------------------------------------------------------------ Ende-zu-Ende: ist der Clip ganz verstanden?
# Die Ausbeute (run_multistep.py) misst, ob die Policy die *verstandene* Aufgabe in der nachgestellten Szene löst –
# nicht, ob diese Aufgabe stimmt. Die ehrliche Ende-zu-Ende-Zahl zählt einen Clip nur, wenn er ganz verstanden ist
# (alle Schritte, Zeitpunkte, Relationen), und rechnet Clips ohne Szene als 0.
E2E_TOL = 1.0  # s – Greifen und Ablegen je Schritt (Kontaktzeitpunkte; die feine Trefferquote bleibt ±0,5 s)


def physical_goals(goals) -> set[str]:
    """frei und neben gelten physikalisch als gleich: Der Ablageort ist derselbe, es fehlt nur ein Bezug bzw. es steht
    einer zu viel in der Szene. „auf“ ist ein anderer Endzustand (das Objekt liegt oben)."""
    return {"free" if g == "next_to" else g for g in goals}


@dataclass
class ClipStep:
    err_grasp: float | None  # erkannt − annotiert [s], None = nicht erkannt
    err_release: float | None
    goal: str | None  # annotiertes Ziel (Freitext)
    goal_detected: str | None  # "free" | "next_to" | "on"


@dataclass
class ClipVerdict:
    """Urteil über einen Clip: Schritte vollständig, Zeitpunkte innerhalb ±tol, Relationen (physisch bzw. streng);
    dazu Videobahn und Ausbeute (mittlerer Policy-Erfolg in der nachgestellten Szene, None = keine Szene)."""

    name: str
    steps: list[ClipStep]
    n_detected: int | None  # erkannte vollständige Schritte (TaskSpec), None = Fehler/unbekannt
    replay: bool | None = None
    policy: float | None = None
    tol: float = E2E_TOL
    has_yield: bool = False  # Ausbeute angehängt (attach_yield) – erst dann heißt policy None "keine Szene"

    @property
    def steps_ok(self) -> bool:
        return self.n_detected == len(self.steps)

    @property
    def times_ok(self) -> bool:
        return all(e is not None and abs(e) <= self.tol for s in self.steps for e in (s.err_grasp, s.err_release))

    def _relation_ok(self, physical: bool) -> bool:
        for s in self.steps:
            g = parse_goals(s.goal)
            if g is None:  # unbekannt / nicht annotiert – nicht bewertet
                continue
            if s.goal_detected is None:
                return False
            if physical and not (physical_goals({s.goal_detected}) <= physical_goals(g)):
                return False
            if not physical and s.goal_detected not in g:
                return False
        return True

    @property
    def relation_ok(self) -> bool:
        return self._relation_ok(physical=True)

    @property
    def relation_strict_ok(self) -> bool:
        return self._relation_ok(physical=False)

    @property
    def understood(self) -> bool:
        return self.steps_ok and self.times_ok and self.relation_ok

    @property
    def stage(self) -> str:
        """Erste Stufe, an der der Clip scheitert (Verlust-Trichter)."""
        if not self.steps_ok:
            return "Schritte"
        if not self.times_ok:
            return "Zeiten"
        if not self.relation_ok:
            return "Relation"
        if self.has_yield and self.policy is None:
            return "keine Szene"
        return "verstanden"

    @property
    def end_to_end(self) -> float:
        """Policy-Erfolg, wenn der Clip ganz verstanden ist, sonst 0 (keine Szene = 0)."""
        return float(self.policy) if self.understood and self.policy is not None else 0.0


def _clip_name(row_name: str) -> str:
    return row_name.split(" #")[0]


def clips_from_rows(rows: list[EvalRow], tol: float = E2E_TOL) -> list[ClipVerdict]:
    """Zeilen der Auswertung (Mehrschritt: eine je Schritt, "Name #k") → ein Urteil je Clip."""
    out: dict[str, ClipVerdict] = {}
    for r in rows:
        name = _clip_name(r.name)
        if name not in out:  # erste Zeile trägt Schrittzahl und Simulationsergebnis
            out[name] = ClipVerdict(name, [], r.steps_detected, r.success, tol=tol)
        out[name].steps.append(ClipStep(r.err_grasp, r.err_release, r.annotation.goal, r.goal_detected))
    return list(out.values())


def _num(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def clips_from_csv(path: str | Path, tol: float = E2E_TOL) -> list[ClipVerdict]:
    """Wie clips_from_rows, aber aus dem CSV-Bericht von evaluate_videos.py. Ältere Berichte ohne Spalte
    "schritte_erkannt": Zahl aus dem Hinweis "N Greifphasen", sonst die Zeilen mit erkanntem Ablegen."""
    groups: dict[str, list[dict]] = {}
    for r in csv.DictReader(Path(path).read_text(encoding="utf-8").splitlines(), delimiter=";"):
        groups.setdefault(_clip_name(r["video"]), []).append(r)
    out = []
    for name, rs in groups.items():
        first = rs[0]
        if first.get("schritte_erkannt") not in (None, ""):
            n_det = int(float(first["schritte_erkannt"]))
        elif (first.get("hinweis") or "").startswith("Fehler"):
            n_det = None
        else:
            m = re.search(r"(\d+) Greifphasen", first.get("hinweis") or "")
            n_det = int(m.group(1)) if m else sum(1 for r in rs if (r.get("ablage_erkannt") or "").strip())
        sim = {"True": True, "False": False}.get(first.get("simulation_erfolg") or "")
        steps = [ClipStep(_num(r["delta_aufnahme"]), _num(r["delta_ablage"]), r.get("ziel_annotiert") or None,
                          r.get("ziel_erkannt") or None) for r in rs]  # fmt: skip
        out.append(ClipVerdict(name, steps, n_det, sim, tol=tol))
    return out


def attach_yield(verdicts: list[ClipVerdict], yield_rows: list[dict]) -> list[ClipVerdict]:
    """Ausbeute aus yield.json (run_multistep.py) je Clip eintragen (Name = Videoname der TaskSpec); Clips ohne
    Eintrag haben keine nachgestellte Szene (policy None)."""
    by_name = {y["video"]: y for y in yield_rows}
    for v in verdicts:
        v.has_yield = True
        y = by_name.get(v.name)
        if y is not None:
            v.policy = float(np.mean(y["policy"]))
            if y.get("replay") is not None:
                v.replay = bool(y["replay"])
    return verdicts


def funnel(verdicts: list[ClipVerdict]) -> dict:
    """Verlust-Trichter: Clips → Schritte richtig → + Zeiten → + Relation (= verstanden); mit Ausbeute zusätzlich die
    berichtete Ausbeute (nur Clips mit Szene), die Ausbeute über alle Clips und die ehrliche Ende-zu-Ende-Zahl."""
    n = len(verdicts)
    out = {"n": n,
           "steps": sum(v.steps_ok for v in verdicts),
           "times": sum(v.steps_ok and v.times_ok for v in verdicts),
           "understood": sum(v.understood for v in verdicts),
           "understood_strict": sum(v.steps_ok and v.times_ok and v.relation_strict_ok for v in verdicts),
           "tol": verdicts[0].tol if verdicts else E2E_TOL}  # fmt: skip
    pol = [v.policy for v in verdicts if v.policy is not None]
    if pol:
        out["with_scene"] = len(pol)
        out["yield_reported"] = float(np.mean(pol))
        out["yield_all"] = float(sum(pol) / n)
        out["end_to_end"] = float(np.mean([v.end_to_end for v in verdicts]))
        out["policy_understood"] = (float(np.mean([v.policy for v in verdicts if v.understood and v.policy is not None]))
                                    if any(v.understood and v.policy is not None for v in verdicts) else None)  # fmt: skip
    return out


GOAL_DE = {"free": "frei", "next_to": "neben", "on": "auf", None: "–"}


def _fmt(x, digits=2, signed=False) -> str:
    if x is None:
        return "–"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def format_markdown(rows: list[EvalRow], summary: dict) -> str:
    lines = [
        "| Video | Aufnahme annotiert | erkannt | Δ [s] | Ablage annotiert | erkannt | Δ [s] | Ziel annotiert | erkannt "
        "| Simulation | Hinweis |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        sim = "–" if r.success is None else ("Erfolg" if r.success else "**gescheitert**")
        ok = r.ref_correct
        if ok is not None or r.ref_detected:  # erkannter Bezug in den Hinweis (Spalte "erkannt" bleibt die Relation)
            ref = f"Bezug '{r.ref_detected}'" if r.ref_detected else "kein Bezug"
            ref += "" if ok is None else (" richtig" if ok else " **falsch**")
            r = replace(r, note="; ".join(x for x in (ref, r.note) if x))
        lines.append(
            f"| {r.name} | {_fmt(r.annotation.grasp)} | {_fmt(r.t_grasp)} | {_fmt(r.err_grasp, signed=True)} "
            f"| {_fmt(r.annotation.release)} | {_fmt(r.t_release)} | {_fmt(r.err_release, signed=True)} "
            f"| {r.annotation.goal or '–'} | {GOAL_DE.get(r.goal_detected, r.goal_detected)} | {sim} | "
            f"{(('Objekt richtig' if r.obj_correct else '**falsches Objekt**') + ('; ' if r.note else '')) if r.obj_correct is not None else ''}{r.note} |"
        )
    g, rl = summary["grasp"], summary["release"]
    tol = summary["tolerance_s"]
    lines += [
        "",
        f"- **Aufnahme:** mittlerer Fehler {_fmt(g['mae'])} s, Verzerrung {_fmt(g['bias'], signed=True)} s, "
        f"max. {_fmt(g['max_abs'])} s, innerhalb ±{tol} s: {_fmt((g['within_tol'] or 0) * 100, 0)} %",
        f"- **Ablage:** mittlerer Fehler {_fmt(rl['mae'])} s, Verzerrung {_fmt(rl['bias'], signed=True)} s, "
        f"max. {_fmt(rl['max_abs'])} s, innerhalb ±{tol} s: {_fmt((rl['within_tol'] or 0) * 100, 0)} %",
        f"- **Simulation:** {_fmt((summary['sim_success'] or 0) * 100, 0)} % erfolgreich ({summary['n']} Zeilen)",
    ]
    gs, ss = summary.get("goal", {}), summary.get("steps", {})
    if gs.get("n"):
        lines.append(f"- **Zielrelation (Verstehen):** {gs['correct']}/{gs['n']} richtig erkannt")
    rs = summary.get("ref", {})
    if rs.get("n"):
        lines.append(f"- **Bezug (Verstehen, annotierter Gegenstand):** {rs['correct']}/{rs['n']} richtig "
                     f"({rs['missing']} ohne erkannten Bezug)")  # fmt: skip
    if ss.get("n"):
        lines.append(f"- **Schrittanzahl (Verstehen):** {ss['correct']}/{ss['n']} Videos richtig")
    os_ = summary.get("objects", {})
    if os_.get("n"):
        lines.append(f"- **Objekt je Schritt (Verstehen, mehrere Objekte):** {os_['correct']}/{os_['n']} richtig")
    cl = summary.get("clips", {})
    if cl.get("n"):
        lines.append(f"- **Clips ganz verstanden** (alle Schritte, Greifen und Ablegen ±{cl['tol']:g} s, Relation mit "
                     f"frei = neben): **{cl['understood']}/{cl['n']}** – Schritte richtig {cl['steps']}, dazu Zeiten "
                     f"{cl['times']}; Relation streng {cl['understood_strict']}")  # fmt: skip
    lines += ["", "Δ = erkannt − annotiert (positiv = zu spät). Mehrschritt-Videos: eine Zeile je Schritt (#1, #2, …)."]
    return "\n".join(lines)
