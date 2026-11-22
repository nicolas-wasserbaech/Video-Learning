"""Auswertung gegen von Hand annotierte Zeitpunkte (Evaluations-Set).

Annotationen: Tabelle mit einer Zeile pro Video (erste Spalte = Videoname ohne Endung) und Spalten
"Aufnahme" (Greifen) und "Ablage" (Loslassen), optional "Label"/"Prompt" (Objektbegriffe, englisch, kommagetrennt)
und "Ziel" (Zielrelation: "frei", "neben <Objekt>", "auf <Objekt>"). Spaltennamen werden am Anfang erkannt
("Aufnahme 1. Lauf / 2. Lauf" = Aufnahme). Mehrere Durchgänge (Schritte) eines Videos: Zeiten in einer Zelle mit
"/" getrennt ("00:02.91 / 00:10.42") oder mehrere Zeilen mit demselben Videonamen.
Unterstützt Excel-XML-Tabellen ("XML-Kalkulationstabelle 2003", .xml) und CSV (Trennzeichen ; oder ,).
Zeiten als mm:ss.hh (z. B. 00:04.04 = 4,04 s), hh:mm:ss.hh oder Sekunden.
"""

from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GRASP_NAMES = ("aufnahme", "greifen", "grasp", "pick", "pickup")
RELEASE_NAMES = ("ablage", "ablegen", "loslassen", "release", "place")
PROMPT_NAMES = ("prompt", "label", "objekt", "object")
GOAL_NAMES = ("ziel", "relation", "goal")


def parse_goal(text) -> str | None:
    """'frei' → free, 'neben Maus' → next_to, 'auf blauer Würfel' → on; leer → None."""
    s = str(text or "").strip().lower()
    if not s:
        return None
    first = s.split()[0]
    if first in ("frei", "free", "-", "keins", "keine"):
        return "free"
    if first in ("neben", "next", "next_to", "bei", "an"):
        return "next_to"
    if first in ("auf", "on", "oben"):
        return "on"
    raise ValueError(f"Zielrelation nicht lesbar: {text!r} (erwartet: frei | neben <Objekt> | auf <Objekt>)")


@dataclass
class AnnStep:
    grasp: float | None
    release: float | None
    goal: str | None = None  # Freitext, z. B. "neben Maus"

    @property
    def goal_type(self) -> str | None:
        return parse_goal(self.goal)


@dataclass
class Annotation:
    name: str
    grasp: float | None  # erster Schritt
    release: float | None
    prompt: str | None = None
    goal: str | None = None
    steps: list[AnnStep] = field(default_factory=list)  # alle Schritte (mindestens der erste)

    @property
    def goal_type(self) -> str | None:
        return parse_goal(self.goal)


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

    cg, cr, cp, cz = col(GRASP_NAMES), col(RELEASE_NAMES), col(PROMPT_NAMES), col(GOAL_NAMES)
    if cg is None or cr is None:
        raise ValueError(f"Spalten 'Aufnahme' und 'Ablage' nicht gefunden (Kopfzeile: {rows[0]})")
    out: dict[str, Annotation] = {}
    for r in rows[1:]:
        if not r or not r[0].strip():
            continue
        get = lambda i: r[i] if i is not None and i < len(r) else None  # noqa: E731
        name = Path(r[0].strip()).stem
        prompt = (get(cp) or "").strip() or None
        goals = [g.strip() or None for g in (get(cz) or "").split("/")]
        for g in goals:
            parse_goal(g)  # früh melden, wenn unlesbar
        tg, tr = times(get(cg)), times(get(cr))
        if len(tg) != len(tr):
            raise ValueError(f"{name}: {len(tg)} Aufnahme- aber {len(tr)} Ablagezeiten")
        steps = [AnnStep(a, b, goals[k] if k < len(goals) else None) for k, (a, b) in enumerate(zip(tg, tr))]
        if name in out:  # weitere Zeile desselben Videos = weitere Schritte
            out[name].steps += steps
            out[name].prompt = out[name].prompt or prompt
        else:
            out[name] = Annotation(name, steps[0].grasp, steps[0].release, prompt, steps[0].goal, steps)
    return out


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

    @property
    def goal_correct(self) -> bool | None:
        a = self.annotation.goal_type
        return None if a is None or self.goal_detected is None else a == self.goal_detected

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
    st = [r.steps_detected == len(r.annotation.steps) for r in rows if r.steps_detected is not None and r.annotation.steps]
    out["steps"] = {"n": len(st), "correct": int(sum(st)), "accuracy": float(np.mean(st)) if st else None}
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
        lines.append(
            f"| {r.name} | {_fmt(r.annotation.grasp)} | {_fmt(r.t_grasp)} | {_fmt(r.err_grasp, signed=True)} "
            f"| {_fmt(r.annotation.release)} | {_fmt(r.t_release)} | {_fmt(r.err_release, signed=True)} "
            f"| {r.annotation.goal or '–'} | {GOAL_DE.get(r.goal_detected, r.goal_detected)} | {sim} | {r.note} |"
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
    if ss.get("n"):
        lines.append(f"- **Schrittanzahl (Verstehen):** {ss['correct']}/{ss['n']} Videos richtig")
    lines += ["", "Δ = erkannt − annotiert (positiv = zu spät). Mehrschritt-Videos: eine Zeile je Schritt (#1, #2, …)."]
    return "\n".join(lines)
