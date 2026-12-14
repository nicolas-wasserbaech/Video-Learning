"""Ehrliche Ende-zu-Ende-Zahl: Ist ein Clip ganz verstanden, und löst die Policy die Aufgabe dann auch?

Die Ausbeute (run_multistep.py, yield.json) misst nur, ob die Policy die *verstandene* Aufgabe in der nachgestellten
Szene löst – nicht, ob diese Aufgabe stimmt; Clips ohne Szene fallen dort aus dem Nenner. Hier zählt ein Clip nur,
wenn er ganz verstanden ist:
  - alle annotierten Schritte erkannt (Zahl der vollständigen Schritte = annotiert),
  - jeder Griff und jedes Ablegen innerhalb ±Toleranz (Standard 1 s),
  - jede Relation richtig, wobei frei und neben als gleich gelten (gleicher Ablageort); "Relation streng" zählt
    sie getrennt.
Ehrliche Ende-zu-Ende-Zahl = Mittel über alle Clips von (Policy-Erfolg, wenn ganz verstanden, sonst 0); ein Clip
ohne nachgestellte Szene zählt als 0. Dazu der Verlust-Trichter und je Clip die Stufe, an der er scheitert.

Eingaben: CSV-Bericht von evaluate_videos.py (data/eval/*_report_*.csv) und optional yield.json eines
run_multistep.py-Laufs auf denselben TaskSpecs (--tasks-dir des Berichts).

Beispiel:
  python scripts/end_to_end.py ^
      --set Training data/eval/train_report_20261204_202211.csv data/experiments/20261206_170846/yield.json ^
      --set T1-T23 data/eval/test_report_20261204_202457.csv data/experiments/20261206_173419/yield.json ^
      --set "Set B" data/eval/setb_report_20261204_202946.csv data/experiments/20261206_175823/yield.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from vidlearn.paths import DATA_DIR
from vidlearn.video.evaluation import (E2E_TOL, GOAL_DE, ClipVerdict, attach_yield, clips_from_csv, funnel,
                                      parse_goals, physical_goals)  # fmt: skip


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.0f} %"


def overview_row(name: str, f: dict) -> str:
    n = f["n"]
    return (f"| {name} | {n} | {f['steps']} | {f['times']} | **{f['understood']}** | {f['understood_strict']} | "
            f"{f.get('with_scene', '–')} | {pct(f.get('yield_reported'))} | {pct(f.get('yield_all'))} | "
            f"{pct(f.get('policy_understood'))} | **{pct(f.get('end_to_end'))}** |")  # fmt: skip


def worst_error(v: ClipVerdict) -> str:
    errs = [e for s in v.steps for e in (s.err_grasp, s.err_release)]
    if any(e is None for e in errs):
        return "fehlt"
    e = max(errs, key=abs)
    return f"{e:+.1f} s"


def relation_cell(v: ClipVerdict) -> str:
    out = []
    for k, s in enumerate(v.steps):
        g = parse_goals(s.goal)
        if g is None or (s.goal_detected is not None and s.goal_detected in g):
            continue
        det = GOAL_DE.get(s.goal_detected, s.goal_detected)
        ann = "/".join(GOAL_DE.get(x, x) for x in sorted(g))
        physical_ok = s.goal_detected is not None and physical_goals({s.goal_detected}) <= physical_goals(g)
        txt = f"#{k + 1} {ann} → {det}"
        out.append(txt if physical_ok else f"**{txt}**")
    return ", ".join(out) or "ok"


def clip_rows(verdicts: list[ClipVerdict]) -> list[str]:
    lines = ["| Clip | Schritte erkannt / annotiert | größter Zeitfehler | Relation (fett = auch physisch falsch) | "
             "Videobahn | Policy | scheitert an |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for v in verdicts:
        rep = "–" if v.replay is None else ("ja" if v.replay else "nein")
        stage = v.stage if v.stage != "verstanden" else f"– (Ende-zu-Ende {pct(v.end_to_end)})"
        lines.append(f"| {v.name} | {'–' if v.n_detected is None else v.n_detected} / {len(v.steps)} | {worst_error(v)} | "
                     f"{relation_cell(v)} | {rep} | {pct(v.policy)} | {stage} |")  # fmt: skip
    return lines


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", nargs="+", required=True, metavar=("NAME", "BERICHT"),
                    help="NAME BERICHT.csv [AUSBEUTE yield.json] – mehrfach für mehrere Sets")
    ap.add_argument("--toleranz", type=float, default=E2E_TOL, help="Toleranz für Greifen und Ablegen [s]")
    ap.add_argument("--out", type=Path, help="Markdown-Datei (Standard: data/eval/e2e_<zeit>.md)")
    args = ap.parse_args()

    sets = []
    for item in args.set:
        if len(item) not in (2, 3):
            ap.error(f"--set erwartet NAME BERICHT [AUSBEUTE], bekommen: {item}")
        name, report = item[0], Path(item[1])
        verdicts = clips_from_csv(report, tol=args.toleranz)
        if len(item) == 3:
            attach_yield(verdicts, json.loads(Path(item[2]).read_text(encoding="utf-8")))
        sets.append((name, item[1:], verdicts, funnel(verdicts)))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    lines = [f"# Ende-zu-Ende {stamp}", "",
             f"Ein Clip gilt als **ganz verstanden**, wenn alle annotierten Schritte erkannt sind, jeder Griff und jedes "
             f"Ablegen innerhalb ±{args.toleranz:g} s liegt und jede Relation stimmt (frei = neben, weil der Ablageort "
             f"derselbe ist; \"Relation streng\" trennt sie). **Ehrlich Ende-zu-Ende** = Mittel über alle Clips von "
             f"Policy-Erfolg, wenn ganz verstanden, sonst 0 (Clip ohne Szene = 0). Die berichtete Ausbeute zählt nur "
             f"Clips mit Szene und prüft das Verstehen nicht.", "",
             "| Set | Clips | Schritte richtig | + Zeiten | + Relation (= verstanden) | Relation streng | mit Szene | "
             "Ausbeute (berichtet) | Ausbeute alle Clips | Policy in verstandenen | ehrlich Ende-zu-Ende |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, _, _, f in sets:
        lines.append(overview_row(name, f))
    lines.append("")
    for name, files, verdicts, f in sets:
        lines += [f"## {name}", "", "Quellen: " + " · ".join(files), ""] + clip_rows(verdicts) + [""]
        stages = {}
        for v in verdicts:
            stages[v.stage] = stages.get(v.stage, 0) + 1
        lines.append("Scheitert an: " + ", ".join(f"{k} {n}" for k, n in sorted(stages.items(), key=lambda x: -x[1])))
        lines.append("")
    out = args.out or DATA_DIR / "eval" / f"e2e_{stamp}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    for name, _, _, f in sets:
        print(f"{name}: verstanden {f['understood']}/{f['n']} (Schritte {f['steps']}, + Zeiten {f['times']}, "
              f"streng {f['understood_strict']}) | Ausbeute berichtet {pct(f.get('yield_reported'))}, "
              f"alle Clips {pct(f.get('yield_all'))} | ehrlich Ende-zu-Ende {pct(f.get('end_to_end'))}")  # fmt: skip
    print(f"Bericht: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
