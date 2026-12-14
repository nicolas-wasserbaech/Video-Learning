"""Datensteuerung: Fähigkeitsdaten gezielt dort erzeugen, wo die Policies eines Laufs uneinig sind.

Ablauf:
  1. Vorrat: neue Szenen aus der Mischung der Fähigkeitsdaten (skills.make_skill_jobs, Seeds ab skills.STEER_SEED0 –
     getrennt von Daten, Test, Selbstverbesserung und RL). Nur Zufallsszenen, keine Video- oder Testszenen.
  2. Bewertung: Jede Szene wird einmal von den Policies gespielt (handelnde Policy reihum, die übrigen messen die
     Uneinigkeit wie das Warnsignal, learn/ensemble.py). Zwischengespeichert in
     data/datasets/phase3_skill<v>_steuer_vorrat_<n>.json (wiederverwendet, solange Policies und Quellen gleich sind).
  3. Auswahl je Art: "uneinig" = die k Szenen mit der größten relativen Uneinigkeit (rel_max), "zufall" = k zufällige
     Szenen aus demselben Vorrat (Gegenprobe: mehr Daten allein).
  4. Demos für die gewählten Szenen wie sonst aus den Videobahnen (Übertragung, nur Erfolge ohne verschobene Nachbarn)
     → data/datasets/phase3_skill<v>_steuer_<auswahl>_<k>/. Übersicht: …_steuer_vorrat_<n>.md.

Danach trainieren und messen mit run_multistep.py --zusatzdaten <Ordner> (Fähigkeitsdaten + Zusatzdaten).

Beispiel:
  python scripts/steer_skill_data.py --policies data/experiments/20261206_132852/policies --pool 2400 --k 800
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from vidlearn.learn.datagen import find_video_sources, ground_sources, multistep_sources
from vidlearn.learn.ensemble import auc
from vidlearn.learn.policy import Policy
from vidlearn.learn.skills import (SKILL_DATA_VERSION, STEER_SEED0, STEP_SOURCES, build_jobs_dataset, job_kind,
                                   make_skill_jobs, score_skill_jobs, select_jobs, skill_sources)  # fmt: skip
from vidlearn.paths import DATA_DIR, VIDEO_OUT_DIR


def summary_lines(scored: list[dict], picks: dict[str, list[dict]], built: dict[str, list[dict]], policies) -> list[str]:
    """Übersicht je Art: Vorrat, Policy-Erfolg, Uneinigkeit, Anteil in den Auswahlen, behaltene Demos."""
    ok = [r for r in scored if r.get("rel_max") is not None]
    rel = np.array([r["rel_max"] for r in ok])
    fail = np.array([not r["success"] for r in ok])
    a = auc(rel, fail)
    lines = ["# Datensteuerung – Vorrat und Auswahl", "",
             f"Policies: {', '.join(str(p) for p in policies)}", "",
             f"Vorrat: {len(scored)} Szenen (Seeds ab {STEER_SEED0}), bewertet {len(ok)}; Policy-Erfolg "
             f"{100 * (1 - fail.mean()):.0f} %; rel_max Median {np.median(rel):.2f}, AUC rel_max gegen Fehlschlag "
             f"{'–' if a is None else f'{a:.2f}'}.", ""]  # fmt: skip
    modes = list(picks)
    head = "| Art | Vorrat | Policy-Erfolg | rel_max Median | " + " | ".join(
        f"{m}: gewählt · Demos behalten" for m in modes) + " |"
    lines += [head, "|---|---|---|---|" + "---|" * len(modes)]
    kinds = sorted({job_kind(r) for r in scored})
    pick_kind = {m: Counter(job_kind(j) for j in js) for m, js in picks.items()}
    kept_kind = {m: Counter(job_kind(r) for r in res if r["success"]) for m, res in built.items()}
    for k in kinds + ["alle"]:
        rows = ok if k == "alle" else [r for r in ok if job_kind(r) == k]
        if not rows:
            continue
        succ = np.mean([r["success"] for r in rows]) * 100
        med = np.median([r["rel_max"] for r in rows])
        cells = []
        for m in modes:
            n_pick = len(picks[m]) if k == "alle" else pick_kind[m][k]
            n_kept = sum(kept_kind.get(m, {}).values()) if k == "alle" else kept_kind.get(m, Counter())[k]
            cells.append(f"{n_pick} · {n_kept if m in built else '–'}")
        lines.append(f"| {k} | {len(rows)} | {succ:.0f} % | {med:.2f} | " + " | ".join(cells) + " |")
    lines += [""]
    for m, js in picks.items():
        seeds = {j["seed"] for j in js}
        sel = [r for r in ok if r["seed"] in seeds]
        lines.append(f"- **{m}:** {len(js)} Szenen, Policy-Erfolg darin {np.mean([r['success'] for r in sel]) * 100:.0f} %, "
                     f"rel_max Median {np.median([r['rel_max'] for r in sel]):.2f}"
                     + (f", Demos behalten {sum(r['success'] for r in built[m])}" if m in built else ""))  # fmt: skip
    return lines + [""]


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", type=Path, required=True,
                    help="Ordner mit den Fähigkeits-Policies (*.pt) eines Laufs, deren Uneinigkeit die Auswahl steuert")
    ap.add_argument("--pool", type=int, default=2400,
                    help="Würfel-Aufträge im Vorrat; dazu skills.P_PLATFORM × so viele mit Unterlage (wie die Fähigkeitsdaten)")
    ap.add_argument("--k", type=int, default=800, help="gewählte Szenen je Auswahl")
    ap.add_argument("--auswahl", default="uneinig,zufall", help="Auswahlarten, durch Komma getrennt (uneinig, zufall)")
    ap.add_argument("--workers", type=int, default=None, help="Arbeitsprozesse (Standard wie Auswertung bzw. Datenerzeugung)")
    ap.add_argument("--neu", action="store_true", help="Vorrat neu bewerten statt den Zwischenspeicher zu nutzen")
    args = ap.parse_args()
    t0 = time.time()
    policies = sorted(str(p) for p in Path(args.policies).glob("*.pt"))
    if len(policies) < 2:
        ap.error(f"mindestens zwei Policies nötig, gefunden {len(policies)} in {args.policies}")

    print("1) Quellen (Einzelschritt-Videos + Schritte der Mehrschritt-Videos aus data/from_video)")
    found = find_video_sources(VIDEO_OUT_DIR)
    paths = ground_sources(found, "pick_place")[2]
    step_paths = multistep_sources(found) if STEP_SOURCES else []
    sources, steps = skill_sources(paths, step_paths, progress=False)
    names = [s.name for s in sources]
    print(f"  {len(paths)} Videos + {len(steps)} Schritt-Quellen")
    ds_name = Policy.load(policies[0]).meta.get("dataset")
    meta_path = DATA_DIR / "datasets" / str(ds_name) / "meta.json"
    if meta_path.exists():  # Quellen müssen zu den Daten der Policies passen (sonst andere Bewegungen)
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        if sorted(m.get("videos", [])) != sorted(n for n, _ in paths) or \
                sorted(m.get("step_sources", [])) != sorted(s.name for s in steps):  # fmt: skip
            print(f"  WARNUNG: Quellen weichen von {ds_name} ab – Zusatzdaten nutzen andere Bewegungen")

    print("2) Vorrat bewerten")
    pool_file = DATA_DIR / "datasets" / f"phase3_skill{SKILL_DATA_VERSION}_steuer_vorrat_{args.pool}.json"
    key = {"policies": [str(Path(p).resolve()) for p in policies], "pool": args.pool, "seed0": STEER_SEED0,
           "sources": names}  # fmt: skip
    cached = json.loads(pool_file.read_text(encoding="utf-8")) if pool_file.exists() and not args.neu else None
    if cached and cached.get("key") == key:
        scored = cached["scored"]
        print(f"  aus {pool_file.name}: {len(scored)} Szenen")
    else:
        jobs = make_skill_jobs(args.pool, len(sources), STEER_SEED0)
        print(f"  {len(jobs)} Szenen, {len(policies)} Policies ...", flush=True)
        scored = score_skill_jobs(policies, jobs, args.workers)
        pool_file.parent.mkdir(parents=True, exist_ok=True)
        pool_file.write_text(json.dumps({"key": key, "scored": scored}, ensure_ascii=False), encoding="utf-8")
    errors = sum(r.get("rel_max") is None for r in scored)
    if errors:
        print(f"  {errors} Szenen ohne Bewertung (Fehler beim Aufbau)")

    print("3) Auswahl und Demos")
    modes = [m.strip() for m in args.auswahl.split(",") if m.strip()]
    picks = {m: select_jobs(scored, args.k, m, seed=STEER_SEED0) for m in modes}
    built = {}
    for m, js in picks.items():
        out = DATA_DIR / "datasets" / f"phase3_skill{SKILL_DATA_VERSION}_steuer_{m}_{args.k}"
        meta = {"videos": [n for n, _ in paths], "step_sources": [s.name for s in steps],
                "auswahl": {"art": m, "k": args.k, "vorrat": pool_file.name, "policies": policies}}  # fmt: skip
        print(f"  {m}: {len(js)} Szenen -> {out.name} ...", flush=True)
        _, built[m] = build_jobs_dataset(out, sources, js, args.workers, progress=False, meta=meta)
        print(f"    {sum(r['success'] for r in built[m])} Demos behalten", flush=True)
    lines = summary_lines(scored, picks, built, policies)
    lines.append(f"Laufzeit {(time.time() - t0) / 60:.0f} min.")
    md = pool_file.with_suffix(".md")
    md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nÜbersicht: {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
