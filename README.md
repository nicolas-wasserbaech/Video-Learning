# Video_Learning – Roboter-Bewegungsabläufe aus Videos

Ziel: Bewegungsabläufe für einen Roboter aus unbeschrifteten (YouTube-)Videos ableiten.

- **Phase 1:** Simulations- und Testumgebung, in der abgeleitete Bewegungen abgespielt und objektiv bewertet werden.
- **Phase 2:** Video → Handbahn → Roboter-Trajektorie (Handerkennung mit MediaPipe, 3D-Rekonstruktion, Retargeting).

- Simulator: [MuJoCo](https://mujoco.org) mit interaktivem Viewer
- Roboter: Franka Emika Panda mit Greifer aus [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- Aufgaben: `reach`, `pick_place` (roten Würfel in grüne Zone), `stack` (rot auf blau)
- Gymnasium-API (`vidlearn/Tabletop-v0`), damit später RL direkt aufsetzen kann

## Setup (Windows, Python 3.13)

Alles in einem Schritt (legt `.venv` an, installiert Pakete inkl. PyTorch mit CUDA 12.8 für die Objekterkennung,
lädt die Modelle, führt die Tests aus):

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1           # aktuelle kompatible Versionen
powershell -ExecutionPolicy Bypass -File setup.ps1 -Locked   # exakt getestete Versionen (requirements-lock.txt)
powershell -ExecutionPolicy Bypass -File setup.ps1 -NoDetect # ohne Objekterkennung (spart ~3 GB)
powershell -ExecutionPolicy Bypass -File setup.ps1 -Cpu      # PyTorch ohne GPU
```

Oder manuell:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -e ".[dev,detect]"
.venv\Scripts\python scripts\setup_assets.py     # lädt Panda-Modell + Hand- und Objekterkennungsmodell nach third_party/
.venv\Scripts\python -m pytest -q                # alle Tests sollten grün sein
```

Lizenzhinweise: Kamerageometrie über [MoGe-2](https://github.com/microsoft/moge) (MIT), Schnitterkennung über
[PySceneDetect](https://www.scenedetect.com/) (BSD-3). Die Objekterkennung nutzt [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLOE-26),
das unter **AGPL-3.0** steht – für private Forschung unproblematisch, bei Veröffentlichung/Weitergabe beachten.

Alle folgenden Befehle mit `.venv\Scripts\python` ausführen (oder venv aktivieren: `.venv\Scripts\activate`).

## Benutzung

| Befehl | Zweck |
|---|---|
| `python scripts/view_scene.py --task pick_place` | Szene interaktiv ansehen, Objekte anstoßen |
| `python scripts/demo_scripted.py --task pick_place --episodes 3 --save` | Scripted Expert vorführen, Trajektorien nach `data/demos/` speichern |
| `python scripts/play_trajectory.py data/demos/pick_place_000.npz` | Trajektorie abspielen und bewerten |
| `python scripts/play_trajectory.py data/demos/pick_place_000.npz --seed 7` | Gegenprobe in anderer Szene (muss scheitern) |
| `python scripts/play_trajectory.py <datei> --headless --episodes 20` | Erfolgsquote über viele Szenen |
| `python scripts/play_trajectory.py <datei> --headless --record out.mp4 --camera side` | Video aufnehmen |
| `python scripts/demo_scripted.py --task stack --episodes 50 --headless --save --with-images` | Datensatz mit Kamerabildern (front + wrist) erzeugen |

**Viewer-Bedienung:** Linke Maus = drehen, rechte Maus = verschieben, Mausrad = Zoom,
Doppelklick = Objekt wählen, Strg + rechte Maus = gewähltes Objekt schieben,
Leertaste = Pause, `N` = neue Szene (nur `view_scene.py`), Tab/Shift+Tab = Bedienfelder.
Im Viewer: grün = Soll-Bahn des Greifers, orange = tatsächlich gefahrene Bahn.

Kameras: `front` (Dritte-Person-Sicht, ähnlich Videoaufnahme), `side`, `top`, `overhead` (steil von oben,
Roboter oben im Bild – passt zu Draufsicht-Videos), `wrist` (am Greifer).

## Phase 2: Video → Handbahn → Roboter

```powershell
.venv\Scripts\python scripts\video_to_trajectory.py --synthetic --play                                  # Vorführung ohne Video
.venv\Scripts\python scripts\video_to_trajectory.py Trainings_Videos\Video_1.mp4 --preview --compare             # alles automatisch
.venv\Scripts\python scripts\video_to_trajectory.py Trainings_Videos\Video_30Grad.mp4 --pitch 30 --preview --compare # Neigung vorgeben
.venv\Scripts\python scripts\video_to_trajectory.py meinvideo.mp4 --object-prompt "mug,cup"            # anderes Objekt
.venv\Scripts\python scripts\video_to_trajectory.py Trainings_Videos\Video_1_Figure.mp4 --object-prompt "action figure,toy figure,figurine,small figurine"
.venv\Scripts\python scripts\video_to_trajectory.py meinvideo.mp4 --start 2 --end 12 --play            # Ausschnitt + Viewer
.venv\Scripts\python scripts\video_to_trajectory.py meinvideo.mp4 --object mark                        # Objekt per Maus markieren
.venv\Scripts\python scripts\play_trajectory.py data\from_video\Video_1.npz                            # später erneut abspielen
```

Ablauf:
1. **Schnitte erkennen** (PySceneDetect): Jede Einstellung wird für sich ausgewertet (eigene Kamera, eigene
   Objektorte). Einstellungen derselben Kamera (z. B. Hauptkamera → Nahaufnahme → zurück) werden am Bildhintergrund
   erkannt und teilen sich Kamera und Koordinatensystem. Einstellungen ohne Hand (z. B. schwarzer Vorspann) oder
   ohne brauchbare Kamerageometrie (z. B. eingeblendete Nahaufnahme ohne Tisch) werden überbrückt.
2. **Handerkennung** (MediaPipe HandLandmarker): 21 Landmarks pro Frame, 2D im Bild + metrisch in 3D. Beide Hände
   werden verfolgt; pro Einstellung wird die Hand genommen, **die mit dem Objekt hantiert** (am häufigsten an einer
   Objekterkennung), nicht einfach die bewegteste. `--hand left|right` erzwingt eine.
3. **Objekt finden und verfolgen** (`--object auto`, Standard):
   - **Erkennung per Text-Prompt** (`--object-prompt`, englische Begriffe, kommagetrennt; Standard
     `toy cube,rubik's cube,puzzle cube,cube`) mit **YOLOE-26** auf allen Frames. Mehrere Umschreibungen sind
     wichtig: „cube“ allein erkennt den bunten Würfel von oben kaum.
   - **Zustandsfolge mit physikalischen Regeln** (Viterbi über den ganzen Clip): Pro Frame ruht das Objekt an
     einem Ort oder ist in der Hand. Es bewegt sich nur mit der Hand, springt nie zwischen Ruheorten, ein Ort ist
     nach dem Greifen leer und vor dem Ablegen frei, ein Ruheort muss einmal *ohne* Hand sichtbar sein, und das
     Farbprofil muss zum Objekt passen. Startobjekt = anfangs da, von der Hand angesteuert, am Ende verschwunden.
     In der Hand (verdeckt) folgt das Objekt der Hand. So wird z. B. eine liegend gegriffene und stehend
     abgestellte Figur richtig verfolgt und nicht mit der danebenliegenden Maus verwechselt.
   - **Zeitpunkte wie von Hand annotiert:** *Aufnahme* = Mitte der Ruhephase der Hand am Objekt vor dem Anheben
     (Hand kommt an, Finger schließen), *Ablage* = Moment, in dem sich die Hand vom abgestellten Objekt löst. Dazu
     wird lokal die Objektbewegung gemessen (ein kurzer Stups ohne Verschiebung zählt nicht) und die Bewegung des
     Handtellers relativ zum Objekt ausgewertet.
   - Rückfall ohne Detektor/Treffer: Veränderungserkennung (`--object change`); manuell: `--object mark` oder
     `--object-box x,y,w,h --object-time s`. Ohne Objekt (`--object none`): Daumen-Zeigefinger-Abstand.
4. **Kamerageometrie automatisch** (MoGe-2, pro Einstellung): Bildwinkel und Tischebene (RANSAC in der
   3D-Punktwolke um das ruhende Objekt) → Neigung und Rollen; „vorwärts“ = Richtung des Unterarms (die Person
   steht beim Roboterfuß). `--pitch`/`--fov` übersteuern die Schätzung.
5. **3D-Rekonstruktion:** Aus 2D-Bildpunkten und metrischer Handform wird pro Frame die Position der Hand
   im Kameraraum bestimmt (lineares Ausgleichsproblem). Greifpunkt = Mitte zwischen Daumen- und
   Zeigefingerspitze. Ist die Hand am Bildrand abgeschnitten, wird die Tiefe aus den Nachbarframes interpoliert.
6. **Retargeting:** Kamera → Tischkoordinaten, an Schnitten stetig verbunden; erster Greifpunkt →
   Würfelposition, letzter Ablegepunkt → Zielzone (Szene wird nachgestellt und gespeichert). Anpassungen an den Roboter:
   - Höhenkorrektur an allen Greif-/Ablegepunkten; beim Tragen nie unter Greifhöhe (Objekt kann nicht in den Tisch)
   - **Sicherheitstrichter:** außerhalb der Tragephasen bleibt der Greifer über der Objektoberkante, solange er
     nicht über dem Objekt zentriert ist (eine Hand darf sich seitlich nähern, ein Parallelgreifer würde schieben)
   - vor jedem Greifereignis kurz beruhigen, danach Greifer schalten und halten; Anfahrt aus der Home-Pose
7. **Bewertung** in der Simulation (Erfolg, Tracking-Fehler) und optional Kontrollvideos:
   `--preview` (Hand, Objektbox – gelb ruht, rot in der Hand – und Greifzustand), `--compare` (Video und
   Simulation nebeneinander; bei Neigung ≥ 60° mit der passenden Sim-Kamera `overhead`).

Stand mit `Trainings_Videos/` – alles automatisch, ohne `--pitch`:

| Video | geschätzte Neigung / Bildwinkel | Objekt getragen | Simulation |
|---|---|---|---|
| Video_1 … Video_5 | 66–72° / 71–81° | z. B. Video_1: 4,4–10,4 s | 5 × Erfolg |
| Video_30Grad (Hochformat) | 26° / 59° | 4,4–8,0 s | Erfolg |
| Video_1_Figure (Actionfigur, liegend gegriffen, stehend abgestellt) | 62° / 72° | 6,4–14,7 s | Erfolg |

### Auswertung gegen annotierte Zeitpunkte (Evaluations-Set)

```powershell
.venv\Scripts\python scripts\evaluate_videos.py                       # alle annotierten Videos
.venv\Scripts\python scripts\evaluate_videos.py --only Video_9_Controller --verbose
```

Liest `Trainings_Videos/Annotations.xml` (Excel „XML-Kalkulationstabelle 2003“ oder CSV; erste Spalte = Videoname,
Spalten `Aufnahme` und `Ablage` als mm:ss.hh – mehrere Durchgänge in einer Zelle mit `/` getrennt –, optional
`Label` bzw. `Prompt` (Objektbegriffe, dienen als Prompt) und `Ziel` (frei / neben X / auf X)), lässt die Pipeline
laufen und schreibt einen Bericht nach `data/eval/` (Markdown, CSV, JSON). Verglichen werden Zeitpunkte,
Schrittanzahl und Zielrelation (aus der TaskSpec). Stand (17 annotierte Videos):

| | Abstimmungsset (Video_1–6, 1_Figure, 30Grad) | neue Clips (Video_7–15, vorher nicht gesehen) |
|---|---|---|
| Aufnahme: mittlerer Fehler | 0,24 s (88 % innerhalb ±0,5 s) | 0,62 s (62 %), 3 × nicht erkannt |
| Ablage: mittlerer Fehler | 0,13 s (100 %) | 0,83 s, bei 8 von 11 Schritten nicht erkannt |
| Simulation | 8 / 8 erfolgreich | 3 / 9 erfolgreich (Kopfhörer, Schlüssel, Actionfigur) |

Die Schwellen wurden am Abstimmungsset eingestellt – erst die neuen Clips zeigen die tatsächliche Verallgemeinerung.
Hauptursachen dort: In den Mehrperspektiven-Clips (Schrägsicht ↔ Draufsicht, z. B. Controller, Handyverpackung)
wird die Draufsicht als „Kamerageometrie unbrauchbar“ verworfen (Rollen ±160–173°, Ebenenanteil < 0,6 – für steile
Draufsichten ist das Rollen aber kein sinnvolles Kriterium), genau dort wird abgelegt; außerdem wird das Ablegen
systematisch 0,5–1 s zu spät erkannt. Wird die Pipeline daraufhin angepasst, werden diese Clips zum Abstimmungsset
und es braucht neue Testclips.

Laufzeit auf der RTX 5060: ≈ 30–50 s pro 12–20-s-Clip (Handerkennung, Objekterkennung ≈ 30 ms/Frame,
Kamerageometrie < 1 s pro Einstellung); Zwischenergebnisse werden in `data/from_video/` zwischengespeichert.

**Tipps für eigene Aufnahmen:** Kamera pro Einstellung fest; Hand und Objekt gut sichtbar; die Tischfläche um das
Objekt sollte etwas Struktur haben (auf einer völlig einfarbigen Fläche fehlen Perspektivhinweise); Hand am Ende
vom Objekt wegziehen. Normale Rückkamera verwenden; Selfie-Aufnahmen sind oft gespiegelt (`--mirror`).
Eine YouTube-Quelle lässt sich z. B. mit `yt-dlp <URL>` herunterladen (Nutzungsbedingungen und Urheberrecht beachten).

**Grenzen der aktuellen Version:** ein Objekt pro Clip; eine hantierende Hand pro Einstellung (kein Übergeben
zwischen den Händen); Kamera innerhalb einer Einstellung fest; Schnitte zu einer neuen Kamera werden als zeitlich
durchgehend angenommen (Handposition vor = nach dem Schnitt); metrischer Maßstab aus der Handgröße
(MoGe-2 liefert bei Nahaufnahmen keinen verlässlichen Maßstab, nur Richtungen und Bildwinkel) – Strecken können
um ~20–30 % abweichen; Greiferorientierung fest senkrecht (`--orientation yaw` übernimmt die Handdrehung);
in der Simulation steht immer ein Würfel stellvertretend für das Objekt.

## Phase 3: Vom Video zum Handeln

Ziel: aus wenigen unbeschrifteten Videos eine Policy gewinnen, die die Aufgabe in **neuen, zufälligen Szenen** löst –
ohne programmierten Experten. Die Kette hat drei Glieder, jedes mit eigener Messgröße:

| Glied | Umsetzung | Messgröße |
|---|---|---|
| **Verstehen** – was passiert im Video? | `TaskSpec`: Objekte, Schrittfolge, Zielrelation (frei / neben X / auf X) | Zeiten, Schrittanzahl, Relation gegen die Annotationen (`evaluate_videos.py`) |
| **Übertragen** – auf die Szene in der Simulation | Grounding (Video-Objekt → Sim-Objekt, Ziel) + objektbezogene Umrechnung der Videobahn auf zufällige Szenen, von der Simulation geprüft | Übertragungsrate je Video |
| **Handeln** – wissen, was zu tun ist | zielkonditionierte Policy („bringe Objekt X zu Ziel G“), Aktions-Chunks, geschlossener Regelkreis | Erfolgsrate auf ungesehenen Szenen, mit Störungen |

```powershell
.venv\Scripts\python scripts\video_to_trajectory.py Trainings_Videos\Video_1.mp4      # erzeugt auch <name>_task.json
.venv\Scripts\python scripts\build_dataset.py --source video --episodes 1200          # alle Videobahnen, vermehrt + geprüft
.venv\Scripts\python scripts\train_policy.py --data data\datasets\pick_place_video     # ≈ 1 min (GPU)
.venv\Scripts\python scripts\eval_policy.py --policy data\policies\pick_place_video.pt --perturb none --perturb push
.venv\Scripts\python scripts\eval_policy.py --policy data\policies\pick_place_video.pt --render human --n 3   # zuschauen
.venv\Scripts\python scripts\run_phase3.py             # kompletter Vergleich → data/experiments/<zeit>/report.md
```

**So funktioniert es:**

1. **TaskSpec** (`vidlearn/task/spec.py`, gespeichert als `data/from_video/<name>_task.json`): Je Greifphase ein
   Schritt mit Zeiten und Verweis auf die Roboterbahn. Nach dem Ablegen sucht YOLOE mit einem breiten Tisch-Vokabular
   (Maus, Tasse, Buch, Box, …) nach einem **Bezugsobjekt** neben bzw. unter dem abgelegten Objekt – z. B. ergibt
   Video_1_Figure: *„'action figure' greifen (7,55 s) → ablegen neben 'computer mouse' (15,50 s)“*.
2. **Grounding** (`vidlearn/task/grounding.py`): `pick_place` – bewegtes Objekt → roter Würfel, Ablage → Zielzone;
   `stack` – Ablage *auf* → Oberseite des blauen Würfels. Passt die Relation nicht (Pick-and-Place-Video für `stack`),
   wird nur die Bewegung übertragen und das so vermerkt.
3. **Objektbezogene Umrechnung** (`vidlearn/learn/segments.py`, MimicGen-artig): Anfahrt + Greifen relativ zum
   Objekt (auf den Gierwinkel des neuen Würfels gedreht), Tragen **entlang der Linie Greifpunkt → Ablagepunkt**
   (Fortschritt mitskaliert, seitliche Abweichung und Höhe in Metern), Rückzug relativ zum Ziel. Dann **Retiming**:
   menschliches Zögern (langsamer als 5 cm/s) wird gekürzt, die Zeit nach jedem Greifwechsel bleibt erhalten.
4. **Datenmaschine** (`vidlearn/learn/datagen.py`): jede Videobahn in vielen zufälligen Szenen ausführen, **nur
   Erfolge behalten** – die Simulation filtert falsche Pseudo-Labels. Parallel in 8 Prozessen, ≈ 1 min für 1200 Szenen.
5. **Policy** (`vidlearn/learn/policy.py`): 20 objektzentrierte Merkmale (Objekt/Ziel/anderes Objekt relativ zum
   TCP, Greiferöffnung, …), MLP sagt 16 Schritte relativ zum TCP voraus, 8 werden ausgeführt. Reines PyTorch.
6. **Auswertung** (`vidlearn/learn/evaluate.py`): Test-Seeds ab 10000 (getrennt von der Datenerzeugung),
   Störungen `push` (Objekt vor dem Greifen 3–5 cm versetzt), `obs_noise` (±5 mm), `start_noise`.

**Erkenntnisse beim Aufbau** (pick_place, 8 Videos, 100 ungesehene Szenen):

- Ohne Retiming erreicht die Policy **0 %**: Beim Verweilen der Hand am Objekt sehen die Zustände gleich aus, die
  Labels sagen mal „warten“, mal „greifen“ – die Policy bleibt am Würfel stehen. Mit Retiming: 78 %.
- Ein bloßes Überblenden von Objekt- zu Zielkoordinaten lässt das Tragen anfangs in die Richtung des *Videos* laufen;
  mit mehreren Videos lernt die Policy widersprüchliche Richtungen. Die Abbildung entlang der Tragelinie behebt das.
- Mehr umgerechnete Episoden helfen deutlich (400 → 1200: 77 % → 94 %); Bahnrauschen im DART-Stil (σ = 1 cm)
  schadet hier (79 %).
- Typischer Fehlermodus der Policy: Sie bringt das Objekt bis knapp ans Ziel, senkt die letzten Millimeter nicht ab
  und **lässt nie los** (in den Daten wird erst losgelassen, wenn das Objekt aufsteht). Das tritt auf, wenn viele
  verschiedene Videostile auf wenige Daten treffen, und beim präzisionskritischen Stapeln (Toleranz 2 cm) – dort
  schwankt das Ergebnis zwischen Trainingsläufen von 0 % bis 99 %. Deshalb trainiert `run_phase3.py` jede Policy mit
  mehreren Seeds. Naheliegende Abhilfen: ein multimodaler Policy-Kopf (Flow Matching statt L1-Regression, damit
  verschiedene Stile nicht gemittelt werden) und gezielte Korrekturdaten am Ablageort.

**Ergebnis** (`run_phase3.py`, 11 Videos, 1200 Szenen je Datensatz, 100 ungesehene Test-Szenen, Policies mit
3 Trainings-Seeds: Mittel und Spanne; Bericht in `data/experiments/20261122_150203/report.md`):

| Variante | ohne Störung | Objekt versetzt (push) | Posen verrauscht |
|---|---|---|---|
| R0 Videobahn unverändert abspielen | 0 % | – | – |
| R1 objektbezogen umgerechnet, offen abgespielt | 99 % | 10 % | 93 % |
| Policy aus programmiertem Experten | 96 % (95–97) | 27 % (15–33) | 53 % (35–66) |
| Policy nur aus den Original-Videobahnen | 0 % | – | – |
| **Policy aus vermehrten Videodaten** | **94 % (92–97)** | **88 % (84–91)** | **80 % (77–85)** |

- **Übertragen:** 1194 von 1200 umgerechneten Video-Demos gelingen in neuen Szenen (97–100 % je Video).
- **H1 bestätigt:** Ohne programmierten Experten erreicht die Policy aus 11 Videos fast Expertenniveau; ohne
  objektbezogene Vermehrung (Original-Bahnen) 0 %.
- **H2 bestätigt:** Wird das Objekt vor dem Greifen versetzt, scheitert das Abspielen (10 %), die Policy regelt
  nach (88 %) – und ist dabei deutlich robuster als die Experten-Policy (27 %): Die verschiedenen menschlichen
  Bewegungsstile decken mehr Zustände ab als der eine programmierte Ablauf.
- **H3 nur teilweise:** Mehr Episoden helfen klar (109 → 218 → 436 → 1194: 30 → 42 → 61 → 93 %). Mehr *verschiedene*
  Videos bei gleich wenigen Episoden (≈ 109) schaden dagegen (1–2 Videos 76–87 %, 8–11 Videos 19–26 %): Die
  L1-Regression mittelt verschiedene Stile – ein multimodaler Policy-Kopf ist der nächste Schritt.
- **Bewegungsübertragung auf `stack`** (Pick-and-Place-Videos, abgelegt auf dem blauen Würfel): offen abgespielt
  82 %, Policy 51 % mit großer Spanne (0–99 % je Seed), Experte 96 %.

**Grenzen (Meilenstein 3.1):** ein bewegtes Objekt; in der Simulation steht ein Würfel stellvertretend für jedes
Objekt; Zustand (Objektposen) statt Bilder; Greifer senkrecht. Nächste Meilensteine: 3.2 mehrstufige Aufgaben aus
Video ohne Aufgabencode (mehrere Objekte, generische Erfolgsprüfung aus der TaskSpec), 3.3 bildbasierte Policy,
3.4 RL – Basislinie von Null vs. Feintuning mit Video-Vorwissen, 3.5 Latent-Action-Modell (Ausblick).

## Schnittstelle für das Video-Modell: Trajektorienformat

Ein späteres Modell (Video → Bewegung) muss nur eine `.npz`-Datei erzeugen:

```python
from vidlearn.sim.trajectory import Trajectory
traj = Trajectory(control_mode="ee_abs", dt=1/30, actions=A, meta={"task": "pick_place", "source": "youtube:..."})
traj.save("data/from_video/clip01.npz")   # dann: python scripts/play_trajectory.py data/from_video/clip01.npz
```

| `control_mode` | Aktion pro Schritt | Einsatz |
|---|---|---|
| `ee_abs` | TCP-Position x,y,z [m] + Quaternion w,x,y,z + Greifer [0 = offen, 1 = zu] | **Hauptschnittstelle** für aus Videos abgeleitete Hand-/Greiferbahnen |
| `joint_pos` | 7 Gelenkwinkel [rad] + Greifer | direkte Gelenkvorgaben |
| `ee_delta` | Δ-Position [m] + Δ-Rotation (Achse-Winkel) [rad] + Greifer | RL-Policies |

- Koordinaten im Roboter-Basisframe: Ursprung = Roboterfuß, Tischoberfläche bei z = 0, x zeigt vom Roboter weg.
- Andere Bildraten werden beim Abspielen automatisch auf den 20-Hz-Steuertakt umgerechnet (`Trajectory.resample`).
- Die Szene lässt sich explizit setzen, z. B. um ein Video nachzustellen:
  `env.reset(options={"cubes": {"red": [x, y, yaw]}, "goal": [x, y, 0]})`.
  Steht diese Angabe als `meta["scene"]` in der Datei, verwendet `play_trajectory.py` sie automatisch.

Bewertung: Erfolg der Aufgabe (z. B. Würfel liegt in der Zone *und* wurde losgelassen) sowie der
TCP-Tracking-Fehler (Soll ↔ Ist). Der Scripted Expert erreicht 100 % Erfolg bei ca. 1 mm Tracking-Fehler.

## Projektstruktur

```
vidlearn/sim/scene.py       Szenenaufbau (MjSpec): Panda, Tisch, Würfel, Zielzone, Kameras, TCP-Site
vidlearn/sim/env.py         Gymnasium-Umgebung TabletopEnv (Steuermodi, Beobachtungen, Viewer, Rendering)
vidlearn/sim/ik.py          Damped-Least-Squares-IK + Quaternion-Helfer
vidlearn/sim/tasks.py       Aufgaben: Platzierung, Belohnung, Erfolgskriterium
vidlearn/sim/scripted.py    Scripted Expert (Wegpunkte → ee_abs-Trajektorie)
vidlearn/sim/trajectory.py  Trajektorienformat (.npz), Resampling
vidlearn/sim/rollout.py     Abspielen + Metriken, MP4-Export
vidlearn/sim/viz.py         Bahnmarker im Viewer
vidlearn/video/hands.py     Handerkennung (MediaPipe) → HandTrack, Videozugriff
vidlearn/video/detector.py  Open-Vocabulary-Objekterkennung per Text-Prompt (YOLOE-26)
vidlearn/video/objects.py   ObjectTrack, Veränderungserkennung, Markierung, CSRT-Verfolgung
vidlearn/video/object_states.py  Objektzustände (ruht / in der Hand) per Viterbi mit physikalischen Regeln
vidlearn/video/camera.py    Kamerageometrie (MoGe-2): Bildwinkel, Tischebene, Neigung, Drehung Kamera → Tisch
vidlearn/video/shots.py     Schnitterkennung (PySceneDetect), Kameragruppen (gleiche Kamera wiedererkennen)
vidlearn/video/pipeline.py  Gesamtablauf als Bibliotheksfunktion (run_video), genutzt von Skripten und Auswertung
vidlearn/video/evaluation.py  Annotationen lesen, Abweichungen und Zusammenfassung
vidlearn/video/interaction.py  Greifen/Loslassen aus Objektbewegung + Handnähe
vidlearn/video/geometry.py  Kameramodell, 3D-Rekonstruktion der Hand, Kamera → Tisch
vidlearn/video/retarget.py  Handbahn → ee_abs-Trajektorie + nachgestellte Szene
vidlearn/video/preview.py   Kontrollvideos (eingezeichnete Hand, Video ↔ Simulation)
vidlearn/video/synthetic.py Synthetische Handbewegungen mit bekannter Wahrheit (Tests, Vorführung)
vidlearn/task/spec.py       TaskSpec: was im Video passiert (Objekte, Schritte, Zielrelation, Bezugsobjekte)
vidlearn/task/grounding.py  TaskSpec → Sim-Aufgabe (Zielobjekt, Ziel pro Schritt)
vidlearn/learn/segments.py  Objektbezogene Umrechnung einer Demo auf eine neue Szene + Retiming
vidlearn/learn/datagen.py   Datenmaschine (viele Szenen, nur Erfolge), Übertragungsrate je Video
vidlearn/learn/dataset.py   Demo-Datensätze (Speichern/Laden, Teilmengen)
vidlearn/learn/features.py  Zustandsmerkmale und Aktionsdarstellung der Policy
vidlearn/learn/policy.py    Policy mit Aktions-Chunks (Training, Agent)
vidlearn/learn/evaluate.py  Auswertung im geschlossenen Regelkreis, Störungen, Vergleichs-Agenten
scripts/                    Kommandozeilen-Werkzeuge (siehe oben)
tests/                      pytest
```

## Modellanpassungen gegenüber Menagerie

- Gravitationskompensation an allen Armgliedern (wie der reale Franka-Controller).
- Greiferregler 5× verstärkt (Menagerie-Original klemmt nur mit ca. 2,5 N, Würfel rutschten heraus).
- In der Umgebung: Sollwert-Interpolation innerhalb des Steuerschritts + Geschwindigkeits-Feedforward
  (reduziert den Nachlauf der Positionsregler von ca. 4 cm auf ca. 1 mm).

## Nächste Phasen

1. **Phase 3.2 – mehrstufige Aufgaben aus Video:** mehrere Objekte im Video verfolgen, Schrittfolge in der TaskSpec,
   Sim-Aufgabe direkt aus der TaskSpec (Würfel als Stellvertreter, generische Erfolgsprüfung), Sequenzer für die
   Policy. Dafür hilfreich: Clips mit zwei Objekten nacheinander, 2er-Stapel, 3er-Turm.
2. **Phase 3.3 – bildbasierte Policy** (Front- + Handgelenkkamera), **3.4 – RL** (Basislinie von Null mit spärlicher
   Belohnung vs. Feintuning mit Video-Vorwissen und Belohnung aus der TaskSpec), **3.5 – Latent-Action-Modell**.
3. Evaluations-Set weiter ausbauen (YouTube, echter Mehrperspektiven-Clip); Objekt-Stellvertreter mit gemessenen
   Maßen, metrischer Maßstab über bekannte Objektgröße, bewegte Kamera / Egoperspektive.
