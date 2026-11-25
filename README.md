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

### Schnellstart: ein Video testen

```powershell
.venv\Scripts\python scripts\video_to_trajectory.py Test_Videos\T18.mp4 --preview --compare `
    --object-prompt "mobile phone packaging,cell phone packaging / rubik's cube,toy cube,puzzle cube"
```

- **Ablage:** Videos außerhalb von `Trainings_Videos\` landen automatisch in `data\from_video_test\` (Bahn `<name>.npz`,
  Aufgabe `<name>_task.json`, `<name>_preview.mp4` mit eingezeichneter Hand/Objekt, `<name>_compare.mp4` Video ↔
  Simulation). Nur Videos aus `Trainings_Videos\` gehen nach `data\from_video\` – dort liest die Phase-3-
  Datenmaschine ihre Trainingsquellen; ein Testvideo darf dort nicht landen. Mit `--out <datei.npz>` frei wählbar.
- **Muss ich `--object-prompt` angeben?** *Ja, sobald es nicht um würfelartige Objekte geht.* Ohne Prompt sucht
  YOLOE nur nach `toy cube, rubik's cube, puzzle cube, cube` – andere Objekte (Tasse, Verpackung, Locher …) werden
  dann gar nicht gesehen und nicht verfolgt. Regeln: englische Begriffe, mehrere Umschreibungen eines Objekts mit `,`
  (`mug,cup,coffee cup`), **verschiedene Objekte mit `/` trennen**, ein Eintrag je Objekt, das bewegt wird oder als
  Bezug dient; allgemeine Begriffe wie „case“ oder „box“ allein vermeiden. Gleichartige Objekte (z. B. zwei Würfel)
  findet auch *ein* Eintrag (`--objects auto`, Standard).
- **Ganzes annotiertes Testset** (Prompt kommt aus der Label-Spalte, kein `--object-prompt` nötig):
  `.venv\Scripts\python scripts\evaluate_videos.py --annotations Test_Videos\Test_Annotations.xml --out data\from_video_test`
  → Bericht in `data\eval\from_video_test_report_<zeit>.md`.

### Weitere Befehle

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
.venv\Scripts\python scripts\video_to_trajectory.py Trainings_Videos\Video_16_2_rubics.mp4 --preview --compare # zwei Würfel (automatisch)
.venv\Scripts\python scripts\video_to_trajectory.py Trainings_Videos\Video_19_3_rubics_rubics_cylinder.mp4 --object-prompt "toy cube,rubik's cube,puzzle cube,cube / blue rubik's cube / cylinder,soap bubbles"   # verschiedene Objekte: mit "/" trennen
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
   - **Mehrere Objekte:** Verschiedene Objekte im Prompt mit `/` trennen, Umschreibungen eines Objekts mit `,`
     (z. B. `"toy cube,rubik's cube / cylinder,soap bubbles"`). Auch mit *einem* Prompt (z. B. zwei gleichartige
     Würfel) sucht `--objects auto` (Standard) nach mehreren bewegten Objekten und nimmt sie, sobald mindestens zwei
     bewegt werden (Namen dann „toy cube 1“, „toy cube 2“); sonst gilt der Ein-Objekt-Pfad. `--objects 1` erzwingt
     genau ein Objekt, `--objects N` begrenzt die Zahl. Objekte, die der Prompt nicht trifft, werden nicht verfolgt
     (z. B. das Seifenblasen-Röhrchen mit „cylinder“ allein) – dann den Begriff ergänzen. Ablauf und Ergebnisse
     siehe Meilenstein 3.2.
   - **Zwischenergebnisse werden überschrieben:** Ein Lauf mit anderem Prompt ersetzt `<name>_object.npz`, die
     Roboterbahn `<name>.npz` und die TaskSpec `<name>_task.json` im Ausgabeordner (Trainingsvideos:
     `data/from_video/`, aus dem die Phase-3-Datenmaschine liest; andere Videos: `data/from_video_test/`).
     `scripts/evaluate_videos.py --only <Video>` (bzw. mit `--annotations … --out …`) stellt die Fassung mit dem
     Label der Annotation wieder her.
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
   - **Objekte an ihrer Lage aus dem Video:** Bewegte Objekte stehen dort, wo die Hand sie greift (dort greift auch
     die Bahn). Nie bewegte **Bezugsobjekte** („neben der Maus“) werden über ihre Bildbox auf den Tisch projiziert –
     mit derselben Kamera, Verankerung und demselben Maßstab wie die Handbahn (`retarget.image_to_robot`) – und als
     ruhender Würfel aufgestellt; „neben X“ wird zu einem eigenen Ziel neben dem Würfel von X (Versatz aus dem
     Video, Mittenabstand 6,5–15 cm, damit sich die Würfel-Stellvertreter nicht überlappen), und die Bahn wird über
     X angehoben, wo sie es sonst streifen würde. Ein Bezug, der auf einem anderen Objekt läge (meist ein
     Schein-Bezug), wird nicht aufgestellt. Objekte, die die Erkennung gar nicht findet (falscher oder fehlender
     Prompt), fehlen auch in der Simulation.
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
`Label` bzw. `Prompt` (Objektbegriffe, dienen als Prompt), `Ziel` (frei / neben X / auf X) und `Schnitt` (Anzahl
Schnitte); `Label` und `Ziel` ebenfalls je Schritt mit `/` getrennt, ein einzelner Eintrag gilt für alle Schritte).
Nennt das Label mehrere Objekte, verfolgt die Pipeline sie alle (siehe Phase 3.2). Die Pipeline läuft für jedes
Video, der Bericht landet in `data/eval/` (Markdown, CSV, JSON). Verglichen werden Zeitpunkte, Schrittanzahl,
Zielrelation und – bei mehreren Objekten – das Objekt je Schritt. Stand (22 annotierte Videos,
`data/eval/report_20261124_102618.md`, Labels Stand 24.11.):

| | Video_1–6, 1_Figure, 30Grad | Video_7–15 | Mehrschritt Video_16–20 |
|---|---|---|---|
| Aufnahme: mittlerer Fehler | 0,24 s (88 % innerhalb ±0,5 s) | 0,62 s (62 %), 3 von 11 nicht erkannt | 0,84 s (55 %), 2 von 13 nicht erkannt |
| Ablage: mittlerer Fehler | 0,13 s (100 %) | 0,52 s (50 %), 5 von 11 nicht erkannt | 1,06 s (45 %) – Video_20 verfolgt das falsche Objekt (+5 s) |
| Simulation (Videobahn) | 8 / 8 | 6 / 9 (vorher 3 / 9) | 4 / 5 (Mehrschritt-Aufgabe, s. u.) |

Video_7–15 waren zunächst zurückgehalten (vorher: 3 / 9) und sind inzwischen **Abstimmungsdaten**; das ungesehene
Testset ist jetzt T1–T19 (nächster Abschnitt). Die Mehrperspektiven-
Clips mit Controller (Schrägsicht ↔ Draufsicht) scheiterten nicht an der Kamerasperre, sondern daran, dass nach dem
Schnitt das Farbprofil aus der Schrägsicht mit der Draufsicht verglichen wurde – der Ablageort wurde dadurch
ausgeschlossen. Seit Einstellungen, die mit dem Objekt in der Hand beginnen, Ablageorte nicht mehr nach Farbe sperren,
gelingen Video_9/10/11. Offen: Video_12 (zweimal bewegtes Spielzeugauto, Ablegen nicht erkannt), Video_14 (vier
Einstellungen, falscher Startort), Video_15.

### Ungesehenes Testset T1–T19

```powershell
.venv\Scripts\python scripts\evaluate_videos.py --annotations Test_Videos\Test_Annotations.xml --out data\from_video_test
.venv\Scripts\python scripts\run_multistep.py --tasks-dir data\from_video_test `
    --policies data\experiments\20261125_195751\policies --no-standard
```

19 neue Clips (`Test_Videos/`): Einzelschritt mit neuen Objekten (Kopfhörer, Tasse, Stift, Messer, weiße Box, Schere,
Locher, Würfel auf Verpackung), neuen Tischen und Neigungen (≈ 24–62°), dazu Mehrschritt-Clips mit neuen Objekten
und Kombinationen (Tasse zweimal versetzen, drei Objekte ablegen, „neben X“ mit liegen bleibendem Bezug, stapeln und
dann ein drittes Objekt daneben). **Nichts wurde an diesen Clips eingestellt** – die Ergebnisse liegen getrennt in
`data/from_video_test/` (die Phase-3-Datenmaschine liest nur `data/from_video/`), Bericht
`data/eval/from_video_test_report_20261125_202358.md` (mit Bezugsobjekten in der Szene; erster Lauf ohne:
`…_184959.md`). Schnitt-Clips enthält das Testset nicht; alle bisherigen
Schnitt-Clips (Video_6_hard, 8–11, 14, 15) sind Abstimmungsdaten – ein ungesehener Schnitt-Test fehlt noch.

| | Einzelschritt (12 Clips) | Mehrschritt (7 Clips, 16 Schritte) | zum Vergleich: Abstimmungsclips |
|---|---|---|---|
| Aufnahme: Median / innerhalb ±0,5 s | 0,41 s / 67 % (12 von 12 erkannt) | 0,83 s / 46 % (13 von 16) | 0,24 s / 88 % (Video_1–6) |
| Ablage: Median / innerhalb ±0,5 s | 0,92 s / 25 % (**8 von 12** erkannt) | 0,55 s / 42 % (12 von 16) | 0,13 s / 100 % |
| Schrittanzahl richtig | 9 / 12 (T7 zählt, ist aber ein falscher Schritt) | 3 / 7 | |
| Zielrelation richtig | 12 von 25 Schritten | | |
| Videobahn gelingt in ihrer Szene | 7 / 12 (ohne Bezugsobjekte 8 / 12, s. T1 unten) | 5 / 7 (Szene aus den *erkannten* Schritten) | 8 / 8 |

**Was auf neuen Videos nicht verallgemeinert** (je Clip diagnostiziert, nicht korrigiert):
- **Ablegen**: in T9, T12, T13 nie erkannt (Objekt bleibt bis zum Ende „in der Hand“), in T5/T8 3 s zu spät – die
  Ablage-Erkennung ist die schwächste Stelle; auf den Abstimmungsclips lag sie bei 0,13 s.
- **Mehrere Objekte**: Objekte fehlen ganz (T15 Tasse, T17 Locher und erster Schritt, T19 Smartwatch), zwei Schritte
  werden dann zu einem zusammengezogen; T14 verwechselt die Verpackung mit dem Würfel (Benennung über die
  YOLOE-Klassen); T16 hält „neben Locher“ für „auf“ (in Schrägsicht sieht *dahinter* wie *darauf* aus).
- **Relation „neben“**: Die Kontext-Erkennung findet auf den neuen Tischen Schein-Bezugsobjekte („coaster“, „book“,
  „can“) – mehrfach „neben“ statt „frei“ (T3, T4, T11, T14; T6 „neben Maus“, annotiert „frei“). Echte „neben X“
  mit richtigem Bezug: T1 (Tasse) und T19 (Maus – der Schritt stimmt, zählt aber nicht, weil die Uhr davor fehlt und
  er dem ersten annotierten Schritt zugeordnet wird); falscher Bezug in T8 („coaster“ statt Kopfhörer) und T18
  („cube“ statt Maus); in T2 („neben Rubik's Cube“) nicht erkannt.

**Bezugsobjekte in der Szene** (Lage aus dem Video, siehe Phase 2; nach dem ersten Testlauf eingebaut): als ruhender
Würfel aufgestellt in T1 (Tasse), T6 und T19 (Maus) und als Schein-Bezug in T4/T11 („can“), T8 („coaster“), T14
(„book“), T18 („cube“); verworfen, weil der Stellvertreter auf einem anderen Objekt läge: T14 („coaster“), T15 und
T17 (Maus; in beiden ist schon das bewegte Objekt falsch). Die Videobahnen gelingen weiter – bis auf **T1, jetzt
gescheitert**: Nach dem Ablegen 6,5 cm neben der Tasse fährt der Greifer offen und tief seitlich weg, ein Finger
(±4 cm neben dem TCP) schiebt den Tassen-Würfel 5 cm weg. Der Freiraum um Bezugsobjekte (`clear_obstacles`) rechnet
nur mit dem TCP, nicht mit den geöffneten Fingern, und Einzelobjekt-Bahnen heben nach dem Ablegen nicht senkrecht ab
(Mehrschritt-Bahnen schon). Auf einem Testclip gefunden, daher **nicht behoben**. Ein anderer Fehler wurde beim Prüfen
der Testausgaben gefunden und behoben, weil er nicht von Daten abhängt: Die Zielscheibe des Schritts selbst zählte
als Hindernis, dadurch wurde jeder Bezug unter 7 cm Abstand verworfen (Regressionstest
`test_reference_object_closer_than_near_min_is_placed_beside_release`).

**Handeln (H4) auf den Testclips** (`data/experiments/20261125_203154/multistep.md`, Fähigkeit v2 aus Meilenstein
3.2 ohne neues Training, 3 Seeds × 100 Szenen; Schein-Bezüge werden hier wie echte als ruhende Würfel aufgestellt;
erster Lauf mit v1 ohne Bezugsobjekte: `…/20261125_185018/multistep.md`):

| Aufgabe, wie *erkannt* | entspricht der Annotation? | Fähigkeit v2 | (v1) | Experte je Schritt | Videobahn |
|---|---|---|---|---|---|
| T3: Tasse neben „can“, dann frei | fast (Schein-Bezug im 1. Schritt) | **95 %** (91–98) | (97 %) | 100 % | 0 % |
| T16: frei, dann „auf“ ruhendem Objekt | nein („neben“) | 86 % (83–89) | (78 %) | 100 % | 0 % |
| T17: frei, dann Tasse neben Maus | nein (Stapeln fehlt) | 55 % (48–61) | (72 %, zwei frei) | 100 % | 0 % |
| T14: 3 Schritte, 2 Objekte, je „neben“ Schein-Bezug | nein (3 Objekte, alle frei) | 36 % (27–45) | (70 %, alle frei) | 95 % | 0 % |

Getrennt vom Verstehen: die Fähigkeit auf den **annotierten** Schrittfolgen (Verstehen als korrekt angenommen;
Zieltexte von Hand zugeordnet, „neben X“ = eigenes Ziel 8 cm neben dem Würfel von X, nie bewegte Bezüge wie die Maus
als ruhende Würfel). Fähigkeit v2 (mit „neben“-Episoden, `data/experiments/20261125_195751/annotiert_test.json`);
in Klammern v1 ohne „neben“, bei dem „neben X“ noch eine freie Zielscheibe war (`…/20261125_185018/annotiert.json`):

| Annotierte Aufgabe | neu? | Fähigkeit v2 | (v1) | Experte je Schritt |
|---|---|---|---|---|
| T3: Tasse zweimal frei | | 98 % (97–99) | (97 %) | 100 % |
| T13: Würfel auf ruhende Verpackung | | 95 % (94–96) | (93 %) | 100 % |
| T1/T2/T8: Objekt neben ruhendem Bezug | | 81 % (73–87) | – | 100 % |
| T18: Verpackung neben Maus, Würfel darauf | | 75 % (69–81) | (71 %, nur Stapel) | 100 % |
| T15: Tasse neben Kopfhörer, Kopfhörer danach frei | | 73 % (66–80) | (72 %) | 100 % |
| T14: **drei** Objekte ablegen | **neu** | 66 % (62–71), 2,7 von 3 Schritten | (53 %) | 100 % |
| T19: Uhr frei, Figur neben Maus | | 65 % (58–73) | (72 %) | 100 % |
| T17: stapeln, **dann Tasse neben die Maus** | **neu** | 52 % (50–56), 2,7 von 3 Schritten | (48 %) | 99 % |
| T16: Locher frei, **Tasse neben den Locher** | | 47 % (37–53) | (72 %) | 100 % |

Neue Kombinationen laufen ohne neuen Code und ohne neues Training, mit der gleichen Schwäche wie beim Turm: Je mehr
Schritte, desto öfter wird ein schon abgelegtes Objekt angestoßen. „Neben X“ ist jetzt ein echtes Ziel und damit
strenger als die freie Zielscheibe von v1 – am schwersten ist das Ablegen dicht neben einem *gerade bewegten* Objekt
(T16 47 %, Standardaufgabe „stapeln, dann daneben“ 21 %), neben einem ruhenden Bezug gelingt es zu 65–81 %. **Fazit des Testsets:** Das Handeln
verallgemeinert, das *Verstehen* auf neuen Videos (Ablegen, mehrere Objekte, „neben“) ist der Engpass – bei
3 von 4 erkannten Mehrschritt-Aufgaben passte die verstandene Aufgabe nicht zur Annotation.

Laufzeit auf der RTX 5060: ≈ 30–50 s pro 12–20-s-Clip (Handerkennung, Objekterkennung ≈ 30 ms/Frame,
Kamerageometrie < 1 s pro Einstellung); Zwischenergebnisse werden in `data/from_video/` zwischengespeichert.

**Tipps für eigene Aufnahmen:** Kamera pro Einstellung fest; Hand und Objekt gut sichtbar; die Tischfläche um das
Objekt sollte etwas Struktur haben (auf einer völlig einfarbigen Fläche fehlen Perspektivhinweise); Hand am Ende
vom Objekt wegziehen. Normale Rückkamera verwenden; Selfie-Aufnahmen sind oft gespiegelt (`--mirror`).
Eine YouTube-Quelle lässt sich z. B. mit `yt-dlp <URL>` herunterladen (Nutzungsbedingungen und Urheberrecht beachten).

**Grenzen der aktuellen Version:** mehrere Objekte nur mit Prompt je Objekt (`"a / b / c"`); eine hantierende Hand pro Einstellung (kein Übergeben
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
   TCP, Greiferöffnung, …), 16 Schritte relativ zum TCP werden vorhergesagt, 8 ausgeführt. Zwei Köpfe (`--head`):
   **flow** (Standard) – Flow Matching: Das Netz lernt, Rauschen in einen Aktions-Chunk zu überführen, und erzeugt
   so *einen* der gezeigten Bewegungsstile (Startrauschen mit Temperatur 0,5, `--temp`); **l1** – Regression, gibt
   je Zustand eine gemittelte Antwort. Reines PyTorch.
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
  schwankt das Ergebnis zwischen Trainingsläufen von 0 % bis 99 %. Ursache ist der L1-Kopf, der verschiedene Stile
  mittelt. **Der Flow-Matching-Kopf behebt das** (je 100 ungesehene Szenen; ohne Angabe 1 Trainings-Seed, sonst
  Mittel und Spanne über 3 Seeds):

  | | L1 (Regression) | Flow, Temperatur 1,0 | **Flow, Temperatur 0,5 (Standard)** |
  |---|---|---|---|
  | 11 Videos, 109 Episoden | 30 % | 48 % | 45 % |
  | 11 Videos, 218 Episoden | 42 % | 76 % | **80 %** |
  | 11 Videos, 436 Episoden | 61 % | 90 % | **95 %** |
  | 11 Videos, 1194 Episoden | 94 % (92–97) | 92 % (91–93) | **95 % (91–97)** |
  | `stack` aus Pick-and-Place-Videos | 51 % (0–99) | 84 % (81–86) | **97 % (94–99)** |
  | `stack` aus programmiertem Experten | 96 % (94–97) | 70 % (62–82) | 90 % (85–97) |

  Flow Matching braucht für dasselbe Ergebnis etwa ein Drittel der Daten und ist zwischen Trainingsläufen stabil;
  es ist daher der Standard (`train_policy.py --head l1` für die Regression).
- **Rausch-Temperatur beim Erzeugen:** Mit vollem Startrauschen (1,0) wird alle 8 Schritte eine neue, stark streuende
  Stichprobe gezogen; der Greiferwert springt um die Schaltschwelle (Stack-Experte: 15,6 Greiferwechsel je Episode
  statt 2,1 bei L1), der Würfel fällt unterwegs herunter. Halbes Rauschen (0,5) behebt das (Spalte oben). Ohne
  Rauschen (0, deterministisch) ist Flow auf den vollen Datensätzen gleichauf bis leicht besser, bei wenigen,
  vielfältigen Daten meist leicht schlechter (beides innerhalb der Messstreuung); in einem exakt symmetrischen
  Spielbeispiel (zwei gleich häufige Stile) bleibt es zwischen den Stilen hängen. Eine Hysterese am Greifer hilft
  nicht. Neuauswertung derselben Policies: `data/experiments/20261123_153722/temperatur.md`.

**Ergebnis** (`run_phase3.py`, 11 Videos, 1200 Szenen je Datensatz, 100 ungesehene Test-Szenen, Policies mit
3 Trainings-Seeds: Mittel und Spanne; Bericht in `data/experiments/20261123_153722/report.md`, Flow-Werte mit
Temperatur 0,5 aus `temperatur.md` daneben – dieselben Policies neu ausgewertet):

| Variante | ohne Störung | Objekt versetzt (push) | Posen verrauscht |
|---|---|---|---|
| R0 Videobahn unverändert abspielen | 0 % | – | – |
| R1 objektbezogen umgerechnet, offen abgespielt | 99 % | 10 % | 93 % |
| Policy aus programmiertem Experten, L1 | 96 % (95–97) | 27 % (15–33) | 53 % (35–66) |
| Policy aus programmiertem Experten, Flow | 96 % (93–100) | 57 % (48–62) | 73 % (58–81) |
| Policy nur aus den Original-Videobahnen | 0 % | – | – |
| Policy aus vermehrten Videodaten, L1 | 94 % (92–97) | 88 % (84–91) | 80 % (77–85) |
| **Policy aus vermehrten Videodaten, Flow** | **95 % (91–97)** | **96 % (93–98)** | **89 % (84–92)** |

- **Übertragen:** 1194 von 1200 umgerechneten Video-Demos gelingen in neuen Szenen (97–100 % je Video).
- **H1 bestätigt:** Ohne programmierten Experten erreicht die Policy aus 11 Videos Expertenniveau (95 % gegenüber
  96 %); ohne objektbezogene Vermehrung (Original-Bahnen) 0 %.
- **H2 bestätigt:** Wird das Objekt vor dem Greifen versetzt, scheitert das Abspielen (10 %), die Policy regelt
  nach (Flow 96 %, L1 88 %) – und ist dabei deutlich robuster als die Experten-Policy (57 % bzw. 27 %): Die
  verschiedenen menschlichen Bewegungsstile decken mehr Zustände ab als der eine programmierte Ablauf.
- **H3 teilweise:** Mehr Episoden helfen klar (109 → 218 → 436 → 1194: Flow 45 → 80 → 95 → 95 %, L1 30 → 42 → 61 →
  94 %). Mehr *verschiedene* Videos bei gleich wenigen Episoden (≈ 109, also immer weniger je Video) schaden dagegen
  bei beiden Köpfen (Flow 1/2/4/8/11 Videos: 98/91/52/41/27 %, L1: 76/87/39/19/26 %) – Flow fällt später ab. Ein
  einzelner Stil ist mit 109 Episoden gut abgedeckt, 11 Stile mit je ≈ 10 Episoden nicht. Ob Vielfalt bei
  ausreichender Menge je Video hilft (z. B. Robustheit), ist damit nicht beantwortet.
- **Bewegungsübertragung auf `stack`** (Pick-and-Place-Videos, abgelegt auf dem blauen Würfel): offen abgespielt
  82 %, Flow-Policy 97 % (94–99), L1-Policy 51 % mit großer Spanne (0–99 % je Seed); Policies aus dem
  programmierten Stapel-Experten: L1 96 %, Flow 90 % (85–97).

**Grenzen (Meilenstein 3.1):** ein bewegtes Objekt; in der Simulation steht ein Würfel stellvertretend für jedes
Objekt; Zustand (Objektposen) statt Bilder; Greifer senkrecht.

### Meilenstein 3.2: Mehrstufige Aufgaben aus Video – ohne Aufgabencode

```powershell
.venv\Scripts\python scripts\video_to_trajectory.py Trainings_Videos\Video_16_2_rubics.mp4 --preview --compare   # gleichartige Objekte: automatisch
.venv\Scripts\python scripts\video_to_trajectory.py Trainings_Videos\Video_19_3_rubics_rubics_cylinder.mp4 `
    --object-prompt "toy cube,rubik's cube,puzzle cube,cube / blue rubik's cube / cylinder,soap bubbles"
.venv\Scripts\python scripts\run_multistep.py          # H4-Experiment → data/experiments/<zeit>/multistep.md (≈ 25 min)
```

**Prompt für mehrere Objekte:** Verschiedenartige Objekte (Würfel und Röhrchen) brauchen je eine Gruppe im Prompt,
mit `/` getrennt – ohne `/` sucht YOLOE nur nach den Begriffen der einen Gruppe, das Röhrchen wird dann gar nicht
erkannt. Gleichartige Objekte (zwei Würfel) findet auch ein einzelner Prompt (`--objects auto`, Standard);
`--objects 1` erzwingt die Ein-Objekt-Auswertung. `evaluate_videos.py` bildet die Gruppen aus der Label-Spalte der
Annotation (`a / b / c`). Ein Lauf mit anderem Prompt überschreibt die Ergebnisse in `data/from_video/`.

**Verstehen – mehrere Objekte und Stapeln** (`vidlearn/video/object_states.py`): Die bewegten Objekte werden nacheinander bestimmt: Für jeden anfangs sichtbaren Ort wird die
Zustandsfolge berechnet, übernommen wird das Objekt, dessen Bewegung die Erkennungen am besten erklärt – mit zwei
Zusatzregeln: Die Hand hält höchstens ein Objekt zugleich, und wo ein schon gewähltes Objekt liegt, kann kein anderes
liegen. Gestapelte Objekte erkennt YOLOE als *eine* hohe Box; ein „Stapelort“ ist deshalb dort, wo die Box am Ort
eines Objekts deutlich höher wird (gleiche Unterkante, ≥ 1,4-fache Höhe, nachdem das Objekt allein zu sehen war).
Greifen und Ablegen sind auch erlaubt, während die Hand nicht erkannt wird (beim hohen Seifenblasen-Röhrchen ragt
sie über den oberen Bildrand). Ergebnis je Schritt: Objekt, Zeiten, Unterlage („auf Objekt j“) und Stapelebene.

| Video | erkannt | Videobahn in der Simulation |
|---|---|---|
| Video_16 (Würfel frei, blauer Würfel darauf) | 2/2 Schritte, „auf“ richtig | gelingt |
| Video_18 (3er-Turm: blau, bunt, Röhrchen) | 3/3 Schritte, beide „auf“ richtig | scheitert (2. Würfel wird vor dem Greifen 1 cm verschoben) |
| Video_19 (3er-Turm, Schrägsicht 30°) | 3/3 Schritte, beide „auf“ richtig | **gelingt** |
| Video_20 (Würfel, Würfel, Brillenetui) | 1/3 – mit Label „glasses case, case“ wird ein falsches Objekt gewählt (mit dem früheren Tippfehler-Label 2/3) | – |
| Video_17 (Würfel, Röhrchen) | 2/2, „auf“ richtig (mit „soap bubbles“ im Label; mit „cylinder“ allein findet YOLOE das Röhrchen nicht) | gelingt |

**Video → Roboter mit mehreren Schritten** (`retarget.py`, Schrittinfo aus der Objektverfolgung): eine Szene mit
einem Würfel je Objekt und eine generische Mehrschritt-Aufgabe (`tasks.SpecTask`: Zielscheibe oder „auf Würfel j“ je
Schritt, Fortschritt der Reihe nach, Erfolg = alle Schritte erreicht und am Ende erfüllt). Damit ein Stapel gelingt,
genügt die Handposition nicht (Ablegepunkte lagen 4–16 cm neben dem Würfel darunter, Stapeln verlangt 2 cm). Die
Bahn wird daher an die Schrittfolge angepasst: Ablegen „auf j“ an die aktuelle Lage von j, Höhe je Stapelebene,
senkrechtes Absenken/Anheben an jedem Greif- und Ablegeereignis (die Hand schwebt oft tief neben dem Turm und zieht
seitlich weg), Sicherheitsabstand zu allen ruhenden Objekten, nach dem letzten Ablegen nur noch nach oben.

**Handeln – Hypothese H4** (`vidlearn/learn/sequencer.py`, `skills.py`): Die Policy ist eine *Fähigkeit* „bringe
Objekt X zu Ziel G“, gelernt nur aus **Einzelschritt**-Episoden; die Schrittfolge kommt aus der TaskSpec des Videos,
ein Sequenzer schaltet weiter, sobald das Schritt-Prädikat erfüllt und losgelassen ist (dazwischen ein festes,
aufgabenunabhängiges senkrechtes Abheben). Die Fähigkeitsdaten stammen aus den Einzelschritt-Videos
(objektbezogen umgerechnet) in Szenen, wie Schrittfolgen sie erzeugen: 2–3 Würfel, vorgestapelte Türme (Ablegen auf
Ebene 2), Zielscheibe 6,5–12 cm **neben** einem anderen Würfel („neben X“), zufällige Startpose. Behalten werden nur
Episoden, die gelingen *und* keinen anderen Würfel verschieben (Datensatz-Version 2, `phase3_skill2_<n>`).
Ergebnis (`data/experiments/20261125_195751/multistep.md`, 1776 Episoden aus 15 Einzelschritt-Videos, 3
Trainings-Seeds, je 100 ungesehene Szenen):

| Aufgabe (Herkunft) | Fähigkeit aus Videos + Sequenzer | Experte je Schritt + Sequenzer | Videobahn abspielen |
|---|---|---|---|
| 2er-Stapel (Video_16) | **77 %** (73–83) | 100 % | 0 % |
| 3er-Turm (Video_18, Video_19) | **56 %** (46–65), im Mittel 2,8 von 3 Schritten | 99 % | 0 % |
| zwei Objekte ablegen | **73 %** (69–76) | 100 % | – |
| neben X ablegen | **81 %** (73–87) | 100 % | – |
| Video_17 (Röhrchen neben Bezug, Würfel darauf) | **81 %** (79–82) | 100 % | 0 % |
| stapeln, dann drittes Objekt neben den Stapel | **21 %** (18–23), 2,6 von 3 Schritten | 96 % | – |

Vorher (Datensatz-Version 1 ohne „neben“-Episoden, `data/experiments/20261123_214722/`): 2er-Stapel 71 %, Turm 47 %,
zwei ablegen 72 %. „Stapeln, dann daneben“ bleibt schwach: Der dritte Würfel muss dicht an einem Turm abgelegt
werden, die Fähigkeit stößt ihn dabei meist um (von 709 „neben“-Versuchen der Datenmaschine verschoben 278 einen
anderen Würfel und wurden verworfen).

- **H4 bestätigt (mit Abstand zur Obergrenze):** Aus den Videos entstehen neue Mehrschritt-Aufgaben – ohne
  Aufgabencode, ohne Mehrschritt-Demos und ohne neues Training; die Videobahn selbst passt nur zur Szene des Videos.
- **Was nötig war** (gemessen auf 30 Szenen): Fähigkeitsdaten nur aus Pick-and-Place- und Stapel-Episoden mit zwei
  Würfeln → 10 % (2er-Stapel) / 3 % (Turm); vielfältige Szenen → 47 % / 10 %; senkrechtes Abheben beim Schrittwechsel
  → 57 % / 47 % (direkt nach dem Loslassen steht der Arm tief neben dem abgelegten Würfel – kein Startzustand der
  Einzelschritt-Daten). Der Experte brauchte dieselbe Lehre: Plan erst inklusive Rückzug beenden (40 % → 100 %).
- **Hauptfehler jetzt:** Ein früher abgelegter Würfel wird bei einem späteren Schritt angestoßen (Diagnose auf 40
  Szenen: Turm 18 von 20 Fehlschlägen, zwei ablegen 5 von 9). Ansätze: Abstände zu anderen Objekten stärker in den Daten (mehr Episoden mit nahen
  Würfeln), RL-Feintuning mit der Schritt-Belohnung aus der TaskSpec (Meilenstein 3.4).

**Grenzen (3.2):** Objekte brauchen einen eigenen Prompt; die Benennung zweier ähnlicher Würfel („bunt“ vs. „blau“)
über die YOLOE-Klassen ist unzuverlässig (die Identität kommt aus Ort + Farbprofil, nicht aus dem Namen);
Video_14/15/12 offen; Stellvertreter immer gleich große Würfel (eine flache Verpackung, auf die gestapelt wird, ist
kein Würfel – die Stapelerkennung erwartet ähnlich große Objekte); Schein-Bezugsobjekte der Kontext-Erkennung
(„book“, „can“, „coaster“) werden ebenfalls als ruhende Würfel aufgestellt. Nächste Meilensteine: 3.3 bildbasierte Policy, 3.4 RL –
Basislinie von Null vs. Feintuning mit Video-Vorwissen, 3.5 Latent-Action-Modell (Ausblick).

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
vidlearn/sim/tasks.py       Aufgaben: Platzierung, Belohnung, Erfolgskriterium; Mehrschritt-Aufgabe aus einer Beschreibung
vidlearn/sim/scripted.py    Scripted Expert (Wegpunkte → ee_abs-Trajektorie)
vidlearn/sim/trajectory.py  Trajektorienformat (.npz), Resampling
vidlearn/sim/rollout.py     Abspielen + Metriken, MP4-Export
vidlearn/sim/viz.py         Bahnmarker im Viewer
vidlearn/video/hands.py     Handerkennung (MediaPipe) → HandTrack, Videozugriff
vidlearn/video/detector.py  Open-Vocabulary-Objekterkennung per Text-Prompt (YOLOE-26)
vidlearn/video/objects.py   ObjectTrack, Veränderungserkennung, Markierung, CSRT-Verfolgung
vidlearn/video/object_states.py  Objektzustände (ruht / in der Hand) per Viterbi mit physikalischen Regeln; mehrere Objekte, Stapel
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
vidlearn/learn/sequencer.py Mehrschritt-Aufgaben: TaskSpec → Sim-Aufgabe, Sequenzer über einer Fähigkeit, Auswertung
vidlearn/learn/skills.py    Fähigkeitsdaten: Einzelschritte in vielfältigen Szenen (Türme, Startposen), aus Videos
scripts/                    Kommandozeilen-Werkzeuge (siehe oben)
tests/                      pytest
```

## Modellanpassungen gegenüber Menagerie

- Gravitationskompensation an allen Armgliedern (wie der reale Franka-Controller).
- Greiferregler 5× verstärkt (Menagerie-Original klemmt nur mit ca. 2,5 N, Würfel rutschten heraus).
- In der Umgebung: Sollwert-Interpolation innerhalb des Steuerschritts + Geschwindigkeits-Feedforward
  (reduziert den Nachlauf der Positionsregler von ca. 4 cm auf ca. 1 mm).

## Nächste Phasen

1. **Neue, ungesehene Testclips** – Video_7–15 sind inzwischen Abstimmungsdaten; für Mehrschritt-Aufgaben auch
   solche mit anderen Objekten/Perspektiven (ungesehene Stapel- und Ablagefolgen).
2. **Phase 3.3 – bildbasierte Policy** (Front- + Handgelenkkamera), **3.4 – RL** (Basislinie von Null mit spärlicher
   Belohnung vs. Feintuning mit Video-Vorwissen und Belohnung aus der TaskSpec), **3.5 – Latent-Action-Modell**.
3. Evaluations-Set weiter ausbauen (YouTube, echter Mehrperspektiven-Clip); Objekt-Stellvertreter mit gemessenen
   Maßen, metrischer Maßstab über bekannte Objektgröße, bewegte Kamera / Egoperspektive.
