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

Lizenzhinweis: Die Objekterkennung nutzt [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLOE-26),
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
python scripts/video_to_trajectory.py --synthetic --play                                     # Vorführung ohne Video
python scripts/video_to_trajectory.py Trainings_Videos/Video_1.mp4 --pitch 90 --preview --compare   # Draufsicht
python scripts/video_to_trajectory.py meinvideo.mp4 --pitch 35 --start 2 --end 12 --play     # schräg gegenüber
python scripts/video_to_trajectory.py meinvideo.mp4 --object-prompt "mug"                   # anderes Objekt per Prompt
python scripts/video_to_trajectory.py meinvideo.mp4 --object mark                           # Objekt per Maus markieren
python scripts/play_trajectory.py data/from_video/Video_1.npz                               # später erneut abspielen
```

Ablauf:
1. **Handerkennung** (MediaPipe HandLandmarker): 21 Landmarks pro Frame, 2D im Bild + metrisch in 3D.
   Bei zwei Händen wird automatisch die aktivere gewählt (`--hand left|right` erzwingt eine).
2. **Objekt finden und verfolgen** (`--object auto`, Standard):
   - **Per Text-Prompt** (`--object-prompt`, englische Begriffe, kommagetrennt; Standard
     `toy cube,rubik's cube,puzzle cube,cube`): Open-Vocabulary-Erkennung mit **YOLOE-26**. Von den erkannten
     Objekten wird das genommen, dem sich die Hand nähert. Ein CSRT-Tracker verfolgt es (zeitlich glatte Boxen für
     die Bewegungsmessung), der Detektor bestätigt die Box in jedem Frame und setzt den Tracker neu, wenn er
     abdriftet oder das Objekt verliert. Funktioniert aus beliebiger Perspektive, auch wenn das Objekt am Ende
     wieder am selben Ort liegt. Mehrere Umschreibungen sind wichtig: „cube“ allein erkennt den bunten Würfel von
     oben kaum, „toy cube“ ist schräg stark, „rubik's cube“ von oben. Für andere Objekte z. B. `--object-prompt "mug,cup"`.
   - **Rückfall** ohne Treffer bzw. ohne installierten Detektor (`--object change`): Bildbereich, der sich
     zwischen Clipanfang und -ende verändert hat und den die Hand berührt (feste Kamera nötig).
   - Manuell: `--object mark` (Rechteck ziehen) oder `--object-box x,y,w,h --object-time s`.
3. **Greifen erkennen:** gegriffen ist, solange sich das Objekt bewegt und die Hand dran ist (vom Anlaufen bis
   zur anhaltenden Ruhe). Das funktioniert unabhängig von der Griffart. Ohne Objekt (`--object none`) wird der
   Daumen-Zeigefinger-Abstand verwendet – das klappt nur beim Pinzettengriff.
4. **3D-Rekonstruktion:** Aus 2D-Bildpunkten und metrischer Handform wird pro Frame die Position der Hand
   im Kameraraum bestimmt (lineares Ausgleichsproblem, Bildwinkel `--fov`). Greifpunkt = Mitte zwischen
   Daumen- und Zeigefingerspitze.
5. **Retargeting:** Kamera → Tischkoordinaten (Kameraneigung `--pitch`: 30 = schräg gegenüber, 90 = senkrecht
   von oben), erster Greifpunkt → Würfelposition, letzter Ablegepunkt → Zielzone (Szene wird nachgestellt und
   in der Trajektorie gespeichert). Dazu Anpassungen an den Roboter:
   - Höhenkorrektur an allen Greif-/Ablegepunkten (dort steht das Objekt auf dem Tisch)
   - **Sicherheitstrichter:** außerhalb der Tragephasen bleibt der Greifer über der Objektoberkante, solange er
     nicht über dem Objekt zentriert ist (eine Hand darf sich seitlich nähern, ein Parallelgreifer würde schieben)
   - vor jedem Greifereignis kurz beruhigen, danach Greifer schalten und halten; Anfahrt aus der Home-Pose
6. **Bewertung** in der Simulation (Erfolg, Tracking-Fehler) und optional Kontrollvideos:
   `--preview` (Video mit Hand, Objektbox und Greifzustand), `--compare` (Video und Simulation nebeneinander;
   bei `--pitch ≥ 60` mit der passenden Sim-Kamera `overhead`).

Stand mit `Trainings_Videos/` (Würfel per Prompt gefunden, Greifen/Loslassen korrekt, Simulation erfolgreich):

| Video | Perspektive | durch Erkennung bestätigt | Objekt getragen | Simulation |
|---|---|---|---|---|
| Video_1 … Video_5 | senkrecht von oben (`--pitch 90`) | 90–99 % | z. B. Video_1: 4,4–10,5 s | 5 × Erfolg |
| Video_30Grad | schräg gegenüber, Hochformat (`--pitch 30`) | 99 % | 4,4–8,0 s | Erfolg |

Laufzeit auf der RTX 5060: Objekterkennung ≈ 30 ms pro Frame (YOLOE-26s), ein 12-s-Clip ≈ 45 s gesamt.

**Tipps für eigene Aufnahmen:** Kamera fest (Stativ oder angelehnt) und Neigung mit `--pitch` angeben;
Hand und Objekt gut sichtbar; ein Objekt pro Clip, das am Ende an einer anderen Stelle liegt; Hand am Ende
vom Objekt wegziehen. Normale Rückkamera verwenden; Selfie-Aufnahmen sind oft gespiegelt (`--mirror`).
Eine YouTube-Quelle lässt sich z. B. mit `yt-dlp <URL>` herunterladen (Nutzungsbedingungen und Urheberrecht beachten).

**Grenzen der aktuellen Version:** ein Objekt pro Clip; Kamera muss stillstehen (Handbahn im Kameraframe);
Prompt muss das Objekt treffen (bei Fehlschlag fällt die Pipeline auf die Veränderungserkennung zurück);
Greiferorientierung fest senkrecht (`--orientation yaw` übernimmt die
Handdrehung); Tiefe/Höhe aus der Handgröße – bei Draufsicht mehrere cm unsicher (wird an den Greif-/
Ablegepunkten korrigiert).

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
vidlearn/video/objects.py   Objekt finden (Prompt / Veränderungserkennung / Markierung) und verfolgen → ObjectTrack
vidlearn/video/interaction.py  Greifen/Loslassen aus Objektbewegung + Handnähe
vidlearn/video/geometry.py  Kameramodell, 3D-Rekonstruktion der Hand, Kamera → Tisch
vidlearn/video/retarget.py  Handbahn → ee_abs-Trajektorie + nachgestellte Szene
vidlearn/video/preview.py   Kontrollvideos (eingezeichnete Hand, Video ↔ Simulation)
vidlearn/video/synthetic.py Synthetische Handbewegungen mit bekannter Wahrheit (Tests, Vorführung)
scripts/                    Kommandozeilen-Werkzeuge (siehe oben)
tests/                      pytest
```

## Modellanpassungen gegenüber Menagerie

- Gravitationskompensation an allen Armgliedern (wie der reale Franka-Controller).
- Greiferregler 5× verstärkt (Menagerie-Original klemmt nur mit ca. 2,5 N, Würfel rutschten heraus).
- In der Umgebung: Sollwert-Interpolation innerhalb des Steuerschritts + Geschwindigkeits-Feedforward
  (reduziert den Nachlauf der Positionsregler von ca. 4 cm auf ca. 1 mm).

## Nächste Phasen

1. **Objekterkennung ausbauen:** Aufgabenbefehl → Prompt automatisch („Bewege den Würfel“ → Würfel-Umschreibungen);
   visueller YOLOE-Prompt (Objekt einmal zeigen, in anderen Videos wiederfinden); bekannte Objektgröße als
   metrischer Maßstab (genauer als die Handgröße); Segmentierungs-Tracker (z. B. SAM 2) bei starker Verdeckung.
   Danach: mehrere Objekte, bewegte Kamera / Egoperspektive, genauere 3D-Handmodelle (z. B. HaMeR),
   Objektgeometrie statt Standardwürfel in der Simulation.
2. **Gelerntes Modell:** Latent Action Model / Inverse-Dynamics-Modell auf Videos; Decoder mit
   Sim-Demos (`--with-images`) trainieren (PyTorch mit CUDA 12.8 für die RTX 5060).
3. **RL-Feintuning** in `vidlearn/Tabletop-v0` mit Video-Prior.
