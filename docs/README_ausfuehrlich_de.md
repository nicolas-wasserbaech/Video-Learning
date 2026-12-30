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
.venv\Scripts\python -m pip install -e ".[dev,detect,geometry,segment]"
.venv\Scripts\python scripts\setup_assets.py     # lädt Panda-Modell + Hand- und Objekterkennungsmodell nach third_party/
.venv\Scripts\python -m pytest -q                # alle Tests sollten grün sein
```

Lizenzhinweise: Kamerageometrie über [MoGe-2](https://github.com/microsoft/moge) (MIT), Schnitterkennung über
[PySceneDetect](https://www.scenedetect.com/) (BSD-3), greifzentrierte Objektverfolgung über
[SAM 2.1](https://github.com/facebookresearch/sam2) (hiera-small) und [DINOv2](https://github.com/facebookresearch/dinov2)
(small), beide Apache-2.0, über `transformers` (Extra `segment`); `setup_assets.py` lädt sie einmal nach
`third_party/models/`, danach laufen sie strikt offline. Die Objekterkennung nutzt [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLOE-26),
das unter **AGPL-3.0** steht – für private Forschung unproblematisch, bei Veröffentlichung/Weitergabe beachten.

Alle folgenden Befehle mit `.venv\Scripts\python` ausführen (oder venv aktivieren: `.venv\Scripts\activate`).

## Benutzung

### Schnellstart: ein Video testen

```powershell
.venv\Scripts\python scripts\video_to_trajectory.py Test_Videos\T18.mp4 --preview --compare `
    --object-prompt "mobile phone packaging,cell phone packaging / rubik's cube,toy cube,puzzle cube"   # Namen vorgeben (optional)
```

- **Ablage:** Videos außerhalb von `Trainings_Videos\` landen automatisch in `data\from_video_test\` (Bahn `<name>.npz`,
  Aufgabe `<name>_task.json`, dieselbe in Worten `<name>_schritte.txt`, `<name>_preview.mp4` mit eingezeichneter
  Hand/Objekt, `<name>_compare.mp4` Video ↔ Simulation mit den verstandenen Schritten daneben). Nur Videos aus `Trainings_Videos\` gehen nach `data\from_video\` – dort liest die Phase-3-
  Datenmaschine ihre Trainingsquellen; ein Testvideo darf dort nicht landen. Mit `--out <datei.npz>` frei wählbar.
- **Muss ich `--object-prompt` angeben?** *Nein (seit 26.12.).* Voreinstellung ist `auto`: Das lokale Bild-Sprach-Modell
  bestimmt je Schritt selbst, welcher Gegenstand gegriffen wird (Abschnitt „Drehbuch“). Eigene Begriffe nur vorgeben, wenn sie
  sicher stimmen: Es wird dann *nur* danach gesucht, und das Drehbuch entfällt – mit „brown cuboid“ findet die Pipeline keine
  silberne Dose. Regeln für eigene Begriffe: englisch, mehrere Umschreibungen eines Objekts mit `,`
  (`mug,cup,coffee cup`), **verschiedene Objekte mit `/` trennen**, ein Eintrag je Objekt, das bewegt wird oder als
  Bezug dient; allgemeine Begriffe wie „case“ oder „box“ allein vermeiden. Gleichartige Objekte (z. B. zwei Würfel)
  findet auch *ein* Eintrag (`--objects auto`, Standard).
- **Ganzes annotiertes Testset** (Prompt kommt aus der Label-Spalte, kein `--object-prompt` nötig):
  `.venv\Scripts\python scripts\evaluate_videos.py --annotations Test_Videos\Test_Annotations.xml --out data\from_video_test`
  → Bericht in `data\eval\from_video_test_report_<zeit>.md`.

### Videos annotieren und daraus lernen (Oberfläche)

```powershell
.venv\Scripts\python scripts\bewerten.py      # öffnet http://127.0.0.1:8765, nur auf diesem Rechner erreichbar; Strg+C beendet
```

1. **Videos hineinziehen** (auch mehrere auf einmal) oder eins aus der Liste wählen. Neue Videos liegen danach in `Bewertungs_Videos\`.
2. **Zeiten eintragen**, auf einem von zwei Wegen:
   - *Selbst annotieren:* „Mitschreiben“ (`M`) einschalten und das Video laufen lassen, bei Bedarf mit ½ Tempo. `G` beim Greifen beginnt einen Schritt,
     `L` beim Loslassen beendet ihn. Eine Auswertung ist dafür nicht nötig.
   - *Vorschlag berichtigen:* „Vorschlag berechnen lassen“ (Grafikkarte, einige Minuten). Danach zeigt die Zeitleiste oben, was erkannt wurde, und unten, was
     richtig ist. Kanten ziehen oder den gewählten Schritt mit `G` und `L` neu setzen; `N` legt einen Schritt an, `Entf` löscht ihn.
3. **Schritte beschreiben:** was gegriffen wurde (am besten englisch, danach sucht der Objekterkenner) und wohin es kam: frei, neben oder auf etwas, bei Bedarf
   eine zweite Lage („auf dem Brett und neben der Tasse“). Ist ein Augenblick im Video nicht zu sehen, „nicht zu sehen“ wählen.
4. **Schnitte prüfen:** Sie werden vorgeschlagen; `S` trägt einen fehlenden ein, das × entfernt einen falschen. Besonderheiten sind freier Text.
5. **„Fertig“** geht erst, wenn nichts mehr fehlt; die Seite springt sonst zur ersten Lücke.
6. **„Daraus lernen“** (Grafikkarte): Videos, die die Maschine noch nie gesehen hat, sieht sie sich zuerst an, einige Minuten je Video. Danach lernt das Netz
   aus allen fertigen Videos zusammen mit den annotierten. Am Ende steht da, wie viele Schritte es im Vergleich findet, jeweils auf Videos, die es nicht
   kannte. Eingesetzt wird es erst mit „Übernehmen“; das alte Modell bleibt liegen (`data/models/`).

**Wo es gespeichert wird:** Jede Eingabe landet sofort in `data\bewertung\<gruppe>_<name>.json`. Fertige Videos stehen zusätzlich in `Annotations.xml` neben den Videos,
im selben Excel-Format wie die von Hand gepflegten Tabellen. Zeilen, die du dort in Excel ergänzt, bleiben erhalten; vor dem Überschreiben einer von Hand
geänderten Datei wird der alte Stand als `Annotations_vorher_<zeit>.xml` gesichert. Messen lassen sich die Videos dann wie jedes andere Set:

```powershell
.venv\Scripts\python scripts\evaluate_videos.py --annotations Bewertungs_Videos\Annotations.xml --out data\from_video_bewertung
```

**Privat:** Videos, Eingaben, Auswertungen und diese Tabellen ignoriert Git vollständig (`.gitignore`; `tests/test_bewertung.py` prüft jeden Ort, an den die
Oberfläche schreibt). Sie verlassen den Rechner auch sonst nicht. Wer sie sichern will, muss sie selbst kopieren.

- **Korrektur statt Note:** Eine Note sagt nur, dass etwas falsch war. Eine Korrektur sagt, was richtig ist, und ergibt ein Label für jedes Bild. Verstärkendes
  Lernen aus Noten bräuchte tausende davon. Sein eigenes Verhalten übt der Roboter dagegen in der Simulation, die jede Folge selbst bewertet.
- **Gelernt wird aus den Zeiten und aus dem Ziel** („auf“ oder nicht). Gegenstand, Tischkante und Simulationsfehler werden gesammelt und zeigen, wo
  Verfolgung und Raumlage danebenliegen.
- **Am meisten helfen neue YouTube-Videos.** Bei den schon von Hand annotierten Sets lernt das Netz aus deren Tabelle; diese Dateien liest
  die Oberfläche nur.
- **Die YouTube-Testhälfte ist gesperrt** und lässt sich auch umbenannt nicht hochladen. Sonst könnten wir am Ende nicht mehr ehrlich messen.
- Es läuft immer nur ein Auftrag, und er wartet, bis genug Grafikspeicher frei ist.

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
| `python scripts/inspect_cuts.py --dir data/from_video_setb --videos Test_Videos_2` | Kontrollbilder je Schnitt (Bilder davor/danach, Tragephasen) – zeitverzögerte Schnitte erkennen |
| `python scripts/inspect_objects.py --png` | Schritte der letzten Auswertung gegen die Annotation: Greif-/Trage-Recall, Präzision, Zeitleiste (`data/eval/carries_*`; `--annotations … --dir …` für andere Sets) |
| `python scripts/end_to_end.py --set <Name> <bericht.csv> <yield.json>` (mehrfach) | Ehrliche Ende-zu-Ende-Zahl: Clips ganz verstanden × Policy-Erfolg, Verlust-Trichter und Fehlerstufe je Clip (`data/eval/e2e_*.md`) |
| `python scripts/watch_videos.py --zuschauer qwen --blicke ganz,nah,fein` | Zuschauer (lokal) sehen sich die Videos an; auch `intern` und `handlung` (Blicke `lang,kurz,fein`), beide einmalig laden mit `python scripts/setup_assets.py --gremium` (6 GB) |
| `python scripts/train_understanding.py agenten --modus ohne --gemeinsam qwen+handlung` | Gremium: Agenten trainieren, abstimmen lassen, zurückspulen; Bericht `data/eval/verstehen_gremium_*.md` |
| `python scripts/train_understanding.py modell --nur-dekodierung` | Gleiche Netze, nur die Dekodier-Werte neu bestimmen (Sekunden, ohne GPU) |
| `python scripts/train_understanding.py modell` | Fertiges Modell für `--verstehen netz` anlegen (alle annotierten Clips; dazu Vorhersagen, die den jeweiligen Clip nicht kennen) |
| `python scripts/train_understanding.py modell --korrekturen` | Wie „Daraus lernen“ in der Oberfläche: auch aus geprüften Videos lernen, Ergebnis als `data/models/kandidat_<zeit>/` |
| `python scripts/ausweichen.py --auftraege 3600` | Ausweich-Übungen (Start am abgelegten Würfel oder Stapel, am Rand, Würfel im Weg); `run_multistep.py` erzeugt sie auch selbst (`--uebungen`). `--probe <policies>` prüft, ob eine Policy es kann |
| `python scripts/train_understanding.py modell --nur-relation` | Nur „auf oder nicht auf“ neu lernen (Sekunden); `--relation regeln` bei der Auswertung nimmt stattdessen die alten Regeln |
| `python scripts/train_understanding.py fremd --modus ohne --groessen standard --eingaben hand,plus,plus_gezielt --nur-rechnen` | Verstehens-Netz trainieren und ungesehen bewerten (eigene Clips, YouTube-Entwicklung); weitere Schritte `lehrer`, `beobachter`, `sicherheit` siehe `--help` |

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
   erkannt und teilen sich Kamera und Koordinatensystem. **Eingeblendete Hochkant-Aufnahmen** (schwarze Seitenbalken,
   auf YouTube häufig) werden erkannt; die Kamerageometrie sieht nur den Bildinhalt. Überbrückt werden nur
   Einstellungen ohne Hand (z. B. schwarzer Vorspann) oder ganz ohne erkennbare Tischebene – nie alle.
   **Zeitverzögerte Schnitte** (die neue Einstellung wiederholt ein Stück der Handlung aus einer anderen Perspektive,
   `vidlearn/video/replay.py`): Erkannt wird eine Wiederholung nur mit zwei Belegen – dasselbe Objekt wird vor dem
   Schnitt abgelegt und kommt zur Ruhe, ist gleich danach wieder in der Hand und kommt erneut zur Ruhe (in einer
   durchgehenden Szene kaum möglich; der Abstand der Ruhezeitpunkte ist der Startwert für die Länge), *und* das Tempo
   der Hand in 3D (unabhängig von der Kamerarichtung) und ihre Öffnung stimmen über [Schnitt − d, Schnitt] und
   [Schnitt, Schnitt + d] überein. Bewegung allein trennt nicht (kurze Fenster passen auch bei durchgehenden
   Schnitten). Die Einstellung wird dann geteilt: Die Wiederholung wird übersprungen (keine Tragephasen, **der
   Roboter wartet**), die Fortsetzung schließt zur selben Weltzeit an. TT2: Der Schnitt bei 12,7 s wiederholt 5,6 s;
   vorher legte der Roboter das Messer ein zweites Mal ab (75 cm Weg mit geschlossenem Greifer), jetzt steht er still.
   Prüfwerkzeug: `scripts\inspect_cuts.py` (Kontrollbilder vor/nach jedem Schnitt). `--no-replays` schaltet ab. Schritte, die über einen Schnitt laufen, sichert `--zustandswechsel`
   (Standard, Abschnitt „Schritte über Schnitte hinweg“); `--no-zustandswechsel` schaltet das ab. Schritte ohne erkannte Hand ergänzt `--ortswechsel` (Standard, Abschnitt „Fehlende
   Schritte aus Ortswechseln“); `--no-ortswechsel` schaltet das ab.
2. **Handerkennung** (MediaPipe HandLandmarker, bis zu 2 Hände): 21 Landmarks pro Frame, 2D im Bild + metrisch in 3D.
   Beide Hände werden **gemeinsam** verfolgt (seit 03.12.): Doppelte Erkennungen derselben Hand (MediaPipe meldet eine
   Hand gelegentlich zweimal, leicht versetzt) werden zusammengefasst; keine Spur startet auf der Hand der anderen,
   und nach einer Lücke übernimmt keine Spur die Hand, der die andere gerade folgt (vorher sprang die Spur der
   greifenden Hand, die kurz das Bild verließ, auf die ruhende – in 12 Clips). Das Links/Rechts-Label von MediaPipe
   dient nur zum Start (es weicht in bis zu 11 % der Bilder vom Mehrheitslabel der Spur ab). Pro Einstellung wird die
   Hand genommen, **die mit dem Objekt hantiert** (an einer Objekterkennung *und* in Bewegung – eine ruhende Hand neben
   den Objekten zählt nicht); bei Gleichstand bleibt es über den Schnitt dieselbe Hand. `--hand left|right` erzwingt eine.
3. **Objekt finden und verfolgen** (`--object auto`, Standard):
   - **Greifzentriert (Standard seit 01.12., `--tracker greifen`):** Die Hand bestimmt, welches Objekt relevant ist –
     nicht der Name. Je Einstellung werden Greif-Kandidaten gesucht (die Hand verweilt und zieht danach weg; dazu
     Orte der Objekterkennung, die nach Handkontakt leer werden; zu Beginn jeder Einstellung nach einem Schnitt das
     Objekt in der Hand). Im letzten freien Bild *vor* dem Greifen markiert **SAM 2.1** das Objekt an der späteren
     Greifstelle (Hand-Landmarks als Gegenpunkte) und verfolgt die Maske vorwärts. Unter SAMs Maskenvorschlägen (Teil
     / Fläche / ganzes Objekt) wählt eine Box der Objekterkennung an der Greifstelle die passende Größe – sonst nähme
     SAM beim Zauberwürfel ein einzelnes Farbfeld. Eine **Tragephase** zählt nur, wenn sich die Maske deutlich mit
     einer Hand daran bewegt (Objekt-Evidenz an der Hand); Masken auf Hand, Arm oder Tisch, nur verdeckte oder kurz
     angestupste Objekte und Bewegungen unter 0,5 s (Arm verdeckt einen Gegenstand im Hintergrund) werden verworfen.
     **Abgelegt** ist das Objekt, wenn eine Hand es sichtbar zur Ruhe bringt und sich dann löst (nicht, wenn es nur
     still in einer unsichtbaren Hand hängt oder teils aus dem Bild ragt). Über einen Schnitt gilt „in der Hand“ nur
     weiter, wenn in der nächsten Einstellung eine Maske an der Hand mitläuft. Danach werden **alle Tragephasen
     gemeinsam Objekten zugeordnet** (Strahlsuche): Ort bei gleicher Kamera, Aussehen (**DINOv2**-Einbettung der
     freien Ansichten, auch über Kamerawechsel), Begriffsgruppe der Objekterkennung. Ausgabe im Format des bisherigen
     Trackers (Schritte, Stapel, Namen), dazu die Handspur „Hand am Objekt“ fürs Retargeting. Die teuren Tragephasen
     werden als `<name>_carries.pkl` zwischengespeichert; ohne SAM (Extra `segment` fehlt) gilt automatisch der
     Zustands-Tracker. Prüfwerkzeug: `scripts\inspect_objects.py` (erkannte gegen annotierte Tragephasen, Zeitleiste).
   - **Erkennung per Text-Prompt** (`--object-prompt`, englische Begriffe, kommagetrennt; Standard `auto` = vom Drehbuch
     bestimmt, ohne Bild-Sprach-Modell `toy cube,rubik's cube,puzzle cube,cube`) mit **YOLOE-26** auf allen Frames. Mehrere Umschreibungen sind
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
   - **Bisheriger Zustands-Tracker** (`--tracker zustaende`, Rückfall ohne SAM) – **Zustandsfolge mit physikalischen
     Regeln** (Viterbi über den ganzen Clip): Pro Frame ruht das Objekt an
     einem Ort oder ist in der Hand. Es bewegt sich nur mit der Hand, springt nie zwischen Ruheorten, ein Ort ist
     nach dem Greifen leer und vor dem Ablegen frei, ein Ruheort muss einmal *ohne* Hand sichtbar sein, und das
     Farbprofil muss zum Objekt passen. Startobjekt = anfangs da, von der Hand angesteuert, am Ende verschwunden.
     In der Hand (verdeckt) folgt das Objekt der Hand. So wird z. B. eine liegend gegriffene und stehend
     abgestellte Figur richtig verfolgt und nicht mit der danebenliegenden Maus verwechselt. Mindestdauern
     verhindern Flackern (kein Augenblick „abgelegt“ zwischen zwei Tragephasen); über Schnitte: ruht ein Objekt,
     beginnt die nächste Einstellung ruhend, und eine Hand hält auch nach der Verfeinerung der Zeitpunkte höchstens
     ein Objekt.
   - **Zeitpunkte wie von Hand annotiert:** *Aufnahme* = Mitte der Ruhephase der Hand am Objekt vor dem Anheben
     (Hand kommt an, Finger schließen), *Ablage* = Moment, in dem sich die Hand vom abgestellten Objekt löst. Dazu
     wird lokal die Objektbewegung gemessen (ein kurzer Stups ohne Verschiebung zählt nicht) und die Bewegung des
     Handtellers relativ zum Objekt ausgewertet.
   - Rückfall ohne Detektor/Treffer: Veränderungserkennung (`--object change`); manuell: `--object mark` oder
     `--object-box x,y,w,h --object-time s`. Ohne Objekt (`--object none`): Daumen-Zeigefinger-Abstand.
4. **Kamerageometrie automatisch** (MoGe-2, pro Einstellung): Bildwinkel und Tischebene (RANSAC in der
   3D-Punktwolke um das ruhende Objekt) → Neigung und Rollen; „vorwärts“ = Richtung des Unterarms (die Person
   steht beim Roboterfuß). Eine aufrecht gehaltene Kamera sieht den Tisch von oben: Schätzungen, bei denen
   Tisch-„oben“ im Bild nach unten zeigt oder die Kamera um mehr als 60° gerollt wäre, verlieren gegen plausible
   (sonst andere Bilder bzw. die dominante Ebene des ganzen Bildes) – MoGe hatte die TT1-Hauptkamera auf den Kopf
   gestellt, links und rechts waren in der Simulation vertauscht. `--pitch`/`--fov` übersteuern die Schätzung.
5. **3D-Rekonstruktion:** Aus 2D-Bildpunkten und metrischer Handform wird pro Frame die Position der Hand
   im Kameraraum bestimmt (lineares Ausgleichsproblem). Greifpunkt = Mitte zwischen Daumen- und
   Zeigefingerspitze. Ist die Hand am Bildrand abgeschnitten, wird die Tiefe aus den Nachbarframes interpoliert.
6. **Retargeting:** Kamera → Tischkoordinaten, an Schnitten stetig verbunden; erster Greifpunkt →
   Würfelposition, letzter Ablegepunkt → Zielzone (Szene wird nachgestellt und gespeichert). Kehrt das Video nach einer
   eingeschobenen Einstellung (z. B. Nahaufnahme) zu einer bekannten Kamera zurück, wird auch dort Stetigkeit
   hergestellt: Der Versatz am Schnitt wird linear über die eingeschobene Einstellung verteilt (vorher sprang die
   Bahn um 30–45 cm, mit dem Würfel in der Hand). Über einen Schnitt wird nicht interpoliert, ein Greiferwechsel genau
   am Schnitt gehört zur neuen Einstellung, und nach einem Sprung wartet der Greifer, bis der Arm angekommen ist.
   Anpassungen an den Roboter:
   - Höhenkorrektur an allen Greif-/Ablegepunkten; beim Tragen nie unter Greifhöhe (Objekt kann nicht in den Tisch)
   - **Mehrschritt-Szenen entzerrt:** Stellvertreter-Würfel stehen mindestens 9 cm auseinander (offene Finger dürfen
     den Nachbarn nicht treffen); Startlagen und freie Ablagen werden dazu minimal verschoben, die Bahn folgt
   - **Sicherheitstrichter:** außerhalb der Tragephasen bleibt der Greifer über der Objektoberkante, solange er
     nicht über dem Objekt zentriert ist (eine Hand darf sich seitlich nähern, ein Parallelgreifer würde schieben)
   - vor jedem Greifereignis kurz beruhigen, danach Greifer schalten und halten; Anfahrt aus der Home-Pose
   - **Objekte an ihrer Lage aus dem Video:** Bewegte Objekte stehen dort, wo die Hand sie greift (dort greift auch
     die Bahn). Nie bewegte **Bezugsobjekte** („neben der Maus“) werden über ihre Bildbox auf den Tisch projiziert –
     mit derselben Kamera, Verankerung und demselben Maßstab wie die Handbahn (`retarget.image_to_robot`) – und als
     ruhender Würfel aufgestellt; „neben X“ wird zu einem eigenen Ziel neben dem Würfel von X (Versatz aus dem
     Video, Mittenabstand 6,5–15 cm, damit sich die Würfel-Stellvertreter nicht überlappen), und die Bahn wird über
     X angehoben, wo sie es sonst streifen würde. Bezüge werden nur in Bildern derselben Kamera wie das Ablegen
     gemessen (auch in einer späteren Einstellung derselben Kamera – vorher landete in TT1 das Buch, in einer
     Nahaufnahme gemessen, 24 cm daneben). Liegt X weiter als 15 cm vom Ablagepunkt (großes Objekt, Mitte weit von
     der Kante), bleibt es an seiner Lage stehen und die Ablage wird ein freies Ziel – statt X heranzurücken. Ein
     Bezug, der auf einem anderen Objekt läge (meist ein Schein-Bezug), wird nicht aufgestellt. Objekte, die die
     Erkennung gar nicht findet (falscher oder fehlender Prompt), fehlen auch in der Simulation.
   - **Unterlagen mit gemessenen Maßen** („auf X“, X nie bewegt, z. B. eine flache Verpackung): Eine Box unter dem
     abgelegten Objekt, die es waagerecht enthält, darunter hervorragt und höchstens 3 × so groß ist, gilt als
     Unterlage und geht anderen Bezügen vor (Teil G; die Ablegehöhe aus der Handbahn ist Rauschen und zählt nicht mehr,
     Teil E). X wird als Quader aufgestellt: Grundfläche aus der Bildbox, Höhe 3 cm; die Bahn legt auf seiner Oberseite
     ab und hält über einem Würfel darauf entsprechend mehr Abstand. Ob „auf“ gilt, entscheidet das Bild des
     abgelegten Objekts: Liegt der Ablagepunkt der Handbahn neben der gemessenen Unterlage, wird sie darunter
     geschoben (seit 13.12., S3a). Nur wenn „auf“ allein aus dem gemessenen Abstand folgt, wird der Schritt bei mehr
     als 5 cm Abweichung wieder „neben X“.
   - **Nie bewegte Objekte** (Option `--static-objects`, kein Standard – Ausbeute der Policy sinkt, siehe Teil D): Die Kontext-Erkennung sucht im
     Anfangszustand (handfreie Bilder der ersten Einstellung) weitere Objekte – zweite Tasse, Maus, Buch – und stellt
     sie als ruhende Würfel an ihren Fußpunkt (Unterkante der Box auf dem Tisch plus halbe Breite; die Boxmitte
     eines hohen Objekts liegt bei flacher Kamera weit über dem Tisch). Wo gegriffen oder abgelegt wird, bleibt Platz
     für die Finger; ein Objekt wird dafür höchstens 5 cm verschoben, sonst ausgelassen; die Bahn wird darüber
     angehoben.
7. **Bewertung** in der Simulation (Erfolg, Tracking-Fehler) und optional Kontrollvideos:
   `--preview` (Hand, Objektbox – gelb ruht, rot in der Hand – und Greifzustand), `--compare` (Video und
   Simulation nebeneinander; bei Neigung ≥ 60° mit der passenden Sim-Kamera `overhead`).
8. **Verstandene Schritte in Worten** (`task/language.py`): aus der TaskSpec werden deutsche Sätze, z. B. „Die Hand nimmt
   das Trinkglas und stellt es auf das Holzbrett. (11,9–17,2 s)“. Sie stehen im Vergleichsvideo rechts auf einer Tafel
   (der laufende Schritt ist hervorgehoben) und in `<name>_schritte.txt`. Die Sätze zeigen genau das, was die Pipeline
   verstanden hat, also auch ihre Fehler (T1: „auf das Tablett“ – gemeint ist die Tischfläche). Für schon verarbeitete
   Videos ohne Neuberechnung: `.venv\Scripts\python -m vidlearn.task.language data\from_video_setb`.
   Neue Gegenstände, die dort als „Objekt „…““ erscheinen, in `NOUNS` ergänzen (Geschlecht, deutsches Wort).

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
Zielrelation, Bezugs-Gegenstand (seit 04.12., über die Namen in `evaluation.REF_TERMS`) und – bei mehreren Objekten –
das Objekt je Schritt. Stand (22 annotierte Videos,
`data/eval/report_20261124_102618.md`, Labels Stand 24.11.):

| | Video_1–6, 1_Figure, 30Grad | Video_7–15 | Mehrschritt Video_16–20 |
|---|---|---|---|
| Aufnahme: mittlerer Fehler | 0,24 s (88 % innerhalb ±0,5 s) | 0,62 s (62 %), 3 von 11 nicht erkannt | 0,84 s (55 %), 2 von 13 nicht erkannt |
| Ablage: mittlerer Fehler | 0,13 s (100 %) | 0,52 s (50 %), 5 von 11 nicht erkannt | 1,06 s (45 %) – Video_20 verfolgt das falsche Objekt (+5 s) |
| Simulation (Videobahn) | 8 / 8 | 6 / 9 (vorher 3 / 9) | 4 / 5 (Mehrschritt-Aufgabe, s. u.) |

**Ganz verstanden und ehrliche Ende-zu-Ende-Zahl (10.12.).** Jeder Bericht nennt jetzt, wie viele Clips *ganz*
verstanden sind (`evaluation.ClipVerdict`, `clips_from_rows`/`clips_from_csv`, `funnel`):
- alle annotierten Schritte erkannt;
- jeder Griff und jedes Ablegen innerhalb ±1 s (`E2E_TOL`);
- jede Relation richtig, mit frei = neben, weil der Ablageort derselbe ist; „Relation streng“ trennt sie.

Die CSV hat dafür die Spalte `schritte_erkannt`. `scripts/end_to_end.py` verbindet den Bericht mit der Ausbeute eines
`run_multistep.py`-Laufs auf denselben TaskSpecs. Ehrlich Ende-zu-Ende = Mittel über alle Clips von (Policy-Erfolg,
wenn ganz verstanden, sonst 0); ein Clip ohne Szene zählt als 0. Die bisherige Ausbeute prüft das Verstehen nicht:
Die Policy löst richtig und falsch verstandene Clips gleich oft. Ausgangswerte mit Labels (Berichte vom 04.12.,
Policies v7, `data/eval/e2e_ausgang_mit_labels.md`):

| | Training (22) | T1–T23 (23) | Set B (16) |
|---|---|---|---|
| Schritte richtig | 21 | 20 | 9 |
| + Zeiten ±1 s | 14 | 12 | 2 |
| + Relation = ganz verstanden (streng) | 12 (9) | 10 (5) | 1 (1) |
| Ausbeute wie bisher berichtet | 75 % | 68 % | 54 % |
| **ehrlich Ende-zu-Ende** (streng; ±2 s) | **43 %** (34; 58) | **32 %** (14; 48) | **3 %** (3; 5) |

**Ohne Labels (YouTube-Modus, 10.12.).** Die Objektnamen kommen dabei vom lokalen Qwen statt aus der Annotation:
`evaluate_videos.py --no-labels`, Ausgaben in `data/eval_ohne_labels/{train,test,setb}`, Berichte
`data/eval/{train,test,setb}_report_20261210_{130619,132303,134711}.md`. Die Ausbeute stammt von v7 (Läufe
`data/experiments/20261210_134715`, `…_140056`, `…_184436`), die Zusammenfassung steht in
`data/eval/e2e_ausgang_ohne_labels.md`.

| | Training (22) | T1–T23 (23) | Set B (16) |
|---|---|---|---|
| Schritte richtig | 21 | 19 | 9 |
| + Zeiten ±1 s | 13 | 12 | 1 |
| + Relation = ganz verstanden (streng) | 11 (9) | 11 (5) | 0 (0) |
| Ausbeute wie bisher berichtet | 75 % | 67 % | 56 % |
| **ehrlich Ende-zu-Ende** (streng; ±2 s) | **40 %** (34; 55) | **37 %** (18; 48) | **0 %** (0; 2) |

Ohne Labels sind die Werte praktisch gleich wie mit Labels (Training −1, T1–T23 +1 und Set B −1 ganz verstandene
Clips). Die Benennung ist also nicht der Engpass. Set B bleibt in beiden Fällen bei 0–1 von 16 Clips.

Auf Set B, dem YouTube-ähnlichsten Set (mehrstufig, Schnitte, Unterlagen), zählt die Diagnose vom 10.12. annotierte
und erkannte Schritte nach zeitlicher Überlappung:
- 9 Schritte sind richtig, 19 haben eine Zeit > 1 s daneben, 2 fehlen, 5 sind überzählig.
- **Schnitte innerhalb eines Schritts** sind der Haupttreiber: Liegt ein Schnitt zwischen Greifen und Ablegen, ist der
  Schritt nur in 2 von 16 Fällen richtig, ohne Schnitt in 7 von 14.
- Die Ablagen > 1 s daneben haben zwei Hauptursachen:
  - Die Hand bleibt 1,5–3,5 s am schon ruhenden Objekt (8 Fälle). Physikalisch ist das fast harmlos.
  - „Am Schnitt abgelegt“, obwohl das echte Ablegen erst in der nächsten Einstellung kommt (5 Fälle).
- Dazu kommen 9 verfehlte „auf X“.

Das ist der Ansatzpunkt des Plans vom 10.12.; die Ergebnisse daraus (S3a, `--zustandswechsel`, S3b, `--ortswechsel`) folgen.

**„auf X“ entscheidet das Bild (S3a, 13.12., Standard).** Bis dahin machte das Aufstellen der Szene aus einem im Bild
erkannten „auf“ wieder „neben“, wenn der Ablagepunkt der Handbahn mehr als 5 cm neben der projizierten Unterlage lag.
Diese Regel griff (mit Labels) in allen drei Sets nur dreimal (TT5 zweimal, TT6), jedes Mal falsch. Ohne sie (Berichte
`data/eval/{train,test,setb}_report_20261213_{221521,221910,221039}.md`, Ausbeute `data/experiments/20261213_222600`):
- Training und T1–T23 sind unverändert.
- Set B: Relationen 13 → 15 / 28, Videobahn 12 → 13 / 16, ganz verstanden 1 → 2 / 16 (TT5).
- **Ehrlich Ende-zu-Ende Set B: 3 → 8 %**; der Vorsprung bleibt bei jeder Toleranz von 0,5 bis 2 s.
- Die berichtete Ausbeute sinkt leicht (54 → 53 %): Auf eine Unterlage zu legen ist schwerer als auf ein freies Ziel
  (TT5 80 → 75 %, TT6 33 → 22 %). Die Aufgabe ist jetzt aber die richtige.

**Schritte über Schnitte hinweg (`--zustandswechsel`, 14.12., Standard).** Zwei Regeln wirken nur an Schnitten; mit
`--no-zustandswechsel` sind sie aus:
- **Fortsetzung über das Objekt:** Ist am Schnitt ein Objekt in der Hand und danach keine Hand erkannt (oft sind nur
  Finger am Bildrand), galt es bisher als „am Schnitt abgelegt“. Jetzt wird das Objekt selbst in der neuen Einstellung
  gesucht und bis zum Abstellen verfolgt. Findet sich dort kein Ablegen, bleibt es beim Schnitt.
- **Doppelte Ablage entfällt:** Beginnt eine Einstellung mit einem Objekt „in der Hand“, das kurz vor dem Schnitt schon
  abgelegt wurde, wiederholt die neue Ansicht nur das Ablegen. Der Schritt zählt nicht noch einmal.

Training und T1–T23 bleiben in allen Kennzahlen gleich, mit und ohne Labels. Set B (jeweils mit S3a):

| Set B | mit Labels: vorher → jetzt | ohne Labels: vorher → jetzt |
|---|---|---|
| Schrittzahl je Clip richtig | 9 → 11 / 16 | 9 → 9 / 16 |
| Relationen richtig | 15 → 16 / 28 | 12 / 27 → 13 / 26 |
| Greifen / Ablegen ±0,5 s | 50 / 33 → 57 / 37 % | 48 / 35 → 58 / 40 % |
| Videobahn | 13 → 13 / 16 | 14 → 13 / 16 |
| Ausbeute (v7) | 53 → 55 % | 56 → 59 % |
| ganz verstanden | 2 → 3 / 16 | 1 → 2 / 16 |
| **ehrlich Ende-zu-Ende** | **8 → 13 %** | **6 → 11 %** |

- Der Gewinn der ehrlichen Zahl hängt allein an TT8, dessen Ablegen mit −0,99 s knapp in der Toleranz liegt; bei
  ±0,5 s Toleranz sind beide Fassungen gleich. Übernommen wurde die Fassung deshalb wegen der Schritte: Ohne Labels, nach
  Zeitüberlappung zugeordnet, steigen die richtigen Schritte von 8 auf 10 und die überzähligen sinken von 6 auf 3 (TT4,
  TT6, TT11); kein Clip verliert einen richtigen Schritt. Die Schrittzahl zeigt das nicht, weil sie bei TT4 vorher
  zufällig stimmte (ein überzähliger Schritt statt des fehlenden).
- Kosten: TT15 wird jetzt richtig als „Würfel auf Würfel auf Schwamm“ verstanden, die Videobahn scheitert dort aber
  (Policy 8 → 20 %).
- Berichte mit Labels `setb_report_20261213_{221039,222555}.md`, Ausbeute `20261213_{222600,224746}`. Ohne Labels
  `setb_report_20261213_231324.md` und `setb_report_20261214_145120.md`, Ausbeute `20261214_{152912,150727}`,
  Zusammenfassung `data/eval/e2e_ohne_labels_20261214.md`.

**Größenschranke für Bezüge je Kamera (S3b, 14.12., Standard).** Was als Bezug infrage kommt, darf höchstens ein
Mehrfaches der Handgröße messen. Diese Handgröße war bisher ein Wert für den ganzen Clip. Nach einem Schnitt auf eine
nähere Kamera erscheinen Hand und Gegenstände aber größer (über alle Schnitt-Clips 0,4- bis 2,2-mal so groß), und richtige
Bezüge fielen als „zu groß“ heraus: In TT6 war das Buch mit Score 0,9 erkannt und wurde trotzdem verworfen. Jetzt zählt die
Handgröße in der Kamera, in der das Objekt abgelegt wird (bei weniger als 10 Bildern mit Hand weiter der ganze Clip).

Training und T1–T23 bleiben gleich, mit und ohne Labels. In Set B ändern sich nur TT6 #2 („neben“) und #3 („auf“); beide
sind jetzt richtig und TT6 ist damit ganz verstanden. Beide Spalten mit der Klarstellung zu TT16 #2 gerechnet:

| Set B | mit Labels: vorher → jetzt | ohne Labels: vorher → jetzt |
|---|---|---|
| Relationen richtig | 17 → 19 / 28 | 14 → 16 / 26 |
| ganz verstanden | 3 → 4 / 16 | 2 → 3 / 16 |
| Ausbeute (v7) | 55 → 55 % | 59 → 59 % |
| **ehrlich Ende-zu-Ende** | **13 → 14 %** | **11 → 13 %** |

Schritte, Zeiten und Videobahn sind gleich. Der Vorsprung bleibt bei 1,0, 1,5 und 2,0 s Toleranz; bei 0,5 s sind beide
gleich, weil TT6 dort an den Zeiten scheitert. Er hängt an diesem einen Clip, und dessen Aufgabe löst die Policy nur zu
20 %. Berichte `setb_report_20261214_{161346,162541}.md`, Ausbeute `20261214_{211947,213744}`.

**Fehlende Schritte aus Ortswechseln (`--ortswechsel`, 16.12., Standard).** Gegenstände bewegen sich nicht von selbst. Sieht die
Objekterkennung ein Objekt erst an der einen, dann an einer anderen Stelle ruhen, wurde es getragen, auch wenn dabei keine Hand
erkannt wurde (T15: nur Arm und Finger am Bildrand). Solche Schritte werden mit SAM nachverfolgt und ergänzt. Dasselbe gilt,
wenn ein Objekt gleich nach einem Schnitt schon in Bewegung ist, obwohl am Schnitt nichts in der Hand erkannt war (TT3). Über
61 Clips waren 243 von 247 Ortswechseln schon durch Tragephasen gedeckt, die übrigen 4 gehören zu annotierten Schritten.

Dazu kommen vier Korrekturen, die auch ohne die Option wirken:
- **Fortsetzung nach einem Schnitt:** Ist das getragene Objekt sicher in Bewegung zu sehen, muss die verfolgte Maske darauf
  liegen. In T22 war sie auf der Verpackung samt Tisch statt auf dem Würfel.
- **„auf“ braucht 60 % waagrechte Überlappung** (vorher 50 %). Bei der Hälfte läge die Mitte über der Kante und das Objekt würde
  kippen. Der knappste echte Stapel liegt bei 65 %, T22 (daneben) bei 51 %.
- **„auf X“ wird widerlegt**, wenn X später weggetragen wird und das Objekt liegen bleibt (T15).
- **Wiedererkennung:** Widerspricht die Ansicht nach dem Ablegen der davor, zählt die davor. Fehlt der Name auf einer Seite der
  Tragephase, zählt der der anderen.

Training bleibt gleich. Es ändern sich nur T15, T22 und TT3:

| | mit Labels: vorher → jetzt | ohne Labels: vorher → jetzt |
|---|---|---|
| T1–T23 Schritte richtig | 20 → 22 / 23 | 19 → 21 / 23 |
| T1–T23 Relationen | 17/33 → 18/35 | 17/33 → 18/35 |
| T1–T23 Ausbeute (v7) | 68 → 69 % | 67 → 68 % |
| T1–T23 **ehrlich Ende-zu-Ende** | **32 → 36 %** | 37 → 37 % |
| Set B Schritte richtig | 11 → 12 / 16 | 9 → 10 / 16 |
| Set B Relationen | 19/28 → 20/29 | 16/26 → 17/27 |
| Set B Ausbeute (v7) | 55 → 54 % | 59 → 58 % |
| Set B **ehrlich Ende-zu-Ende** | 14 → 14 % | 13 → 13 % |

Die Videobahn gelingt gleich oft (T1–T23 21 bzw. 19, Set B 13). In TT3 (87 → 75 %, ohne Labels 97 → 75 %) und T22 (33 → 22 %) sinkt
die Ausbeute, weil die Aufgabe jetzt alle Schritte enthält und damit schwerer ist; T15 steigt von 40 auf 78 % (ohne Labels 55 → 77 %).

**Einschränkung:** Der Gewinn der ehrlichen Zahl hängt an T15 allein; bei ±0,5 s verschwindet er. T22 und TT3 scheitern noch an
den Zeiten (T22: Greifen +2,4 s, TT3: Ablegen −1,6 s). Die Regeln sind an genau diesen drei Clips entstanden. Ob sie auf neuem
Material helfen, zeigt erst der YouTube-Pilot. Berichte mit Labels `test_report_20261214_235635.md`,
`setb_report_20261216_195917.md`, `train_report_20261216_200532.md`, ohne `test_report_20261216_201014.md`,
`setb_report_20261216_202811.md`, `train_report_20261216_213422.md`, Ausbeute `20261216_{213640,214335}`.

**Stand der ehrlichen Zahl** (Training / T1–T23 / Set B): **43 / 36 / 14 %** mit Labels, **40 / 37 / 13 %** ohne.

`run_multistep.py` bricht nicht mehr ab, wenn sich für eine Aufgabe nicht jede Zufallsszene stellen lässt (TT11 ohne Labels: fünf
Objekte, darunter eine 12 × 40 cm große Unterlage). Solche Zufallsszenen entfallen mit Hinweis im Bericht, die
Ausbeute in den Video-Szenen wird trotzdem gemessen.

Video_7–15 waren zunächst zurückgehalten (vorher: 3 / 9) und sind inzwischen **Abstimmungsdaten**; das ungesehene
Testset ist jetzt T1–T19 (nächster Abschnitt). Die Mehrperspektiven-
Clips mit Controller (Schrägsicht ↔ Draufsicht) scheiterten nicht an der Kamerasperre, sondern daran, dass nach dem
Schnitt das Farbprofil aus der Schrägsicht mit der Draufsicht verglichen wurde – der Ablageort wurde dadurch
ausgeschlossen. Seit Einstellungen, die mit dem Objekt in der Hand beginnen, Ablageorte nicht mehr nach Farbe sperren,
gelingen Video_9/10/11. Offen: Video_12 (zweimal bewegtes Spielzeugauto, Ablegen nicht erkannt), Video_14 (vier
Einstellungen, falscher Startort), Video_15.

### Testset T1–T23 (seit 26.11. Abstimmungsdaten)

```powershell
.venv\Scripts\python scripts\evaluate_videos.py --annotations Test_Videos\Test_Annotations.xml --out data\from_video_test
.venv\Scripts\python scripts\run_multistep.py --tasks-dir data\from_video_test --policies <ordner>\policies --no-standard
```

**Status:** T1–T19 (25.11.) und die Schnitt-Clips T20–T23 (26.11.) wurden zunächst ungesehen gemessen (Abschnitte
unten). Seit „Verstehen 2.0“ (Abschnitt am Ende) wird gezielt an ihnen verbessert – sie sind damit
**Abstimmungsdaten**. Ein neues ungesehenes Set B steht aus (siehe „Nächste Phasen“).

19 neue Clips (`Test_Videos/`): Einzelschritt mit neuen Objekten (Kopfhörer, Tasse, Stift, Messer, weiße Box, Schere,
Locher, Würfel auf Verpackung), neuen Tischen und Neigungen (≈ 24–62°), dazu Mehrschritt-Clips mit neuen Objekten
und Kombinationen (Tasse zweimal versetzen, drei Objekte ablegen, „neben X“ mit liegen bleibendem Bezug, stapeln und
dann ein drittes Objekt daneben). **Nichts wurde an diesen Clips eingestellt** – die Ergebnisse liegen getrennt in
`data/from_video_test/` (die Phase-3-Datenmaschine liest nur `data/from_video/`), Bericht
`data/eval/from_video_test_report_20261125_202358.md` (mit Bezugsobjekten in der Szene; erster Lauf ohne:
`…_184959.md`). T1–T19 enthalten keine Schnitte; alle Schnitt-Clips aus `Trainings_Videos` (Video_6_hard, 8–11, 14,
15) sind Abstimmungsdaten. Der ungesehene Schnitt-Test sind **T20–T23** (eigener Abschnitt unten).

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
(Mehrschritt-Bahnen schon). **Entscheidung:** keine neue feste Regel in der Bahnumsetzung – die 1:1 kopierte
menschliche Bewegung scheitert realistisch am größeren Greifer; die Anpassung an den eigenen Körper soll der Roboter
aus den Folgen in der Simulation lernen (Leitprinzip, siehe „Nächste Phasen“). Gemessen wird deshalb auch die
*Policy* in der nachgestellten Szene („Ausbeute je Video“). Ein anderer Fehler wurde beim Prüfen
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

**Schnitt-Clips T20–T23** (ungesehen, Bericht `data/eval/from_video_test_report_20261126_194342.md`): Wechsel
zwischen einer Frontkamera (Person gegenüber, ≈ 35°) und einer Seitenkamera von der Tastatur aus (≈ 13–33°,
Weitwinkel); Stapeln auf die Handyverpackung, Figur auf Würfel, Röhrchen neben Verpackung, Würfel auf Würfel. T22 hat
laut Annotation zeitverzögerte Schnitte (die Seitenkamera zeigt das Ablegen auf der Verpackung ein zweites Mal).

| | Ergebnis |
|---|---|
| Aufnahme | 5 erkannt, Median 0,31 s zu früh, 60 % innerhalb ±0,5 s |
| Ablage | 5 erkannt, davon 2 genau (T21 #2, T23 #1); T21 #1 2,2 s zu spät, T23 #2 1,4 s zu früh, T22 14 s (alle drei Schritte zu einem verschmolzen) |
| Schrittanzahl / Objekt je Schritt / Relation | 2 von 3 Videos / 4 von 5 / 2 von 5 (T21 „Figur auf Würfel“ richtig) |
| Videobahn in ihrer Szene | T21, T22 gelingen; T23 scheitert; **T20 bricht ab** |

Ursachen (diagnostiziert, nichts geändert):
- **Kamera-Plausibilitätsprüfung verwirft 6 von 11 Einstellungen** (Ebenenanteil < 0,6, obwohl normale Tischansichten;
  Rollwinkel alle ≈ 0°). T20: beide Einstellungen verworfen → keine Einstellung übrig → Abbruch. T22: die ganze
  Seitenansicht mit Ablegen auf der Verpackung und dem Röhrchen-Schritt verworfen; T23: beide Frontansichten. Die
  Prüfung wurde auf den Abstimmungsclips eingestellt (dort sortiert sie den Nahaufnahme-Einschub in Video_6_hard
  aus) und ist für Schnitt-Videos zu streng; verwirft sie alle Einstellungen, sollte die beste verwendet werden statt
  abzubrechen.
- **Wiedererkennen ruhender Objekte nach einem Kamerawechsel:** T22 – das Röhrchen gilt direkt nach dem ersten
  Schnitt als „in der Hand“ (5,5–18 s, obwohl die Hand gerade den Würfel trägt) und verschmilzt alle Schritte; T23 –
  die beiden Würfel werden zu *einem* Objekt, das zwischen ihnen springt (Zeiten beider Schritte stimmen, Objekt und
  „auf“ nicht).
- **Ablegen kurz vor einem Schnitt** (T21 #1): Das Wegziehen der Hand ist nicht mehr zu sehen, die Ablage rutscht in
  die nächste Einstellung (+2,2 s).
- **Unterlage nicht im Prompt:** „auf Handyverpackung“ (T13, T18, T20–T22) ist nur erkennbar, wenn die Verpackung
  verfolgt wird; als Kontext wird sie zu „book“ in 20 cm Abstand.

**Verstehen 2.0** (gezielt an T20–T23 und den Beobachtungen aus den Vorschauvideos verbessert, Berichte
`data/eval/report_20261126_214020.md` / `…_215223.md` für die Trainingsclips und
`from_video_test_report_20261126_214622.md` / `…_215333.md` für T1–T23):

| Ursache | Änderung |
|---|---|
| Kameraprüfung verwarf normale Ansichten und alle eingeblendeten Hochkant-Aufnahmen (MoGe sah die schwarzen Balken) | Balken erkennen und nur den Bildinhalt auswerten; verworfen wird nur ohne erkennbare Tischebene, nie alle Einstellungen |
| ruhende Hand gewann am Schnitt (T23) | Hand muss an einem Objekt *und* in Bewegung sein; bei Gleichstand dieselbe Hand wie vor dem Schnitt |
| Zustand flackerte im Einzelbildtakt (T23) | Mindestdauern für Trage- und Ruhephasen |
| Röhrchen „gegriffen“, während die Hand den Würfel hielt; fehlendes Ablegen am Schnitt (T22) | Ereignisse genau am Schnitt erfasst; „eine Hand, ein Objekt“ auch nach der Verfeinerung der Zeitpunkte |
| Prompt „rubics cube“ (Tippfehler, ein Begriff) bei manuellen Läufen | Prompt-Aufbereitung in der Pipeline statt nur in der Auswertung |
| Unterlage (Verpackung) als „das Objekt selbst“ verworfen, nicht in der Szene | Unterlagen als Kandidaten, Ablegehöhe aus der Handbahn als Hinweis, Quader mit gemessenen Maßen in der Szene |

| Schnitt-Clips T20–T23 | vorher | nachher |
|---|---|---|
| Aufnahme gefunden / Median | 5 von 8 / 0,31 s | **8 von 8** / 0,35 s |
| Ablage gefunden / Median / innerhalb ±0,5 s | 5 von 8 / 1,36 s / 40 % | **8 von 8 / 0,15 s / 62 %** |
| Zielrelation richtig | 2 von 8 | 4 von 8 |
| Videobahn in ihrer Szene | 2 / 4 (T20 bricht ab) | 2 / 4 (T20, T21 gelingen) |

- **T20** läuft durch (Greifen −0,39 s, Ablegen −0,09 s, Simulation gelingt). **T22**: alle drei Schritte mit den
  richtigen Objekten (Würfel 2,7→7,2 s „auf Verpackung“, Röhrchen, Würfel 17,6→21,1 s; vorher zu einem Schritt
  verschmolzen); die Verpackung wird als Quader 12 × 7 × 3,7 cm gemessen (Höhe aus der Handbahn), aber nicht
  aufgestellt, weil dort der Stellvertreter des Röhrchens stünde – dessen Greifen ist geschätzt (YOLOE erkennt das
  Röhrchen in der Seitenansicht kaum, Score 0,06). **T23**: aktive Hand bleibt über den Schnitt gewählt; die beiden
  Würfel werden aber weiter zu einem Objekt verschmolzen (offen).
- **T1–T19 und alle Trainingsclips: unverändert** (Zeiten, Relationen, Simulation identisch); Video_14 Schritt 1 wird
  jetzt erkannt (Greifen −0,17 s, Ablegen +0,47 s).
- Der Höhenhinweis wirkt nur, wenn Greifen und Ablegen in derselben Kamera liegen (über Schnitte hinweg ist die
  Handhöhe nicht vergleichbar: T21 −5 cm, T23 +9,5 cm); bei T20/T21 zählt daher weiter nur das Bild.
- T21 Schritt 1 (+2,2 s): In der Seitenansicht liegt die Hand bis ≈ 8,8 s am Würfel – annotiert ist 6,61 s aus der
  Frontansicht (Abstellen statt Loslassen, oder auch dieser Schnitt ist zeitversetzt).

**Ausbeute auf T1–T23** (Policy v4 in der nachgestellten Szene jedes Clips, `data/experiments/20261127_200107/`): im
Mittel **71 %** über die 19 Clips mit Szene (14 davon ≥ 50 %); zählt man die 4 Clips ohne erkanntes Ablegen (T7, T9,
T12, T13) als 0, sind es **58 %**. Gemessen wird, ob die Policy die *erkannte* Aufgabe löst – ob diese zur Annotation
passt, zeigen die Tabellen oben. Bemerkenswert **T1**: Die 1:1 übertragene Videobahn schiebt den Tassen-Würfel weg, die
gelernte Policy löst dieselbe Szene zu **90 %**. Schwach: T22 (8 %), T16 (2 %), T14 (20 %), T23 (28 %), T6 (35 %) –
überwiegend Clips, deren Aufgabe schon falsch verstanden wurde.

### Ungesehenes Set B (TT1–TT16)

```powershell
.venv\Scripts\python scripts\evaluate_videos.py --annotations Test_Videos_2\Test_Annotations_2.xml --out data\from_video_setb `
    --goal-fix "TT6#1=auf Buch" --goal-fix "TT16#2=neben Tasse, neben Teller"
.venv\Scripts\python scripts\run_multistep.py --tasks-dir data\from_video_setb `
    --policies data\experiments\20261127_185012\policies --no-standard
```

16 neue Clips (29.11.), 12 davon mehrstufig, 15 mit Schnitten (1–4 je Clip), neue Objekte (Tasse, Taschenlampe,
Messer, Flasche, Orange, Trinkglas, Sonnenbrille, Taschentücher, zwei Controller, Kopfhörer, Schwamm) und viele
„auf X“-Ziele mit nie bewegten Unterlagen (Buch, Schneidebrett, Teller, Heft, Schwamm, Tasse). Ziele mit mehreren
Relationen („neben Orange, auf Schneidebrett“) zählen als richtig, wenn eine davon erkannt wird; TT6 „aus Buch“ ist
ein Tippfehler für „auf Buch“ (`--goal-fix`, die Annotation selbst bleibt unverändert), und TT16 #2 „auf Tasse“ meint
„neben Tasse, neben Teller“ (am 14.12. vom Nutzer bestätigt; Berichte bis dahin zählen den Schritt noch als „auf“). **Nichts wurde an Set B
eingestellt** (Bericht `data/eval/from_video_setb_report_20261129_182259.md`, Ausbeute
`data/experiments/20261129_182302/`). Set B bleibt eingefroren für eine zweite und letzte ungesehene Messung: ohne
Labels, mit dem lokalen Bild-Sprach-Modell.

| | Einzelschritt (4 Clips) | Mehrschritt (12 Clips, 26 Schritte) | zum Vergleich T1–T23 (Abstimmung) |
|---|---|---|---|
| Aufnahme: Median / innerhalb ±0,5 s | 1,75 s / 25 % | 6,3 s / 15 % (20 von 26 gefunden) | 0,41–0,83 s / 46–67 % |
| Ablage: Median / innerhalb ±0,5 s | 3,4 s / 50 % (2 von 4 gefunden) | 6,3 s / 24 % (17 von 26) | 0,15–0,92 s |
| Schrittanzahl richtig | 4 von 16 Videos | | |
| Relation richtig | 1 von 4 | 4 von 26 | |
| Videobahn in ihrer Szene | 1 / 4 | 4 / 12 | |
| Ausbeute (Policy v4 in der Szene) | 58 % über 13 Clips mit Szene (8 ≥ 50 %), 47 % mit TT7/TT8/TT13 als 0 | | 58 % (T1–T23) |

**Diagnose (nur beschrieben, noch nichts geändert):**
- **Falsche Schnitte durch Belichtung und Schatten:** TT14 hat 9 erkannte Schnitte, 4 echte – die übrigen liegen in
  derselben Draufsicht (Belichtungssprünge, großer Armschatten); die Kameragruppen-Erkennung ordnet sie sogar derselben
  Kamera zu. Ebenso TT11 (4 statt 2), TT1, TT12, TT13 (je +1). Naheliegende Korrektur: direkt aufeinanderfolgende
  Einstellungen derselben Kamera zusammenfassen.
- **Das bewegte Objekt als eigener Bezug:** „Tasse neben cup“ (TT1, TT3, TT5, TT6, TT9) – Nebenwirkung von Verstehen
  2.0: große Boxen unter dem Objekt dürfen als mögliche Unterlage den Filter „das Objekt selbst“ umgehen.
- **Unterlagen:** „auf X“ fast nie erkannt; „cutting board“ und „sponge“ fehlen im Wortschatz der Kontext-Erkennung.
- **Ähnliche Objekte:** zwei Controller (TT10, TT11, TT14) und zwei Würfel (TT15) werden verwechselt.
- **Lange Clips mit vielen Schnitten** (TT14, 45 s, 3 Schritte): Die Kette reißt.

**Zweite Messung ohne Labels** (lokales Bild-Sprach-Modell benennt die Objekte, `--no-labels`, Bericht
`data/eval/from_video_setb_nolabels_report_20261129_193330.md`): Greifen ±0,5 s 18 % (mit Labels 17 %), Ablegen 36 %
(26 %), Relation 4 (5), Videobahn 3 / 16 (5 / 16) – **ohne Labels ≈ mit Labels**. Qwen benennt die bewegten Objekte
meist richtig (Messer, Taschenlampe/Tasse/Flasche, Orange, Taschentücher, Controller, Kopfhörer, Schwamm), Fehler: TT10
Controller als „Würfel“, TT4 Flasche fehlt, TT16 „Taschentuchbox“ statt Würfel; Unterlagen nennt es oft richtig (Buch,
Schwamm). Damit ist Set B zweimal ungesehen gemessen und ab jetzt **Abstimmungsmaterial**.

**Verstehen 3.0** (29.11., an Set B): direkt aufeinanderfolgende Einstellungen derselben Kamera werden
zusammengefasst (TT14: 5 statt 9 Schnitte, TT1/TT13 jetzt genau richtig; TT11/TT12 nicht – dort erkennt die
Kameragruppierung die gleiche Kamera nicht); das bewegte Objekt zählt nicht mehr als eigener Bezug (Unterlage muss
unter dem Objekt hervorragen und breiter sein, Begriffe des Objekts selbst sind ausgeschlossen); Unterlagen im
Wortschatz der Kontext-Erkennung (Schneidebrett, Schwamm, …) plus die von Qwen je Clip genannten Unterlagen und Bezüge.
Ergebnis: Set B Greifen ±0,5 s 17 → 21 %, Relation 5 → 6, Videobahn 5 → 4 von 16; T1–T23 und Trainingsclips
unverändert. Der Hauptengpass von Set B liegt tiefer – in der Verfolgung mehrerer Objekte über lange Clips mit vielen
Schnitten (falsche Schritte und Objekte, Zeitfehler 10–20 s in TT1, TT10, TT11, TT14, TT15).
Getestet und verworfen: das größere Erkennungsmodell `yoloe-26l` (erkennt schwierige Objekte besser – Messer, schwarzer
Controller, Schwamm –, Set B Videobahn 4 → 6 von 16, aber Trainingsclips 75 → 62 % und T1–T23 14 → 13 von 23; die
Objektverfolgung ist auf `26s` abgestimmt). In TT14 gilt der Schwamm 21 s am Stück als „in der Hand“ und übernimmt auch
die Tragephase des Controllers: „in der Hand, unsichtbar“ ist bei unsicheren Erkennungen zu billig und wird über Schnitte
weitergereicht – das ist die nächste grundlegende Baustelle.

**Verfolgung 2.0 – greifzentriert** (30.11./01.12., Standard seit 01.12.; Ablauf siehe Phase 2, Schritt 3): Die Hand
bestimmt das relevante Objekt (SAM 2.1 an der Greifstelle, Objekt-Evidenz an der Hand, gemeinsame Zuordnung über
Ort und DINOv2-Aussehen). Dazu kamen Korrekturen, die beiden Trackern helfen: Kamera-Plausibilität (TT1 stand auf dem
Kopf) und Stetigkeit an Schnitten im Retargeting. Vergleich auf identischem Code (alt = `--tracker zustaende`):

| Set | Schritte richtig | Videobahn | Greifen ±0,5 s | Ablegen ±0,5 s | Objekt je Schritt |
|---|---|---|---|---|---|
| Trainingsclips | 19 → **20** / 22 | 19 → **20** / 22 | 68 → **78** % | 65 → 65 % | 10/11 → 13/13 |
| T1–T23 | 14 → **20** / 23 | 14 → **15** / 23 | 58 → **76** % | 43 → **61** % | 12/18 → 14/14 |
| Set B | 4 → **8** / 16 | 5 → 5 / 16 | 21 → **44** % | 26 → 24 % | 9/17 → 12/15 |

Berichte: alt `data/eval/report_20261201_125553.md`, `from_video_test_report_20261201_125826.md`,
`from_video_setb_report_20261201_130257.md`; neu `train_report_20261201_140505.md`, `test_report_20261201_141633.md`,
`setb_report_20261201_143148.md` (Ausgaben `data/eval_greifen/`); mit dem neuen Standard ohne `--tracker` identisch reproduziert in den Standardordnern (`report_20261201_144640.md`, `from_video_test_report_20261201_145929.md`, `from_video_setb_report_20261201_151738.md`). Die Schnitt-Korrekturen allein hoben den alten
Tracker auf den Trainingsclips von 17 auf 19 Videobahnen (Video_6_hard, Video_8/10 mit Nahaufnahme). Neu gelöst u. a.:
TT1 (Tasse und Taschenlampe über zwei Schnitte), TT14 (alle drei Griffe), Video_18 (3-Turm), T7/T9/T13 (Ablegen
gefunden), T16, Video_12. Offen bzw. schlechter: Relationen auf Set B (6 → 5); T17 – Verstehen jetzt vollständig
richtig (Verpackung frei, Locher auf Verpackung, Tasse neben Maus), die Videobahn scheitert aber an der Szene (große
Verpackung als 5-cm-Würfel, Locher und Tasse stehen 5 cm auseinander); T21 (zweiter Griff 5 s zu früh), Video_14 (vier
wechselnde Einstellungen, zweites Ablegen fehlt), TT4 (drei Tragephasen demselben Objekt zugeordnet), TT16 („auf“ als
„neben“ erkannt); TT8/TT13 ohne Tragephase (Hand perspektivisch verkürzt bzw. in der zweiten Einstellung nicht
erkannt).

**Szene entzerren (B2a, 01.12.):** Bei Clips mit richtigen Zeiten, deren Videobahn trotzdem scheiterte (T14, T17,
T22, TT5, TT16), standen die 5-cm-Stellvertreter 1–7 cm auseinander – reale Objekte stehen dicht (T14: Tasse direkt
vor der Verpackung, Würfel dahinter), und der Maßstab aus der Handgröße fällt eher zu klein aus (T14: Tassenweg 15 statt
rund 23 cm). Auch die aus den Masken projizierten Objektmitten liegen so dicht (T14: 2–4 cm), eine bloße „Lage aus
den Masken“ hilft also nicht. Dann trifft ein offener Greiferfinger den Nachbarwürfel (T14: 6,9 cm in
Öffnungsrichtung), oder der Sicherheitstrichter hebt Griff und Ablage über den Nachbarn. Jetzt werden in
Mehrschritt-Szenen die Startlagen minimal auseinandergeschoben, bis alle Würfel mindestens 9 cm Mittenabstand haben
(Finger ±4 cm + Fingerbreite + halbe Würfelkante), freie Ablagen ebenso von gerade ruhenden Objekten weg; die Bahn
folgt über die Lagekorrektur. Videobahn: Trainingsclips 20 → 20 / 22, **T1–T23 15 → 18 / 23** (T14, T22, T23),
**Set B 5 → 8 / 16** (TT5, TT6, TT16), kein Rückschritt (Berichte `data/eval/train_report_20261201_154256.md`,
`test_report_20261201_154538.md`, `setb_report_20261201_155012.md`). T17 scheitert jetzt erst beim Wegfahren nach
dem letzten Ablegen (der Greifer streift den kleinen Turm) – eine Eigenheit der abgespielten Bahn wie bei T1, bewusst
nicht im Retargeting korrigiert.

**Bezüge und Unterlagen treuer, nie bewegte Objekte (B2b/B2c, 01.12.):** „auf X“ nur noch, wenn der Ablagepunkt
höchstens 5 cm neben der gemessenen Unterlage liegt (sonst „neben X“; seit 13.12. nur noch für „auf“ aus dem
gemessenen Abstand, S3a); Bezüge nur in Bildern derselben Kamera wie das
Ablegen gemessen (Suchfenster 10 s dieser Kamera); weit entfernte Bezüge bleiben an ihrer Lage. Kennzahlen unverändert
(Videobahn 20/22, 18/23, 8/16; Relationen 26/32, 18/33, 5/27) – einzelne Treffer, die an einem falschen, in einer
anderen Einstellung gemessenen Bezug hingen (T23: „auf bottle“), fallen weg, andere kommen hinzu (T23 Schritt 1).
Nie bewegte Objekte (`--static-objects`): in 44 von 61 Clips 66 Objekte aufgestellt, Videobahn Set B 8 → 9 / 16
(TT3), sonst unverändert (Berichte ohne/mit: `data/eval/train_report_20261201_164551.md` / `…_165731.md`,
`test_report_20261201_164840.md` / `…_170041.md`, `setb_report_20261201_165334.md` / `…_170544.md`). Noch nicht
Standard: Darunter sind Doppelte (zweimal „computer mouse“ in T6), sehr große Objekte (Tastatur, Laptop) und vermutlich
bewegte Objekte, deren Startlage anders projiziert wurde (T23 „rubik“, Video_20 „cube“); die Wirkung auf die
Datenmaschine und die Ausbeute (die Policy kennt Szenen mit bis zu 3 Würfeln) ist ungemessen (gemessen in Teil D unten:
die Ausbeute sinkt, die Option bleibt Option). Offen: In TT1 erkennt
die Kontext-Erkennung das Buch in der Hauptkamera, „neben Buch“ wird aber abgelehnt – die Handbahn hält die Tasse für
9 cm höher abgelegt (flache Kamera: weiter hinten abgelegt wirkt höher) und verlangt dann eine Unterlage. *(Diese
Diagnose war falsch – siehe unten: das Buch fiel als „zu groß“ heraus.)*

**Wiederholungen nach Schnitten und Relationen (Teil C/E, 01.12. abends):**
- **Zeitverzögerte Schnitte** (Phase 2, Schritt 1): Über 24 Clips mit Schnitten schlägt die Erkennung nur bei TT2 an (Kontrollbilder bestätigen
  dort 5,6 s Wiederholung; weitere Wiederholungen ohne doppeltes Ablegen: TT2 am ersten Schnitt, TT6, T22). TT2: ein
  Schritt, Videobahn Erfolg, der Roboter wartet. Daneben: „gehaltene“ Masken nach Schnitten liefen oft auf einen Finger
  (TT6, T20) – ein Schutz verwirft Bilder, in denen die Maske geschrumpft ganz in der Handfläche liegt. (Ein Test schon
  im Markierungsbild schadete: gehaltene Objekte liegen in Nahaufnahmen ebenfalls fast ganz in der Handfläche und sind
  dort klein – Video_9, Video_6.)
- **Relationen ohne Ablegehöhe:** Die Höhe, die die Handbahn beim Ablegen gegenüber dem Greifen zeigt, ist Rauschen (30
  annotierte Ablagen: „auf“ −9,5…+1,9 cm, „neben“ −7,7…+8,5 cm, „frei“ −7,8…+8,6 cm, bei jeder Kameraneigung) – sie zählt
  nicht mehr; Unterlagen bekommen 3 cm Höhe.
- **Größenschranken mit robuster Handgröße:** Zeigt die Hand zur Kamera, schrumpft die Strecke Handgelenk–Grundgelenk;
  die Handbreite (über die 3D-Landmarks umgerechnet) hält das Maß (`hands.hand_sizes_px`). Verwendet nur für
  Größenschranken von Objekten (Bezüge, nie bewegte Objekte, Orte der Objekterkennung) – in den Bewegungsschwellen
  verschob sie Greifzeitpunkte um Sekunden. Schranke für Bezüge neu kalibriert (robuste Handgrößen: Fläche ≤ 2,0,
  größte Ausdehnung ≤ 3,0; Buch bleibt, Tastaturen/Kopfhörer fallen heraus). Damit erkennt TT1 „neben Buch“ – die Ursache
  war die Größenschranke, nicht die Ablegehöhe.
- **„Neben X“ auf der Mitte von X → „auf X“:** Liegt der Ablagepunkt näher als 3,25 cm an der Mitte eines nie bewegten
  Objekts, kann es nicht daneben sein – flache Unterlagen (Teller, Heft, Schwamm) sehen in Schrägsicht nicht nach „darauf“
  aus. Passt die gemessene Unterlage nicht, bleibt es bei „neben“.

| Set | Videobahn (vorher → jetzt) | Schritte | Relationen | Ablegen ±0,5 s |
|---|---|---|---|---|
| Trainingsclips | 20 → 20 / 22 | 20 → 20 / 22 | 26 → 26 / 32 | 65 → 65 % |
| T1–T23 | 18 → 18 / 23 | 20 → 20 / 23 | 18 → 18 / 33 | 61 → 61 % |
| Set B | 8 → 8 / 16 (TT2 neu, TT7 verloren) | 8 → **9** / 16 | 5 → **10** / 28 | 24 → **31** % |

Berichte: `data/eval/train_report_20261201_222441.md`, `test_report_20261201_222757.md`, `setb_report_20261201_223326.md`
(Ausgaben in `data/eval_greifen/`, übernommen in die Standardordner). Set B erkennt jetzt „auf Tasse“ (TT4), „auf Teller“
(TT7), „auf Heft“ (TT11), „auf Schwamm“ (TT15), „neben Buch“ (TT1). TT7 wird jetzt richtig verstanden (Greifen +12,3 →
+1,1 s, beide Relationen), die Videobahn scheitert aber am Szenenaufbau (der Teller-Quader würde den Startplatz des
Messers überdecken). TT6 hat einen kurzen Zusatzschritt am Schnitt (Wiederholung, Tasse steht schon).

**Ausbeute in den neuen Szenen, nie bewegte Objekte (Teil D, 02.12.):** Policies v4
(`data/experiments/20261127_185012/policies`) in der nachgestellten Szene jedes Clips, je 20 Szenen. Die nie bewegten
Objekte (`--static-objects`) **bleiben Option** – die Policy kennt höchstens 3 Objekte und stößt die zusätzlichen an;
Standard erst mit Trainingsdaten in vollgestellten Szenen.

| Set | Standard | mit nie bewegten Objekten |
|---|---|---|
| Trainingsclips | **81 %** (18 von 22 ≥ 50 %, `20261201_224803`) | 75 % (17, `20261202_184317`; Video_15 43 → 18, Video_9 73 → 45) |
| T1–T23 | **67 %** (16, `20261201_230834`) | 67 % (16, `20261202_190435`; T10/T13/T3 besser, T20/T21/T23/T7/T8 schlechter) |
| Set B | **56 %** (8 von 14, `20261202_200447`) | 51 % (7, `20261202_193004`; TT1 22 → 5, TT6 60 → 37) |

Dabei gefunden: Zufallsszenen mit vielen Objekten (TT6: 4 Würfel + 3 Zielscheiben) liefen beim Nacheinander-Ziehen der
Positionen gelegentlich fest – `Task.reset` zieht dann die ganze Szene neu (Szenen, die beim ersten Mal passen, bleiben
unverändert).

**Übrige Verstehensfehler und Handverfolgung (Teil F, 02./03.12.):**
- **Gehaltene Objekte müssen sich mit der Hand bewegen** (T21): Beginnt eine Einstellung „mit dem Objekt in der Hand“,
  wird geprüft, ob die Maske mit dem Handteller mitwandert. Echte gehaltene Objekte ändern ihren Versatz zum Handteller
  um ≤ 1,6 Handgrößen, falsche (ein Hintergrundteil, das der Arm freigibt; der Schatten der Hand) um 2,4–22,7; eine
  Maske, die sich bei ruhender Hand bewegt, ist ebenfalls kein gehaltenes Objekt. T21 findet den zweiten Griff wieder
  (12,00 statt 6,95 s, annotiert 12,12) und gelingt in der Simulation.
- **Verkürzte Hand** (TT8): Zeigt die Hand zur Kamera, ist die Strecke Handgelenk–Grundgelenk 3,8× kürzer als die
  robuste Handgröße (üblich 1,6–1,9×) – jede Bewegung wirkte zu schnell, die Hand verweilte nie. Die Bewegungsschwellen
  nehmen jetzt mindestens die robuste Größe / 2. TT8 greift bei 3,47 s (annotiert 3,55) und gelingt.
- **Nach einer übersprungenen Wiederholung** wird am Teilungspunkt nichts „gehalten“, wenn am Schnitt nichts in der
  Hand war – der Teilungspunkt ist kein Kamerawechsel (TT2: sonst kleine Fingermaske bis Videoende).
- **Gemeinsame Handverfolgung** (Phase 2, Schritt 2) und **asymmetrischer freier Blick**: Mit vollständigeren
  Handspuren fand die Markierung manchmal keinen freien Blick mehr, weil eine Hand, die die Stelle eben verlassen hatte,
  im ±0,5-s-Fenster lag (Video_12: die zweite Hand hatte das Auto gerade abgestellt). Jetzt zählt für eine im Bild
  erkannte Hand nur das Bild selbst und die Zeit danach (herankommende Hand); nur eine im Bild nicht erkannte Hand muss
  auch davor weg sein (TT1, Taschenlampe).
- **MoGe lädt nur noch lokal:** `hf_hub_download` fragte bei jedem Laden am Hub nach einer neueren Version (nur der
  Modellname, keine Bilder); jetzt `local_files_only`, Test `test_geometry_model_loads_offline`.

| Set | Videobahn (vorher → jetzt) | Schritte | Greifen ±0,5 s | Ablegen ±0,5 s | Relationen |
|---|---|---|---|---|---|
| Trainingsclips | 20 → **21** / 22 (Video_14) | 20 → **21** / 22 | 78 → **81** % | 65 → 62 % | 26 → 24 / 32 |
| T1–T23 | 18 → **21** / 23 (T1, T12, T17, T21; T2 verloren) | 20 → 20 / 23 | 73 → **76** % | 61 → 52 % | 18 → 17 / 33 |
| Set B | 8 → **11** / 16 (TT3, TT7, TT8, TT9, TT14; TT1, TT5 verloren) | 9 → 9 / 16 | 39 → **50** % | 31 → 33 % | 10 → 7 / 28 |

Berichte: `data/eval/train_report_20261203_134819.md`, `test_report_20261203_140053.md`, `setb_report_20261203_141807.md`
(Ausgaben übernommen in die Standardordner). Die Videobahn-Verluste sind Ausführungsfehler der getreu nachgefahrenen
richtigen Hand (Ablage auf einem eng stehenden Bezug, erstes Objekt beim Tragen angeschoben, seitliches Wegziehen wie
bei T1), keine Handverwechslung. Die Relationen-Verluste sind überwiegend falsche Bezüge in „frei“-Clips und
„auf/neben“-Kippen an der 3,25-cm-Schwelle (in beide Richtungen) – eigener offener Punkt. Ein Zwischenstand nur mit
gemeinsamer Handverfolgung (ohne asymmetrischen freien Blick) hatte Video_12 Schritt 1 verloren.

Ausbeute der Policies v4 in diesen Szenen (03.12., `run_multistep.py --no-standard --yield-n 20`): Trainingsclips 81 %
(20 von 23 ≥ 50 %, `data/experiments/20261203_195603`), T1–T23 67 % (`20261203_201923`), Set B 55 % über dieselben 14
Clips wie in Teil D (`20261203_204733`; TT8 neu mit 98 %) – im Mittel wie vorher, einzelne Clips verschieben sich mit
ihrer Szene (TT10 22 → 77 %, TT14 13 → 37 %, T3 70 → 95 %; TT15 62 → 17 % mit „neben“ statt „auf Schwamm“, TT6 60 → 18 %).

**Unterlagen statt Größenschranke (Teil G, 03.12.):** Die meisten „auf“-Fehler in Set B kamen von der Größenschranke für
Bezüge (gegen Tastaturen und Laptops als „neben“-Bezug): Schneidebrett, Teller, Buch, Heft und Schwamm wurden erkannt
und lagen geometrisch unter dem Objekt, fielen aber als „zu groß“ heraus. Jetzt:
- **Unterlage** (`spec._rests_on`): enthält die Unterkante des Objekts, ragt darunter hervor, ist breiter, höchstens 3 × so
  groß wie das Objekt (Wurzel der Fläche; Tisch- und Laptop-Boxen über das ganze Bild sind 4–7 ×) und enthält das Objekt
  waagerecht (Überstand ≤ 15 % der Objektbreite je Seite – ein Messer vor der Tastatur ragt seitlich heraus, T6). Für
  sie gilt diese Schranke statt der für Bezüge; gibt es eine, wird sie gewählt und die Relation ist „auf“. Eine
  Unterlage, die für einen Bezug zu groß wäre, braucht den normalen Mindest-Score.
- **Sicherheitsabstand über Objekten auf einer Unterlage:** Die Unterlage wird erst nach dem Retargeting aufgestellt;
  ein Würfel darauf ragt um ihre Höhe höher auf, als der Sicherheitstrichter annahm (TT15: der zweite getragene Würfel
  stieß den ersten vom Schwamm). `retarget.clear_obstacles` kennt jetzt eine Höhe und ein Zeitfenster je Hindernis;
  `add_reference_objects` übergibt solche Würfel ab dem Moment, in dem die Hand nach dem Ablegen ihre Umgebung verlassen
  hat, bis sie zum erneuten Greifen oder Stapeln zurückkommt.

| Set | Videobahn (vorher → jetzt) | Relationen | Schritte, Greifen, Ablegen |
|---|---|---|---|
| Trainingsclips | 21 → 21 / 22 | 24 → 24 / 32 | unverändert |
| T1–T23 | 21 → 21 / 23 | 17 → 17 / 33 (T13, T21 „auf Verpackung“ neu; T1, T17 #1 falsch „auf“) | unverändert |
| Set B | 11 → **12** / 16 (TT1) | 7 → **13** / 28 (TT1, TT5, TT9, TT11, TT15, TT16) | unverändert |

Berichte: `data/eval/train_report_20261203_220232.md`, `test_report_20261203_220558.md`, `setb_report_20261203_221152.md`
(Ausgaben übernommen in die Standardordner). Ein erster Stand ohne Überstands- und Größenregel hatte Video_9 („auf toy“,
schwache Erkennung 4,4 × das Objekt) und T6 (Tastatur statt Maus als Bezug) verloren. Die übrigen falschen „auf“ (T1,
T17 #1, T18 #1) sind große Tischgegenstände hinter dem Objekt („tray“ = Tischfläche, Laptop): Aus der 2D-Box allein ist
„dahinter“ in Schrägsicht nicht von „darauf“ zu trennen – dafür bräuchte es die Höhe aus der Punktwolke (MoGe).

**Bezug messen, Rangfolge, „auf“ prüfen (04.12.):**
- **Ausbeute auf den Teil-G-Szenen** (Policies v4, `run_multistep.py --no-standard --yield-n 20`; `data/experiments/
  20261204_183450`, `…_190328`, `…_194255`): 81 / 67 / 56 % (vorher 81 / 67 / 58 % auf denselben Clips). Im Mittel gleich,
  aber Szenen mit einem Unterlagen-Quader fallen ab: TT9 98 → 62 %, TT15 17 → 0 %, T21 80 → 58 %, T1 97 → 82 %, TT11
  18 → 7 % (besser: T13 75 → 97 %, TT1 20 → 52 %). Die Skill-Policy kennt „auf“ nur als Würfel auf Würfel – nächster
  Schritt dafür wären Skill-Daten mit Unterlagen-Quadern (umgesetzt als Fähigkeitsdaten v6, 05.12.: in den
  Video-Szenen kaum Wirkung, siehe Phase 3 „Ausbeute“).
- **Neue Kennzahl „Bezug richtig“** (`evaluation.REF_TERMS`, `annotated_refs`, `ref_matches`): Bisher prüfte die
  Auswertung nur die Art der Relation. Jetzt wird zusätzlich der erkannte Bezugs-Gegenstand (Name des TaskSpec-Bezugs)
  mit dem annotierten verglichen, über eine kleine Zuordnung der deutschen Namen zu englischen Begriffen (Buch → book,
  notebook; Schwamm → sponge; …; „blau“ verlangt „blue“, „bunt“ verbietet es). Mehrere Bezüge („neben Orange, auf
  Schneidebrett“) zählen, wenn einer passt; Namen ohne Zuordnung werden nicht bewertet und beim Start genannt. Der
  Vergleich läuft über Namen: Ein richtig gewählter Gegenstand mit falschem Detektor-Namen zählt als falsch. Bericht:
  Zeile „Bezug (Verstehen, annotierter Gegenstand)“, Hinweis-Spalte „Bezug '…' richtig/falsch“, CSV-Spalten
  `bezug_erkannt`, `bezug_richtig`. Ausgangswerte: Trainingsclips **6/8**, T1–T23 **5/17** (4 ohne erkannten Bezug),
  Set B **15/27** (9 ohne). Berichte (sonst identisch zu Teil G): `data/eval/train_report_20261204_202211.md`,
  `test_report_20261204_202457.md`, `setb_report_20261204_202946.md`.
- **Rangfolge der Bezüge:** Offline über 51 Schritte mit annotiertem Bezug ergaben alle Varianten (Bildanzahl, Lücke,
  Score, Abstand zum Ablagepunkt) dasselbe: 14/51. Der annotierte Gegenstand ist nur in 17/51 Schritten überhaupt unter
  den Kandidaten – Ursachen sind die Benennung (Schneidebrett/Schwamm als „block“, Heft als „toy“, Verpackung als
  „keyboard“) und vorgelagerte Fehler (TT11 #1 Ablegen −3,9 s, TT14 #2 falsches Objekt), kaum die Rangfolge. Keine
  Änderung.
- **„auf“ gegen „dahinter“** (nur als Veto geprüft, offline über 42 Schritte): Qwen3.5-2B (`vlm.check_relation`, lokal)
  auf dem handfreien Bild nach dem Ablegen – als Veto netto ±0 (T18 #1 richtig abgewiesen, TT7 #1 falsch), als
  Entscheidung +1 mit neuen Fehlern, Ausschnitte oder eingezeichnete Boxen schlechter. MoGe-Punktwolke (Höhe der
  Unterlagenoberfläche unter dem Objekt über der Tischebene, geteilt durch die Objekthöhe, maßstabsfrei): echte „auf“
  0,06–0,61, falsche 0,01–0,04, aber 7 der 42 Ebenen-Fits unbrauchbar (u. a. genau T17 #1 und T18 #1); mit Schutz gegen
  diese wird nur T1 abgewiesen, und die Schwelle läge direkt neben TT11 #1 (echtes „auf“). Beides nicht eingebaut – es
  wäre auf diese wenigen Fälle eingestellt.

Laufzeit auf der RTX 5060: ≈ 30–50 s pro 12–20-s-Clip (Handerkennung, Objekterkennung ≈ 30 ms/Frame,
Kamerageometrie < 1 s pro Einstellung); Zwischenergebnisse werden in `data/from_video/` zwischengespeichert.

**Tipps für eigene Aufnahmen:** Kamera pro Einstellung fest; Hand und Objekt gut sichtbar; die Tischfläche um das
Objekt sollte etwas Struktur haben (auf einer völlig einfarbigen Fläche fehlen Perspektivhinweise); Hand am Ende
vom Objekt wegziehen. Normale Rückkamera verwenden; Selfie-Aufnahmen sind oft gespiegelt (`--mirror`).
Eine YouTube-Quelle lässt sich z. B. mit `yt-dlp <URL>` herunterladen (Nutzungsbedingungen und Urheberrecht beachten).

**Grenzen der aktuellen Version:** Welche Objekte bewegt werden, findet die greifzentrierte Verfolgung selbst; Namen
(und die Maskengröße an der Greifstelle) kommen weiterhin aus der Objekterkennung, also aus dem Prompt bzw. von Qwen;
eine hantierende Hand pro Einstellung (kein Übergeben
zwischen den Händen); die Identität der Hände wird nur über die Bildlage verfolgt – verwischt die tragende Hand bei
schneller Bewegung, können beide Spuren kurz auf der ruhenden Hand liegen (TT11; Körperpose als Anker ist eine
Option für YouTube-Material mit sichtbarem Oberkörper); liegt die Hand schon vor dem Greifen am Objekt, fehlt der freie
Blick für die Markierung (TT10, TT4 – dort zusätzlich eine „gehaltene“ Fingermaske in der Wiederholung des Greifens);
Kamera innerhalb einer Einstellung fest; Schnitte zu einer neuen Kamera werden als zeitlich
durchgehend angenommen (Handposition vor = nach dem Schnitt); zeitverzögerte Schnitte werden nur erkannt, wenn vor dem Schnitt abgelegt und danach dasselbe Objekt noch einmal abgelegt wird (TT2) – ist das Objekt über den Schnitt in der Hand (T22, TT2 am ersten Schnitt) oder liegt es schon (TT6), bewegt sich der Roboter in der Wiederholung kurz mit;
ähnliche Objekte werden über Ort und Aussehen (DINOv2) zugeordnet, nach einem Kamerawechsel nur über das Aussehen
(TT4: drei Tragephasen einem Objekt zugeordnet); eine Maske auf Hand/Ärmel, die mit der Hand wandert, gilt am
Einstellungsbeginn als „gehalten“ (Video_14, Einstellung 4); ohne erkannte Hand gibt es keine Tragephase (TT13: Hand
groß angeschnitten, MediaPipe findet sie in 1 % der Bilder); „auf“ wird nur aus der Bildgeometrie bestimmt – große
Gegenstände hinter dem Objekt (Tischfläche, Laptop) gelten in Schrägsicht manchmal als Unterlage (T1, T17, T18; weder
Qwen noch die MoGe-Höhe trennen das bisher zuverlässig); der annotierte Bezugs-Gegenstand wird oft nicht erkannt oder
anders benannt (Bezug richtig 6/8, 5/17, 15/27) – die Auswertung vergleicht Namen; metrischer
Maßstab aus der Handgröße
(MoGe-2 liefert bei Nahaufnahmen keinen verlässlichen Maßstab, nur Richtungen und Bildwinkel) – Strecken können
um ~20–30 % abweichen; Greiferorientierung fest senkrecht (`--orientation yaw` übernimmt die Handdrehung);
in der Simulation steht immer ein Würfel stellvertretend für das Objekt.

### Gelerntes Verstehen: eigenes Netz und mehrere Beobachter (seit 21.12.)

**Warum:** Welches Objekt wann gegriffen und abgelegt wird, bestimmen heute handgeschriebene Regeln über den Ausgaben
vortrainierter Netze. Sie sind auf die eigenen Clips abgestimmt und versagen auf fremdem Material: Auf den 15 annotierten
YouTube-Clips der Entwicklungshälfte finden sie 16 von 137 Schritten. Ein eigenes, kleines Netz ersetzt diese Regelschicht.
**Stand:** Seit 24.12. entscheidet es in der Pipeline, wann gegriffen und abgelegt wird (`--verstehen netz`, Standard; Ergebnis im
Abschnitt „In der Roboter-Pipeline“). `--verstehen regeln` schaltet zurück.

**Aufbau** (`vidlearn/understand/`):

- **Eingaben**, 10-mal je Sekunde: beide Hände (Tempo, Öffnung, Krümmung, Lage) und bis zu acht Objekt-Spuren an der Hand
  (Abstand, Bewegung, Aussehen aus DINOv2). Alles stammt aus Hand- und Objekterkennung, nichts aus den Regeln.
- **Netz:** Aufmerksamkeit der Hand über die Objekte, dann Faltungen über die Zeit; rund 80 000 Parameter.
- **Ausgabe:** je Bild „die Hand hält etwas“. Daraus macht eine physikalisch beschränkte Dekodierung ganze Schritte mit
  Greif- und Ablegezeit.
- **Messung:** Jeder Clip wird nur von Netzen bewertet, die ihn nicht gesehen haben, in drei Wiederholungen mit anderen
  Aufteilungen. Ein Schritt gilt als gefunden, wenn Greifen *und* Ablegen je höchstens 1 s neben der Annotation liegen.
  Alle Zahlen hier gelten ohne Labels.

**Mehrere Agenten sehen dasselbe Video (Idee des Nutzers, 24.12.):** Mehrere voneinander unabhängige Agenten sehen sich das
Video an. Sind sie sich einig, ist die Stelle verstanden. Sind sie uneinig, wird zurückgespult und genauer hingesehen. Bleibt
es unklar, gilt die Stelle als „nicht verstanden“, und der Roboter lernt nicht daraus.

Entscheidend ist, dass die Agenten nicht dieselben Fehler machen. Dreimal dasselbe Netz mit anderem Startwert bringt nichts:
Wo zwei davon einig sind, stimmen nur 33 % der Schritte. Deshalb hat jeder Agent eigene „Augen“ und ein eigenes kleines Netz,
das nur seine Eindrücke in „die Hand hält etwas“ übersetzt (`vidlearn/understand/agents.py`). Alle Modelle laufen lokal:

| Agent | Was er sieht | Modell |
|---|---|---|
| Hände/Objekte | Handpunkte und erkannte Gegenstände, wie oben beschrieben | MediaPipe, YOLOE-26, DINOv2 |
| Qwen | drei Bilder je Zeitpunkt, Frage „hält eine Hand etwas?“ | Qwen3.5-2B (Apache-2.0) |
| InternVL | dieselben Bilder und dieselbe Frage | [InternVL3.5-2B](https://huggingface.co/OpenGVLab/InternVL3_5-2B-HF) (Apache-2.0) |
| V-JEPA 2 | kurze Videostücke statt einzelner Bilder; erkennt Handlungen wie „nehmen“ oder „ablegen“ | [V-JEPA 2 ViT-L, SSv2](https://huggingface.co/facebook/vjepa2-vitl-fpc16-256-ssv2) (MIT) |

Abgestimmt wird über den Mittelwert. An den 30 % unklarsten Stellen ersetzt ein zweiter, genauerer Blick den ersten; als Gegenprobe
wird an gleich vielen zufälligen Stellen zurückgespult. Ein Schritt gilt als verstanden, wenn mindestens zwei Agenten ihn auch
für sich allein sehen. Wie lange jeder Agent trainiert, wird nur auf den eigenen Clips entschieden.

**Ergebnis** (gefundene Schritte, Mittel aus drei Wiederholungen; Bericht `data/eval/verstehen_gremium_20261224_180855.md`):

| | eigene Clips (98) | Set B (30) | YouTube (137) | YouTube, 12 andere YouTube-Clips im Training (137) |
|---|---|---|---|---|
| Regeln | 57 | 10 | 16 | 16 |
| Hände/Objekte allein | 55 | 11 | 5 | 6 |
| Qwen allein | 77 | 19 | 14 | 29 |
| InternVL allein | 71 | 12 | 21 | 25 |
| V-JEPA 2 allein | 91 | 23 | **37** | 37 |
| Abstimmung aller vier | 87 | 20 | 33 | 37 |
| … bei Uneinigkeit zurückgespult | 86 | 21 | 27 | 36 |
| … an zufälligen Stellen zurückgespult | 88 | 20 | 30 | 36 |
| ein gemeinsames Netz aus Qwen und V-JEPA 2 | **92** | **25** | 24 | **48** |

1. **Zuschauer schlagen die Regeln deutlich.** Die Abstimmung ist auf den eigenen Clips in 28 Clips besser und in 2 schlechter
   (p < 0,001), in Set B in 11 besser und in keinem schlechter (p = 0,001). Auf YouTube ist der Vorsprung noch nicht gesichert
   (9 zu 5; mit YouTube-Clips im Training 11 zu 3, p = 0,06).
2. **Der größte Sprung kommt von V-JEPA 2**, dem einzigen Agenten, der Bewegung statt einzelner Bilder sieht. Bei kurzem
   Training ist er allein so gut wie jede Abstimmung.
3. **Mehr Stimmen sind nicht besser.** Alle vier zusammen sind nicht besser als V-JEPA 2 allein, die schwächeren Stimmen ziehen mit herunter.
   Zwei Agenten, die sich ergänzen, sind es schon (Qwen und V-JEPA 2, siehe Trainingsdauer). Qwen und InternVL irren zudem
   oft gemeinsam (Zusammenhang der Fehler 0,46–0,61; andere Paare 0,04–0,44), als vierte Stimme bringt InternVL nichts.
4. **Zurückspulen bringt nichts Messbares.** Gezielt ist nie gesichert besser als an zufälligen Stellen oder gar nicht, auf YouTube
   eher schlechter (3 Clips besser, 10 schlechter; p = 0,09). Der genauere Blick zeigt denselben Modellen dasselbe Bild, nur dichter.
5. **Die Einigkeit zeigt gut an, was stimmt.** Das ist der eigentliche Nutzen der vielen Agenten. Schritte des gemeinsamen Netzes aus Qwen und
   V-JEPA 2, geprüft durch die vier Einzelagenten:

   | Schritt auch einzeln gesehen von | eigene Clips | Set B | YouTube | YouTube, mit YouTube im Training |
   |---|---|---|---|---|
   | mindestens zwei Agenten | 96 % richtig | 86 % | 53 % | 63 % |
   | höchstens einem Agenten | 48 % richtig | 54 % | 23 % | 43 % |

**Trainingsdauer und die beste Zusammenstellung** (Bericht `data/eval/verstehen_langes_training_20261224.md`): gefundene Schritte von 137
auf YouTube, mit je 12 anderen YouTube-Clips im Training:

| Durchgänge | 5 | 15 | 50 | 150 |
|---|---|---|---|---|
| V-JEPA 2 allein | 37 | 38 | 39 | 39 |
| Qwen allein | 29 | 29 | 33 | 26 |
| **Abstimmung Qwen + V-JEPA 2** | 44 | 49 | **61** | 60 |
| gemeinsames Netz Qwen + V-JEPA 2 | 48 | 49 | 46 | – |
| Abstimmung aller vier | 34 | 42 | 42 | – |

- **Am besten stimmen genau zwei Agenten ab, die sich ergänzen:** einer sieht Bilder, der andere Bewegung. Mit 50 Durchgängen ist diese
  Abstimmung besser als die Regeln (13 Clips besser, 1 schlechter; p = 0,002) und besser als V-JEPA 2 allein (12 zu 2; p = 0,01).
- **Länger als 50 Durchgänge lohnt nicht.** Auf den eigenen Clips ändert die Dauer nichts (91, 90, 89 von 98 bei 5, 15, 50 Durchgängen; Set B
  24, 25, 25 von 30). Ohne YouTube-Clips im Training schadet sie den einzelnen Agenten auf YouTube (V-JEPA 2 37 → 20).
- **Der Gewinn hängt nicht an ähnlichem Material:** Fünf YouTube-Clips haben keinen ähnlichen Clip im Training. Dort steigt die Abstimmung durch die
  übrigen YouTube-Clips von 12 auf 28 von 62 Schritten, bei den zehn anderen von 16 auf 33 von 75.
- **Vorbehalt:** Die beste Zusammenstellung wurde auf denselben Clips aus rund 35 Fassungen herausgesucht. Ob sie auf neuen Videos genauso gut ist, zeigt
  erst neues Material.

**InternVideo2 als dritter Agent** (25.12., `--zuschauer bewegung`): ein zweites Video-Modell mit denselben 174 Handlungsklassen wie V-JEPA 2, aber
anders vortrainiert ([InternVideo2 L/14, SSv2](https://huggingface.co/OpenGVLab/InternVideo2_distillation_models); Code Apache-2.0, für die Gewichte ist
keine Lizenz angegeben). `internvideo2.py` baut es ohne `flash_attn` nach und rechnet gleich wie das Original (Unterschied unter 10⁻⁶).
Vergleiche vorab festgelegt, 50 Durchgänge:

| gefundene Schritte | Eigene Clips (98) | Set B (30) | YouTube, nur eigene Clips im Training (137) | YouTube, auch YouTube-Clips im Training (137, 5 frische Wiederholungen) |
|---|---|---|---|---|
| InternVideo2 allein | 91 | 23 | 19 | 29 |
| V-JEPA 2 allein | 90 | 24 | 20 | 36 |
| **Qwen + V-JEPA 2** (Pipeline) | 89 | 25 | 28 | **59** |
| Qwen + V-JEPA 2 + InternVideo2 | **93** | 25 | 35 | 58 |

- **Nicht übernommen:** Auf eigenen Clips hilft die dritte Stimme (7 Clips besser, 0 schlechter; p = 0,02), auf YouTube in der Fassung der Pipeline
  nicht. Beide Video-Modelle sind auf denselben Videos gelernt und irren öfter gemeinsam (Zusammenhang der Fehler 0,35–0,57) als
  jedes von ihnen mit Qwen (0,07–0,41). Bleibt Option.
- **Die heutige Abstimmung hat sich bestätigt:** Qwen + V-JEPA 2 findet auch in den frischen Wiederholungen 59 Schritte (vorher 61).
- **Nebenbefund:** Mit drei Agenten urteilt das Gremium je Bild besser (AUC 0,88 statt 0,87), verschmilzt aber mehr Nachbarschritte (44 statt 35 von
  137). Bei zwei Dritteln der überbrückten Pausen sehen die Netze die Pause (Median 1 s), die Dekodierung verschluckt sie. Deren Werte sind vor allem
  auf eigene Clips mit langen Pausen eingestellt.

Berichte: `data/eval/verstehen_internvideo2_20261225_130016.md`, `verstehen_internvideo2_wiederholungen_20261225.md`.

**Dekodierung für kurze Pausen** (26.12., in der Pipeline): Die Netze bleiben gleich, neu ist nur, wie aus p(hält) Schritte werden
(`train.choose_by_steps`):

- **Auswahl nach gefundenen Schritten** statt nach ganz richtigen Clips. Clips mit vielen schnellen Schritten sind fast nie ganz richtig und
  zählten vorher kaum mit.
- **Feineres Raster** mit kleinen Wechselkosten (0 bis 64 statt 2 bis 64).
- **Auswahl an gemittelten Vorhersagen**, wie sie die Pipeline benutzt. Der Mittelwert mehrerer Netze ist glatter als ein einzelnes Netz und
  verträgt nur kleinere Wechselkosten.

| gefundene Schritte in der Aufteilung der Pipeline | Training (32) | T1–T23 (36) | Set B (30) | YouTube (137) |
|---|---|---|---|---|
| bisher | 31 | 36 | 24 | 66 |
| **neu** | 31 | 36 | 24 | **80** |

- **Absicherung:** Über 8 Wiederholungen findet YouTube im Mittel 78 statt 67 Schritte (+3 bis +20, 95 %). Den Gewinn tragen die Clips mit Pausen um
  1 s. Das F1 steigt von 56 auf 61 % (−1 bis +11, nicht gesichert), weil auch mehr falsche Schritte dazukommen (überzählig 6 → 13).
- **In der ganzen Pipeline** auf YouTube 64 → 75 gefundene Schritte (95 → 107 erkannte), Relation richtig bei 40 → 39, weiterhin kein Clip ganz
  verstanden. Bei YT27 entfallen 8 von 12 Schritten, weil dort weder Hand noch Objekt erkannt wird.
- **Nachteil:** Von den 61 eigenen Clips ändert sich nur TT15. Dort zerfällt ein Schritt in zwei (Ausbeute 58 → 25 %); der Clip war schon vorher
  falsch verstanden. Ohne YouTube-Clips in der Auswahl wäre das Verfahren in Set B schlechter (25 → 23 Schritte, 12 → 8 Clips).
- **Nicht besser** als die einfache Fassung: Wechselkosten nach dem Tempo des Clips, gelernte Dauern von Schritt und Pause (Semi-Markov) und eine
  verschiebbare Schwelle. Ein lokaler Kontrast war schlechter.

Bericht: `data/eval/verstehen_dekodierung_20261226.md`.

**Drehbuch: erst was, dann wo** (26.12., Idee des Nutzers, Standard; `--no-drehbuch` schaltet ab): Die Pipeline sucht Hand und Gegenstand nicht mehr
beim ersten Durchlauf, sondern in vier Durchgängen.

1. **Wann** wird gegriffen und abgelegt? Das Gremium sieht das ganze Video (wie bisher).
2. **Was** wird gegriffen? Qwen sieht je Schritt drei Bilder (davor, unterwegs, danach) und nennt den bewegten Gegenstand (`video/storyboard.py`,
   `<name>_drehbuch.json`). Vorher sollte es alle Gegenstände eines Clips auf einmal aufzählen. In 8 von 15 YouTube-Clips war die Antwort unlesbar,
   und gesucht wurde ersatzweise ein Zauberwürfel. Das war die häufigste Ursache falscher Gegenstände und Bezüge.
3. **Wo** lag er? Gegenstände bewegen sich nicht von selbst: Der gegriffene liegt nachher neu da und fehlt an seinem alten Platz. Verfolgt wird vom Greifort
   vorwärts und vom neuen Platz rückwärts (`video/step_carries.py`). Eine Spur, die an keinem neuen Platz endet, zählt nicht.
4. **Welche Hand?** Erst jetzt, vom Gegenstand her. Zwischen zwei Schritten gilt ab der Mitte der Pause schon die Hand, die gleich greift.

Als Bezug zählt nun auch ein gleichnamiger Gegenstand daneben (Dose neben Dose). Das Drehbuch wirkt nur ohne vorgegebene Namen
(`--object-prompt auto`, jetzt Voreinstellung).

| ohne Labels | YouTube (15) | Training (22) | T1–T23 (23) | Set B (16) |
|---|---|---|---|---|
| gefundene Schritte | 75 → 82 von 137 | – | – | – |
| Bezug richtig | 9 von 47 → 25 von 53 | – | – | – |
| Clips ganz verstanden | 0 → 0 | 18 → 19 | 17 → 18 | 4 → 5 |
| ehrlich Ende-zu-Ende | – | 62 → 66 % | 51 → 55 % | 12 → 13 % |
| Ausbeute v7 | – | 76 → 76 % | 73 → 72 % | 50 → 45 % |

- **Absicherung:** ehrlich +3,1 Punkte über 61 Clips (−0,5 bis +7,9), Ausbeute −1,8 (−4,7 bis +0,4), beides nicht gesichert. Auf YouTube hängt der Zuwachs
  an gefundenen Schritten fast ganz an YT27 (3 → 9). Beim Bezug sind 8 Clips besser und einer schlechter. Mit Labels ändert sich nichts.
- **Grenze:** „Gefunden“ prüft nur die Zeiten. Auf Kontrollbildern stimmt der Gegenstand bei YT27 in etwa 8 von 12 Schritten (vorher 3). Bei vielen gleichen
  Teilen (YT23 Dosen, YT10 Türme von Hanoi) wird weiterhin oft das falsche Exemplar verfolgt.

Bericht: `data/eval/verstehen_drehbuch_20261226.md`.

**Bewegte Kamera, Bestandsaufnahme und Szene** (28.12., Standard): Auslöser waren falsche Kästen im Vorschauvideo und eine Simulation mit zwei Würfeln
statt fünf Dosen. Die Kästen sind dieselben, die verarbeitet werden, etwa 15 pro Sekunde. Die Ursachen lagen woanders:

- **Kamera schwenkt oder zoomt:** Ruhende Gegenstände wandern im Bild und galten als getragen. Die Bewegung wird jetzt geschätzt und herausgerechnet
  (`camera_motion.py`, `--no-kamerabewegung` schaltet ab). Bei stehender Kamera ändert sich nichts.
- **Mehrere Gegenstände in einem Schritt:** Liegen nach einem Schritt zwei neue, gleich große Gegenstände dauerhaft da, waren es zwei Schritte
  (`inventory.py`, `--no-bestand`; wirkt nur mit Drehbuch).
- **Szene:** Sie fasst 10 statt 5 Gegenstände. Vorher wurde sie bei mehr verworfen und zufällig ersetzt. Gibt es keine, steht das jetzt im Video.
- **Lage aus dem Bild:** Müsste die Handbahn auf unter 50 % verkleinert werden, ist ihre Tiefe unbrauchbar. Dann kommen die Plätze aus den Kästen
  auf der Tischebene (`retarget.image_layout`, nur bei einer Kamera). In YT23 steht die Dosenreihe damit wie im Video (Maßstab 19 → 87 %).
- **Vorschau:** rot = in der Hand, gelb = als Nächstes, grau = ruht, mit der Nummer aus der Schrittliste und nur dort, wo etwas erkannt wird.

YouTube-Entwicklung ohne Labels: gefunden 82 → 87 von 137, Relationen 47 → 55, Bezüge 25/53 → 28/59, Clips ohne Szene 9 → 1. Der Gewinn bei den
Schritten kommt vor allem aus YT23 (3 → 7). Die eigenen 61 Clips bleiben gleich, bis auf T8 (bewegte Kamera, gelingt weiter). Die Videobahn gelingt auf
YouTube weiterhin nur in einem Clip. Bericht: `data/eval/verstehen_kaesten_szene_20261228.md`.

**Raumlage, schnelles Umstellen, gelernte Relation** (30.12., Standard):

- **Raumlage:** Die Tischebene ist die, auf die sich fünf Bilder je Einstellung einigen. Ihre Achsen kommen aus geraden Kanten, die auf dem Tisch liegen.
  Wo die Person sitzt, zeigen beide Hände sowie Arm und Oberkörper. Dadurch steht der Tisch in der Simulation gerade und von vorn
  (`camera.py`; bei mehreren Einstellungen einer Kamera gilt eine gemeinsame Lage).
- **Schnelles Umstellen:** Die Vorhersage „Hand hält etwas“ wird in halber Geschwindigkeit ausgewertet (`apply.TEMPO`). Kurze Pausen gehen nicht mehr unter.
- **„Auf“ oder nicht:** Das entscheidet jetzt ein gelerntes Modell statt der Regel aus zwei Kästen. V-JEPA 2 sieht das Ablegen und liefert, wie sehr es nach
  „etwas auf etwas legen“ aussieht. Daraus lernt eine kleine Regression aus 235 Beispielen (`understand/relation.py`); jeder Clip wird ohne sich selbst beurteilt.

| ohne Labels | YouTube (15) | Training (22) | T1–T23 (23) | Set B (16) |
|---|---|---|---|---|
| gefundene Schritte | 87 → 93 von 137 | – | – | – |
| Relation richtig | 55 → 66 | 28 → 30 von 30 | 33 → 36 von 36 | 20 → 20 von 23 |
| Clips ganz verstanden | 0 → 0 | 19 → 20 | 18 → 23 | 5 → 6 |

- **Grenze:** Auf YouTube ist weiterhin kein Clip ganz richtig. Am meisten hilft dort neues Material: Mit 0, 3, 6 und 12 anderen YouTube-Clips im Training werden
  48, 63, 64 und 82 von 137 Schritten gefunden. Genau dafür ist die Oberfläche da.
- **Nachteil:** Der *Name* des Bezugs stimmt auf YouTube seltener (22 → 17 von 88). Lehnt das Modell einen Stapel ab, geht verloren, neben was abgelegt wurde.
- **Verworfen:** Training mit künstlich beschleunigten Clips. YouTube wird dadurch nicht besser (82 → 83 von 137), Set B etwas schlechter (23 → 22 von 30).

Was der Roboter daraus macht, steht in Phase 3 („Ausweichen gelernt“). Bericht: `data/eval/verstehen_raumlage_relation_20261230.md`.

**Mehrere gleiche Gegenstände schnell nacheinander** (31.12., Standard): In YT24 stellt eine Frau fünf Dosen in unter drei Sekunden um. Das Gremium sieht
dabei *ein* langes Halten, denn die Pausen sind kürzer als eine halbe Sekunde. Die Objekterkennung sieht die Dosen aber in jedem Bild:

- **Jeder Gegenstand wird einzeln verfolgt** (`movers.py`, rund eine Sekunde je Clip, ohne Grafikkarte). Ziehen in einem Schritt mehrere nacheinander um und
  bleibt jeder liegen, während der nächste bewegt wird, werden daraus einzelne Schritte. `--no-umzuege` schaltet das ab; es wirkt nur ohne vorgegebene Namen.
- **Was nicht zählt:** Schiebt sich ein Arm davor, wandert nur eine Kante des Kastens. Springt eine Spur auf den Nachbarn, taucht der alte Gegenstand an seinem
  Platz wieder auf.
- **Dasselbe Exemplar:** Zwei Dosen, die gleichzeitig zu sehen sind, gelten nicht mehr als eine, auch wenn die zweite dort landet, wo die erste stand.
- **Namen:** Gleiche Gegenstände dürfen gleich heißen. Vorher bekam jeder Name nur einen Gegenstand, und in vier Schritten hieß eine Dose „blauer Stift“.

| ohne Labels | YouTube (15) | Training | T1–T23 | Set B |
|---|---|---|---|---|
| gefundene Schritte | 93 → 93 von 137 | 30 → 30 von 32 | 36 → 36 von 36 | 23 → 23 von 30 |
| Art des Gegenstands richtig benannt | 91 → 96 von 117 | 23 → 23 von 32 | 23 → 23 von 36 | 25 → 26 von 30 |

- **YT24:** 8 → 14 Schritte. Gezählt an Einzelbildern sind es etwa 22 Umzüge; alle 14 gehören zu einem davon. Die übrigen verdeckt der Arm. Eine Annotation für
  den Clip fehlt noch, deshalb steht er nicht in der Tabelle.
- **Grenze:** Auf den annotierten Clips bringt die Aufteilung keinen zusätzlichen Schritt; bei YT23 leistete die Bestandsaufnahme dasselbe. Die Schwellen sind
  an YT23, YT24 und YT26 entstanden, auf neuem Material sind sie ungeprüft. Auf den eigenen 61 Clips sind Bahnen und Szenen unverändert.
- **Verworfen:** alle Gegenstände zugleich mit SAM 2 verfolgen (7,5 Minuten je Videominute, und die Masken laufen bei schnellen Umzügen auf derselben Dose zusammen); ein
  gelernter Filter für Umzüge (zu wenige Beispiele, er wählte immer „nie benutzen“).

Berichte: `data/eval/eval_umz_yt_report_20261231_001316.md`, `{train,test,setb}_report_20261231_{001543,001453,001219}.md`.

**Netzgröße:** Größe hilft nicht, auch nicht mit Zuschauer und kurzem Training. Mit Qwen als Eingabe und 5 Durchgängen finden 21 000, 81 000,
314 000 und 1,2 Mio. Parameter auf YouTube 28, 36, 32 und 28 Schritte, ein Transformer mit 0,7 Mio. 19. Die Unterschiede liegen in der
Streuung der Wiederholungen. Standard bleibt das Netz mit 81 000 Parametern.

**Weitere Versuche ohne Gewinn** (mit 150 Durchgängen gemessen):

- **Einigkeit als Lehrer:** Stellen unannotierter Videos, an denen sich die Beobachter einig sind, wurden Trainingsdaten. Der Schüler findet auf
  YouTube 11 bzw. 18 Schritte, ohne diese Daten 18. Die Labels sind entweder zu ungenau („hält“ zu 74 % richtig) oder zu selten.
- **Nur bestätigte Schritte als Quelle der Fähigkeitsdaten** (`run_multistep.py --nur-verstanden`): Vom Zuschauer bestätigte Schritte der Regeln
  stimmen auf eigenen Clips zu 93 statt 59 %. Von den 22 Trainingsclips fielen aber 8 ganz weg, darunter 3 richtig verstandene. Bleibt Option.
- **Zweite Netzstufe**, die den ersten Durchgang korrigiert: 36,7 von 61 Clips, genau wie vorher (mit Labels). Dieselben Merkmale noch einmal
  zu verrechnen reicht nicht.
- **Selbstüberwachung** mit Pseudo-Labels eines einzelnen Netzes: 35 → 33 von 61 Clips; jeder fünfte Pseudo-Schritt war falsch.
- **Öffentlicher Datensatz** PhysicalAI-Human (kleine Stichprobe): Die Handhaltung überträgt kaum (AUC 0,60–0,64 gegen 0,80 mit
  eigenen Clips).

**Korrektur früherer Aussagen:** Die ersten Messungen mit Zuschauer (Berichte `verstehen_beobachter_ohne_20261224_132634.md` und
`verstehen_sicherheit_ohne_20261224_132725.md`) liefen mit 150 Durchgängen, zu lang für wenige, ähnliche Clips. Der damals genannte kleine
Gewinn durch Zurückspulen hat sich mit kurzem Training nicht bestätigt, und zusätzliche YouTube-Clips im Training helfen doch.
Das damalige „Netz nur aus Zuschauer-Eingaben“ sah außerdem noch zwei Angaben der Hand- und Objekterkennung; die Agenten hier tun das nicht.

**In der Roboter-Pipeline (`--verstehen netz`, 24.12., Standard).**

- **Ablauf:** Qwen und V-JEPA 2 sehen das Video nacheinander an, ihre kleinen Netze (50 Durchgänge) stimmen über „die Hand hält etwas“ ab. So stehen
  Anzahl und Zeiten der Schritte fest (`vidlearn/understand/apply.py`). Welcher Gegenstand es war, zeigt SAM 2: markiert wird im letzten freien Blick
  vor dem Greifen, notfalls vom Ablegen her rückwärts (`vidlearn/video/step_carries.py`). Die gelernten Zeiten ändert das nicht. Relation, Bezug,
  Kamera, Bahn und Szene entstehen wie bisher.
- **Modell:** `python scripts/train_understanding.py modell` legt es unter `data/models/verstehen_<zeit>/` an. Fehlt es oder eines der beiden
  Sehmodelle (`setup_assets.py --gremium`), entscheiden die Regeln, mit einer Warnung.
- **Ehrlich gemessen:** Clips, mit denen gelernt wurde, beurteilen nur Netze, die sie nicht kennen (`ungesehen.pkl`). Neue Videos sieht das fertige
  Modell, das alle 76 annotierten Clips kennt.

| Regeln → Netz | Schritte gefunden (±1 s) | Clips ganz verstanden | Videobahn in der Sim | Ausbeute | ehrlich Ende-zu-Ende |
|---|---|---|---|---|---|
| Training, mit Labels | 24 → 31 / 32 | 12 → 18 / 22 | 21 → 20 | 75 → 76 % | **43 → 62 %** |
| T1–T23, mit Labels | 25 → 36 / 36 | 11 → 19 / 23 | 21 → 20 | 69 → 71 % | **36 → 56 %** |
| Set B, mit Labels | 11 → 23 / 30 | 4 → 7 / 16 | 13 → 9 | 54 → 54 % | **14 → 22 %** |
| Training, ohne Labels | 23 → 31 / 32 | 11 → 18 / 22 | 20 → 20 | 75 → 76 % | **40 → 62 %** |
| T1–T23, ohne Labels | 24 → 36 / 36 | 11 → 17 / 23 | 19 → 19 | 68 → 73 % | **37 → 51 %** |
| Set B, ohne Labels | 10 → 23 / 30 | 3 → 4 / 16 | 13 → 12 | 58 → 50 % | **13 → 12 %** |
| YouTube-Entwicklung, ohne Labels | 16 → 64 / 137 | 0 → 0 / 15 | 1 → 3 | – | – |

- **Sicherheit des Gewinns** (gepaart je Clip, 61 eigene Clips): mit Labels +17 Punkte (95-%-Bereich +7 bis +27), 20 Clips neu verstanden, 3 verloren
  (p < 0,001); ohne Labels +13 Punkte (+2 bis +24), 17 neu, 3 verloren (p = 0,003).
- **Das vorab gesetzte Kriterium „nirgends schlechter“ ist in einem von sechs Fällen knapp verfehlt:** Set B ohne Labels 13 → 12 %, Ausbeute 58 → 50 %.
  Der Unterschied ist nicht von null zu trennen (−18 bis +18 Punkte). Umgestellt wurde trotzdem, weil der Gesamtgewinn gesichert ist.
- **Warum Set B zurückbleibt:** Die Zeiten stimmen, aber nach Schnitten liegt die Maske in TT8, TT10 und TT11 neben oder nur auf einem Teil des
  Gegenstands. Dann wird aus „auf“ ein „neben“. Eine allgemeine Prüfung über die Objekterkennung trifft diese Fälle nicht und wurde verworfen.
- **Videobahn:** Das direkte Nachfahren der Handbahn gelingt in Set B seltener. Mit Labels scheitern sieben Clips: In TT3, TT5, TT7, TT11 und TT15
  verschiebt der Greifer beim Greifen oder Loslassen einen Gegenstand (bekannte Schwäche der Ausführung, wird bewusst nicht per Regel behoben), in
  TT9 und TT14 ist die verstandene Aufgabe falsch.
- **YouTube:** 67 statt 33 % der erkannten Schritte stimmen (64 von 95 gegen 16 von 48), und bei 40 von 64 stimmt auch die Relation (Regeln 10 von 16). Ganz verstanden
  ist noch kein Clip; der Name des Bezugs stimmt nur bei 10 von 42 Schritten.
- **Berichte:** `data/eval/{train,test,setb}_report_20261224_{204547,204126,203801}.md` (mit Labels), `…_{203134,202738,202424}.md` (ohne),
  `data/eval/e2e_20261224_*.md`, `data/eval/pipeline_youtube_20261224.md`; Ausbeute `data/experiments/20261224_{220635,220129,215701}` bzw.
  `…_{215311,214834,214400}`. Die Ausgaben der Regeln liegen in `data/sicherung_regeln_20261216/`.

**Grenzen:** Das Netz liefert nur Zeiten; Objekte bestimmt die Verfolgung, Relationen noch die Regeln. Auf YouTube bleibt es schwach. Von 137 Schritten sieht V-JEPA 2
allein 42 als einen Schritt zusammen mit dem Nachbarn, 31 gar nicht, 27 mit falscher Zeit und 37 richtig: Zwischen Ablegen und nächstem Greifen
liegen dort oft nur 0,5–1,5 s. Die YouTube-Clips im Training stammen aus derselben Entwicklungshälfte wie die Prüfclips. Die YouTube-Testhälfte ist weiterhin ungesehen.

## Phase 3: Vom Video zum Handeln

Ziel: aus wenigen unbeschrifteten Videos eine Policy gewinnen, die die Aufgabe in **neuen, zufälligen Szenen** löst –
ohne programmierten Experten. Die Kette hat drei Glieder, jedes mit eigener Messgröße:

| Glied | Umsetzung | Messgröße |
|---|---|---|
| **Verstehen** – was passiert im Video? | `TaskSpec`: Objekte, Schrittfolge, Zielrelation (frei / neben X / auf X) | Zeiten, Schrittanzahl, Relation und Bezugs-Gegenstand gegen die Annotationen (`evaluate_videos.py`) |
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

**Schneller messen, gleiche Zahlen** (06.12.): Experte und abgespielte Videobahn hängen nicht von der Policy ab; ihre
Ergebnisse liegen in `data/eval_cache/` und werden wiederverwendet. Der Schlüssel enthält eine Prüfsumme über den
Sim-Code, den Sequenzer, das Panda-Modell und die MuJoCo-/numpy-Version, die Bahn nach ihrem Inhalt, die Aufgabe, die
Szene und die Seeds. Jede Änderung daran rechnet neu; `--kein-cache` rechnet immer neu. Die Arbeitsprozesse bleiben
über alle Auswertungen bestehen (Windows startet sonst jeden neu, torch-Import 2–3 s), Standard sind 12 Prozesse (auf
8 Kernen / 16 Threads: 8 / 12 / 14 Prozesse 32,6 / 24,4 / 23,0 s für dieselben 84 Episoden). Eine Episode endet nur
früher, wenn ein nötiges Objekt vom Tisch gefallen ist – dann steht das Ergebnis fest (`sequencer._hopeless`). Ein
Abbruch bei Stillstand der Policy fehlt bewusst: Eine Policy kann sich nach einer Pause noch fangen. Geprüft auf
T1–T23 mit den v7-Policies: alle 5000 Episoden (Erfolg, erreichte Schritte, Schrittzahl) und die Ausbeute aller
25 Videos gleich wie im alten Lauf; Laufzeit 34 → 19 min (Zwischenspeicher wird gefüllt) bzw. 14 min (aus dem
Zwischenspeicher). Der Frühabbruch traf nur 1 von 5000 Episoden. `--nur-ausbeute` lässt die Auswertung auf
Zufallsszenen weg – nur zur Vorprüfung, Gate-Läufe bleiben vollständig.
Das Warnsignal (Uneinigkeit der drei Policies, siehe „Ausbeute“) wird nebenbei gemessen; abschalten mit
`--kein-warnsignal`. Für T1–T23 und Set B gelten die Schwellen des Trainingslaufs:
`--warn-kalibrierung data\experiments\<trainingslauf>\warnsignal.json`.
Datensteuerung (Option, siehe „Ausbeute“): Zuerst `steer_skill_data.py` ausführen. Er bewertet den Vorrat mit den
Policies eines Laufs und legt je Auswahl einen Zusatzdatensatz an. Danach mit `run_multistep.py --zusatzdaten`
trainieren und messen:

```powershell
.venv\Scripts\python scripts\steer_skill_data.py --policies data\experiments\20261206_132852\policies --pool 2400 --k 800
.venv\Scripts\python scripts\run_multistep.py --zusatzdaten data\datasets\phase3_skill7_steuer_uneinig_800 --yield-n 20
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

**Ausweichen gelernt statt vorgeschrieben** (30.12., Standard, Policies `data/experiments/20261230_222500/policies`): Bisher fuhr der Arm nach jedem Ablegen
fest 8 cm nach oben, sonst stieß er den Würfel um. Jetzt fährt das neuronale Netz selbst sauber weg.

1. **Übungen** (`skills.build_avoid_dataset`): Der Greifer hat gerade losgelassen und steht am abgelegten Würfel oder Stapel. Die Simulation probiert Wege aus.
   Behalten wird, was gelingt, nichts anderes verschiebt und auch mit kleinen Abweichungen (5 mm) noch klappt. 3161 von 3600 Übungen haben einen solchen Weg.
2. **Heikle Augenblicke zählen achtfach** (`--heikel`): offener Greifer näher als 8 cm an einem anderen Gegenstand. Das ist nur jedes zwanzigste Beispiel.
3. **Größeres Netz** (1024 statt 512 Neuronen je Schicht, 60 000 Schritte; drei Netze gleichzeitig in 7,5 Minuten).
4. **„Kein anderer Gegenstand“ heißt jetzt „weit weg“** (Merkmale Version 3). Vorher stand dort Abstand 0, also dasselbe wie „klebt am Greifer“. In Szenen mit nur
   einem Gegenstand wich das Netz deshalb ständig aus.

| Ausbeute ohne Labels, gleiche Szenen | Training (22) | T1–T23 (23) | Set B (16) |
|---|---|---|---|
| bisher: v7, mit festem Hochfahren | 83 % | 79 % | 45 % |
| **neu, ohne festes Hochfahren** | **90 %** | **93 %** | **73 %** |
| Unterschied (95 %) | +7 (+2 bis +12) | +14 (+8 bis +22) | +28 (+15 bis +42) |
| ehrlich Ende-zu-Ende, vorher → jetzt | 66 → 81 % | 55 → 93 % | 13 → 24 % |

- **Stichprobe:** 5 Szenen je Clip und Netz, 3 Netze, dieselben Szenen für alt und neu. „Vorher“ in der letzten Zeile ist der Stand vom 28.12. und enthält auch das
  bessere Verstehen von oben.
- **Schwere Zufallsaufgaben** (30 Szenen je Netz): 2er-Stapel 70 → 80 %, stapeln und dann daneben 23 → 37 %, 3er-Turm 51 → 44 % (nicht zu trennen).
- **Offen:** TT6 gelingt weiterhin nie, TT16 nicht mehr (20 → 0 %), TT14 in 40 %.
- **Ältere Policies** laufen unverändert: In jeder Datei steht, ob sie das Hochfahren braucht (`PolicyConfig.lift`). `--abheben 0.08` erzwingt es.

**Ausbeute: kann die Policy, was das Video zeigt?** (27.11., `run_multistep.py` Abschnitt „Ausbeute je Video“): Die
Policy läuft in der *nachgestellten* Szene jedes Videos (je 20 leicht verrauschte Fassungen, ±1 cm, ±6°). Das ist die
End-zu-End-Frage; die abgespielte Videobahn zeigt nur, ob Verstehen und Bahnumsetzung stimmen. Neue Standardaufgabe
„dicht neben X“ (6,5 cm, wie T1).

| Fähigkeitsdaten (3 Seeds) | 2er-Stapel | Turm | zwei ablegen | neben X | dicht neben X | stapeln, dann daneben | **Ausbeute** (Mittel / Videos ≥ 50 %) |
|---|---|---|---|---|---|---|---|
| v2 (25.11., alte Quellbahnen) | 77 % | 56 % | 73 % | 81 % | – | 21 % | – |
| v3: neue Quellbahnen + Rückzug-Varianten (`…/20261126_215356`) | 77 % | 52 % | 73 % | 60 % | 34 % | 12 % | 47 % / 10 von 21 |
| v3 ohne Varianten (Vergleich) | 80 % | 50 % | 69 % | 63 % | 41 % | 14 % | – |
| **v4: + kurze Versätze** (`…/20261127_185012`, beste vorhandene Policies) | 67 % | 37 % | 64 % | 58 % | 33 % | 16 % | **81 % / 17 von 21** |
| v4 mit 3600 statt 2400 Episoden (`…/20261127_192819`) | 68 % | 43 % | 64 % | 63 % | 35 % | 15 % | 80 % / 17 von 21 |
| v4-Rezept auf heutigen Quellbahnen („v4n“, 05.12., `…/20261205_133420`) | 55 % | 24 % | 59 % | 52 % | 32 % | 12 % | 70 % / 17 von 23 |
| v5: Unterlagen *statt* 35 % der Aufträge (`…/20261204_220228`) | 56 % | 24 % | 64 % | 61 % | 31 % | 13 % | 71 % / 17 von 23 |
| v6: Unterlagen zusätzlich (`…/20261205_152346`) | 56 % | 31 % | 64 % | 56 % | 29 % | 12 % | 73 % / 16 von 23 |
| v6 mit Merkmalen v2 (`…/20261205_114717`, Ausbeute `…/20261205_164921`) | 49 % | 27 % | 64 % | 55 % | 30 % | 11 % | 69 % / 15 von 23 |
| **v7: + Schritte der Mehrschritt-Videos als Quellen** (`…/20261206_132852`, Standard-Rezept) | 70 % | 51 % | 68 % | 76 % | 57 % | 23 % | **76 % / 21 von 23** |

- **Rückzug-Varianten** (Datenmaschine probiert abgewandelte Rückzüge und behält nur, was ohne Verschieben gelingt):
  nur 24 von 282 verschobenen „neben“-Szenen gerettet, kein messbarer Effekt – das Verschieben entsteht meist nicht
  beim Rückzug. Standard daher aus (`--variants 3` schaltet sie ein).
- **Neue Quellbahnen:** Seit Verstehen 2.0 werden die eingeblendeten Hochkant-Aufnahmen der Schnitt-Clips mit ihrer
  eigenen Kamera rekonstruiert statt überbrückt. Das Verstehen wird besser, als Bewegungsquelle werden Video_9/10/11
  aber schlechter (gelungene Übertragungen 132/134/152 → 72/107/110) – vermutlich unsaubere Übergänge am Schnitt.
  Daher der Rückgang bei „neben X“ gegenüber v2 (offen).
- **Kurze Versätze** (v4): In den Videos wird oft nur 4–8 cm versetzt, die Trainingsszenen legten Ziele aber immer
  ≥ 12 cm entfernt an – in ihrer eigenen Szene gelang die Policy deshalb bei Video_13 zu 8 %, Video_30Grad 3 %,
  Video_3 22 %. Mit der Hälfte der Ablage-Episoden auf 4–12 cm: alle drei 98–100 %, Ausbeute 47 → **81 %**. Dafür
  sinken die zufälligen Szenen mit langen Wegen um ≈ 10 Punkte; 1,5-mal so viele Episoden ändern daran nichts.
- **Offen:** „dicht neben X“ (T1-artig) bleibt bei ≈ 35 % – die gelernte Policy vermeidet das Wegschieben noch nicht
  zuverlässig (Weg: RL mit Belohnung aus der TaskSpec, Meilenstein 3.4); Video_16 (20 %), Video_1_Figure (25 %),
  Video_9 (33 %) und Video_18 (0 %, Videobahn scheitert schon) in ihrer eigenen Szene.
- **Unterlagen-Quader (v5/v6, 04./05.12.):** Fähigkeitsdaten v6 (`skills.SKILL_DATA_VERSION` 6, `phase3_skill6_<n>`):
  zu den n v4-Aufträgen (unverändert, gleiche Seeds) kommen `P_PLATFORM` 0,35 × n Aufträge mit einer Unterlage (Quader,
  halbe Kanten 3,5–10 cm, halbe Höhe 1–2,5 cm): auf die Unterlage, auf einen Würfel auf der Unterlage, Zielscheibe bzw.
  „neben“ mit Unterlage daneben. Neue Standardaufgaben „auf Unterlage“ (v6 89 %), „auf Unterlage, dann frei“ (71 %),
  „Turm auf Unterlage“ (55 %). Ausbeute Training / T1–T23 / Set B: v4n 70 / 65 / 51 %, **v6 73 / 66 / 54 %**
  (T1–T23 `…/20261205_160108`, Set B `…/20261205_182731`), v5 71 / 65 / 54 %. Die Szenen mit Unterlage (Video_10, T1,
  T13, T21, TT9, TT11, TT15) ändern sich im Mittel kaum (v4n 90 / 79 / 20 %, v6 97 / 79 / 23 %): Die Policy schafft
  „auf Unterlage“ in Zufallsszenen schon ohne Unterlagen-Daten zu 86 %; in den Video-Szenen scheitert sie an anderem
  (TT9 Zögern und flackernder Greifer beim Greifen, TT15 schwebt der zweite Würfel über der Zielscheibe neben dem
  Würfel auf der Unterlage, TT11 ist schon im Verstehen falsch).
- **Merkmale Version 2** (Option `--features 2`, `PolicyConfig.features`; `features.py`): Der Nachbar ist die nächste
  *Oberfläche* (gedrehter Quader) statt des nächsten Mittelpunkts, dazu seine Ausdehnung; die Simulation liefert die
  Objektmaße als Beobachtung `object_half`, Datensätze zeichnen sie auf. Standardaufgaben gleich, Ausbeute 69 / 64 /
  52 % gegen 73 / 66 / 54 % mit Version 1 (TT9 72 statt 60 %, aber T21 58 statt 65 %, TT1 22 statt 52 %) → nicht
  Standard. Lehre aus dem ersten Lauf: In Einzelwürfel-Szenen gibt es keinen Nachbarn; die Ausdehnung 0 lag 6,7
  Standardabweichungen außerhalb der Trainingsdaten (dort immer ein Nachbar), jede Einzelwürfel-Szene scheiterte –
  jetzt gelten Würfelmaße.
- **Quellbahnen kosten ≈ 10 Punkte:** Alle Fassungen auf heutigen Quellbahnen liegen unter den Policies v4 vom 27.11.
  (81 / 67 / 56 % auf denselben Szenen), vor allem in Stapel-Clips (Video_19 85 → 28–42 %, Video_16 43 → 10–17 %,
  Video_17 77 → 42–48 %, Video_20 85 → 43–57 %). Die Quellen unterscheiden sich: Video_20 (damals als Einzelschritt
  erkannt) fällt heraus, seit es richtig als Mehrschritt-Video erkannt wird, Video_12 kam dazu, die übrigen Bahnen
  änderten sich mit Verfolgung 2.0 / Teil F/G. Naheliegender Hebel: die einzelnen Schritte der Mehrschritt-Videos als
  Bewegungsquellen nutzen.
- **Schritte der Mehrschritt-Videos als Quellen (v7, 06.12., Standard):** Fähigkeitsdaten v7
  (`skills.SKILL_DATA_VERSION` 7, `phase3_skill7_<n>`, `skills.STEP_SOURCES`). `datagen.multistep_sources` spielt die
  Videobahn jedes Mehrschritt-Videos in ihrer nachgestellten Szene ab und schneidet je Schritt ein Fenster heraus (vom
  vorherigen Ablegen bis zum nächsten Greifen). Ein Schritt wird Bewegungsquelle, wenn er vor dem Greifen noch nicht
  und danach erreicht ist und dabei kein anderes Objekt um mehr als 1 cm verschoben wurde. Aus `data/from_video` sind
  das 9 Schritte (Video_16 #2, Video_17 #2, Video_18 #3, Video_19 #1–3, Video_20 #1–3); `--no-step-sources` schaltet
  sie ab. Ausbeute Training / T1–T23 / Set B 73 / 66 / 54 → **76 / 68 / 54 %** (Videos ≥ 50 %: 16 → 21, 17 → 20,
  9 → 9; T1–T23 `…/20261206_141142`, Set B `…/20261206_144608`; Set B −0,3 Punkte bei einer Seed-Streuung von 47–64 %).
  Stapel-Clips Training 31 → 46 %, T1–T23 17 → 42 % (T18 22 → 65 %), TT10 48 → 77 %; Standardaufgaben 2er-Stapel
  56 → 70, Turm 31 → 51, neben X 56 → 76, dicht neben X 29 → 57 %. Damit ist der Rückstand auf die Policies vom 27.11.
  (81 / 67 / 56 %) im Training halbiert und auf T1–T23 aufgeholt. **Kosten:** Die Aufträge verteilen sich gleichmäßig
  auf jetzt 24 Quellen, die Einzelschritt-Videos stellen 1391 statt 2350 Episoden (die Schritt-Quellen 1142 von 2533).
  Eine der drei Policies (Seed 0) bleibt in Szenen mit sehr kurzem Weg (Würfel 4–5 cm neben dem Ziel) am Würfel stehen
  und greift nie: Video_13 15 %, Video_30Grad 45 %, T3 40 %, TT12 15 %, während die Seeds 1 und 2 dort 60–100 %
  schaffen. Hebel dafür: die Aufträge nach Art statt nach Quelle verteilen. (Das Ensemble-Warnsignal erkennt diesen
  Stillstand nicht – die drei Policies sind sich dort einig, siehe unten.)
- **Warnsignal: Uneinigkeit der Policies (06.12., `vidlearn/learn/ensemble.py`, Standard in `run_multistep.py`).**
  - **Messung:** Bei jeder Neuplanung bekommen die beiden anderen Policies desselben Laufs dieselben Merkmale und
    dasselbe Startrauschen wie die ausgeführte. Gemessen wird, wie weit ihre Pläne über die nächsten 8 Schritte
    auseinanderliegen (cm, relativ zur Planweite, Greifer). Eine Eingangsprüfung misst, wie weit ein Merkmal außerhalb
    des in den Trainingsdaten gesehenen Bereichs liegt.
  - **Verhalten unverändert:** Alle 15 500 Episoden und alle Ausbeuten auf den drei Sets sind gleich wie ohne Signal.
    Die Messung kostet etwa 25–35 % Rechenzeit, `--kein-warnsignal` schaltet sie ab.
  - **Schwellen:** 95-%-Quantil in gelungenen Episoden auf Zufallsszenen, gespeichert in `warnsignal.json`; andere
    Sets übernehmen sie mit `--warn-kalibrierung`.
  - **Ergebnis** (Policies v7; Kalibrierung `data/experiments/20261206_170846`, T1–T23 `…_173419`, Set B `…_175823`,
    Auswertung in `data/experiments/20261206_170846/warnsignal_auswertung.md`):
    - Die Uneinigkeit relativ zur Planweite trennt Fehlschläge von Erfolgen mit einer AUC von 0,83–0,90, auf allen
      Sets, in Zufalls- wie Video-Szenen.
    - 3–10 % der Erfolge bekommen eine Warnung. Etwa vier von fünf Warnungen gehen einem Fehlschlag voraus, aber nur
      30–53 % der Fehlschläge werden erfasst.
    - Die Uneinigkeit vor dem ersten Schritt sagt nichts voraus.
  - **Grenze:** Der Stillstand von Seed 0 bei kurzen Wegen bleibt ohne Warnung (Video_13: Erfolg 15 %, gewarnt 0 %).
    - Alle drei Policies wollen dort schweben – ein gemeinsam gelernter Fehler.
    - Auch der Abstand zu den nächsten Trainingslagen erkennt ihn nicht: AUC 0,51. Einzelwürfel-Szenen sind als Ganzes
      neu, denn die Fähigkeitsdaten haben immer einen Nachbarn.
    - Dafür bräuchte es ein Fortschrittsmaß.
  - **Gegenprobe:** Der alte Einzelwürfel-Fehler der Merkmale v2 (Ausdehnung 0, 0–10 % Erfolg) wird in 70–80 % der
    Episoden gewarnt, mit korrekten Merkmalen in 0–10 %.
  - Was bei einer Warnung geschehen soll, ist bewusst nicht festgelegt: Das Signal misst nur. Fähigkeitsdaten dort zu
    erzeugen, wo die Policies uneinig sind, wurde geprüft (nächster Punkt). Offen ist noch, in der Simulation zu
    messen, ob Langsamer-Fahren bei einer Warnung hilft.
- **Datensteuerung nach Uneinigkeit (07.12., Option, `scripts/steer_skill_data.py`, kein Standard).**
  - **Ablauf:**
    - Ein Vorrat neuer Zufallsszenen wird erzeugt, in der Mischung der Fähigkeitsdaten, mit Seeds ab 90000 und ohne
      Video- oder Testszenen.
    - Die Policies eines Laufs spielen jede Szene einmal: Eine handelt (reihum), die anderen messen die Uneinigkeit.
    - Gewählt werden die k Szenen mit der größten relativen Uneinigkeit („uneinig“) oder als Gegenprobe k zufällige
      („zufall“).
    - Für die gewählten Szenen entstehen Demos wie sonst aus den Videobahnen.
    - Trainiert wird mit `run_multistep.py --zusatzdaten <Ordner>`, also Fähigkeitsdaten plus Zusatzdaten.
  - **Messung:**
    - Vorrat 3240 Szenen, je 800 gewählt, 624 bzw. 632 Demos behalten. Die v7-Policies schaffen 56 % der
      „uneinigen“ Szenen und 87 % der zufälligen.
    - Ausbeute Training / T1–T23 / Set B: v7 76 / 68 / 54 %, v7 + zufall **81 / 72 / 55 %**, v7 + uneinig
      78 / 71 / 54 %.
    - Standardaufgaben im Mittel 65 / 67 / 68 %; der 3er-Turm fällt in beiden Armen 51 → 45 %.
    - Auswertung: `data/experiments/20261207_175135/datensteuerung_auswertung.md`.
  - **Ergebnis:**
    - Die Steuerung ist nicht besser als Zufall: im Mittel 0,8–2,7 Punkte darunter, innerhalb der Seed-Streuung.
    - Mehr Daten helfen dagegen. Die Seeds streuen weniger, und der Stillstand von Seed 0 bei kurzen Wegen
      verschwindet in beiden Armen (Video_13 s0 15 → 85 %).
    - Vermutung: Die Uneinigkeit in Einzelschritt-Szenen spiegelt vor allem verschiedene, gleich gute Bewegungsstile
      der Videoquellen wider, keine Datenlücke. Die Fehlschläge der Ausbeute entstehen dagegen in Mehrschritt-Lagen,
      die der Vorrat nicht enthält.
  - **Nächster Schritt:** Eine größere Datenmenge (`--episodes 3000`) als eigenes Gate gegen v7.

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
Video_14/15/12 offen; Stellvertreter sind Würfel, nur Unterlagen werden als Quader mit gemessenen Maßen aufgestellt
(die Stapelerkennung der Objektverfolgung erwartet weiter ähnlich große Objekte); Schein-Bezugsobjekte der Kontext-Erkennung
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
vidlearn/video/carries.py   Greifzentrierte Verfolgung (Standard): Tragephasen aus der Hand, Masken, gemeinsame Zuordnung, Handspur am Objekt
vidlearn/video/segment.py   SAM 2.1 lokal (Maskenvorschläge, Videoverfolgung einer Maske)
vidlearn/video/appearance.py  DINOv2-Einbettungen der Objektausschnitte (Wiedererkennen über Kamerawechsel)
vidlearn/video/object_states.py  Objektzustände (ruht / in der Hand) per Viterbi mit physikalischen Regeln; mehrere Objekte, Stapel
vidlearn/video/camera.py    Kamerageometrie (MoGe-2): Bildwinkel, Tischebene, Neigung, Drehung Kamera → Tisch
vidlearn/video/shots.py     Schnitterkennung (PySceneDetect), Kameragruppen (gleiche Kamera wiedererkennen)
vidlearn/video/replay.py    Zeitverzögerte Schnitte: Wiederholung erkennen, Einstellung teilen, Wiederholung überspringen
vidlearn/video/pipeline.py  Gesamtablauf als Bibliotheksfunktion (run_video), genutzt von Skripten und Auswertung
vidlearn/video/evaluation.py  Annotationen lesen, Abweichungen und Zusammenfassung
vidlearn/video/interaction.py  Greifen/Loslassen aus Objektbewegung + Handnähe
vidlearn/video/geometry.py  Kameramodell, 3D-Rekonstruktion der Hand, Kamera → Tisch
vidlearn/video/retarget.py  Handbahn → ee_abs-Trajektorie + nachgestellte Szene
vidlearn/video/preview.py   Kontrollvideos (eingezeichnete Hand, Video ↔ Simulation mit Tafel der verstandenen Schritte)
vidlearn/video/synthetic.py Synthetische Handbewegungen mit bekannter Wahrheit (Tests, Vorführung)
vidlearn/task/spec.py       TaskSpec: was im Video passiert (Objekte, Schritte, Zielrelation, Bezugsobjekte)
vidlearn/task/language.py   TaskSpec → deutsche Sätze (Tafel im Vergleichsvideo, <name>_schritte.txt)
vidlearn/task/grounding.py  TaskSpec → Sim-Aufgabe (Zielobjekt, Ziel pro Schritt)
vidlearn/understand/tracklets.py, features.py  Verstehens-Netz: Objekt-Spuren ohne Regeln, Merkmale je Bild, schwache Labels
vidlearn/understand/model.py, train.py, decode.py  Netz (verschiedene Größen), Training in Faltungen, Dekodierung zu Schritten
vidlearn/understand/apply.py  Gremium in der Pipeline (`--verstehen netz`): fertiges Modell, Schritte und Zeiten je Video
vidlearn/video/storyboard.py  Drehbuch: welcher Gegenstand in welchem Schritt (Qwen, lokal), bevor gesucht und verfolgt wird
vidlearn/video/camera_motion.py, inventory.py  Kamerabewegung herausrechnen; belegte Plätze, verschmolzene Schritte teilen
vidlearn/video/movers.py  jeden erkannten Gegenstand einzeln verfolgen, schnelle Serien in Schritte teilen
vidlearn/video/step_carries.py  Welcher Gegenstand gehört zu jedem gelernten Schritt (SAM 2 vorwärts, rückwärts, notfalls Hand)
vidlearn/understand/agents.py  Gremium: Agenten mit eigenen Eingaben, Abstimmung, Zurückspulen, verstanden / nicht verstanden
vidlearn/understand/watch.py, action.py  Zuschauer: Qwen und InternVL (Bilder), V-JEPA 2 (Bewegung)
vidlearn/understand/internvideo2.py  Zuschauer InternVideo2 L/14 (Bewegung, Option): Nachbau ohne flash_attn
vidlearn/understand/inputs.py  Eingabe-Fassungen des ersten Netzes mit Zuschauer
vidlearn/understand/committee.py, observers.py  Mehrere Beobachter: Einigkeit, Lehrer, sicher / nicht verstanden, Berichte
vidlearn/understand/unseen.py  Prüfung auf fremdem Material (YouTube-Entwicklung), Netzgrößen
vidlearn/understand/refine.py, second_look.py, uncertainty.py, selfsup.py  Versuche ohne Gewinn: zweite Stufe, Pseudo-Labels
vidlearn/bewertung/          Oberfläche zum Annotieren: Eingaben und Annotationstabelle (store.py), Webserver (server.py), Seite (seite.html)
vidlearn/learn/segments.py  Objektbezogene Umrechnung einer Demo auf eine neue Szene + Retiming
vidlearn/learn/datagen.py   Datenmaschine (viele Szenen, nur Erfolge), Übertragungsrate je Video
vidlearn/learn/dataset.py   Demo-Datensätze (Speichern/Laden, Teilmengen)
vidlearn/learn/features.py  Zustandsmerkmale und Aktionsdarstellung der Policy
vidlearn/learn/policy.py    Policy mit Aktions-Chunks (Training, Agent)
vidlearn/learn/evaluate.py  Auswertung im geschlossenen Regelkreis, Störungen, Vergleichs-Agenten
vidlearn/learn/sequencer.py Mehrschritt-Aufgaben: TaskSpec → Sim-Aufgabe, Sequenzer über einer Fähigkeit, Auswertung
vidlearn/learn/skills.py    Fähigkeitsdaten: Einzelschritte in vielfältigen Szenen (Türme, Startposen), aus Videos; Ausweichen
scripts/                    Kommandozeilen-Werkzeuge (siehe oben)
tests/                      pytest
```

## Modellanpassungen gegenüber Menagerie

- Gravitationskompensation an allen Armgliedern (wie der reale Franka-Controller).
- Greiferregler 5× verstärkt (Menagerie-Original klemmt nur mit ca. 2,5 N, Würfel rutschten heraus).
- In der Umgebung: Sollwert-Interpolation innerhalb des Steuerschritts + Geschwindigkeits-Feedforward
  (reduziert den Nachlauf der Positionsregler von ca. 4 cm auf ca. 1 mm).

## Nächste Phasen (Weg zum Ziel: Physical AI aus YouTube-Videos)

**Leitprinzip:** Das System soll am Ende *intelligent* handeln – ohne fest einprogrammierte Verhaltensregeln (z. B.
„erst den Arm anheben“). Was der Roboter wegen seines Körpers anders machen muss als die Hand im Video, soll er aus
den Folgen in der Simulation lernen (Datenmaschine mit Varianten + Erfolgsfilter, RL mit Belohnung aus der TaskSpec).
Das feste Abheben im Sequenzer ist seit 30.12. durch Gelerntes ersetzt. Der Sicherheitstrichter in der Bahnumsetzung bleibt vorerst; er betrifft nur
die abgespielte Videobahn, nicht die Policy. Vorerst nur Simulation; später auf
verschiedene echte Roboter übertragbar.

**Leitkennzahl: ehrlich Ende-zu-Ende** (seit 10.12.) – Anteil der Clips, aus denen ohne Handarbeit eine *richtige*
TaskSpec entsteht *und* die Policy die Aufgabe im nachgestellten Video-Szenario löst (`scripts/end_to_end.py`, siehe
„Auswertung gegen annotierte Zeitpunkte“). Die bisherige Ausbeute (`run_multistep.py`, Abschnitt „Ausbeute je Video“)
misst nur den zweiten Teil: ob die Policy die *verstandene* Aufgabe löst. Ausgangswerte mit Labels: 43 / 32 / 3 %
statt 75 / 68 / 54 %; Stand 14.12.: 43 / 32 / 13 %, ohne Labels 40 / 37 / 11 %.

1. **B1 Verstehen 2.0** (umgesetzt, siehe Testset-Abschnitt): Kameras bei Schnitten und Einblendungen, richtige Hand
   über Schnitte, Objektverfolgung über Schnitte, Unterlagen mit Maßen, Prompt-Aufbereitung, Rückzug-Varianten in der
   Datenmaschine, Ausbeute. **Offen:** ungesehenes **Set B** (≥ 10 neue eigene Clips: Schnitte inkl. zeitversetzt,
   Unterlagen verschiedener Größe, „neben X“ dicht daneben, zwei sichtbare Hände, ≥ 3 neue Objekte, eine flache
   Seitenansicht).
2. **B2 Ohne Annotation, lokal mit Qwen-VL** (umgesetzt 29.11.): `--object-prompt auto` bzw. `evaluate_videos.py
   --no-labels` – Qwen3.5-2B (Apache-2.0, lokal, 4,8 GB Grafikspeicher, 8–28 s je Clip) benennt die bewegten Objekte
   samt Synonymen auf Schlüsselbildern. Nur lokal: Gewichte einmalig über `setup_assets.py`, danach `HF_HUB_OFFLINE=1`,
   `local_files_only`, kein `trust_remote_code`; `tests/test_vlm.py` blockiert alle Netzverbindungen. Ergebnis: ohne
   Labels ≈ mit Labels (Trainingsclips Simulation 75 / 75 %, T1–T23 13 / 14 von 23, Set B 3 / 5 von 16). Offen:
   Unterlagen und Relationen von Qwen in die TaskSpec übernehmen (`check_relation` ist vorhanden).
3. **B3 YouTube-Pilot** (entschieden 10.12.): 20–30 Clips, die der Nutzer sammelt und annotiert. Gemessen wird ohne
   Labels mit der ehrlichen Ende-zu-Ende-Zahl.
   - **Auswahl:**
     - Dritte-Person-Sicht auf einen Tisch, eine Person, Hände meist sichtbar;
     - Greifen, Ablegen, Stapeln oder Aufräumen starrer Objekte; kein Gießen, Schneiden oder Öffnen, das in der
       Simulation nicht abbildbar ist;
     - höchstens etwa 60 s bzw. auf den relevanten Teil zugeschnitten;
     - Schnitte und ruhige Kamerabewegung erlaubt.
     - Vorprüfung: `scripts/clip_check.py YouTube_Videos`. Ausschlussgründe sind keine Hand, eine bewegte Kamera
       (geprüft an fünf Stellen je Einstellung) und eine Auflösung unter 360 px. Nur als Hinweis erscheinen schwarze
       Balken, Hochformat, zwei Hände, Länge über 60 s und Einstellungen ohne Hand.
   - **Ablage:**
     - `YouTube_Videos/`; `*.mp4` ist gitignored, die Clips bleiben lokal (privater Forschungszweck).
     - Ausgaben nach `data/from_video_youtube_dev` bzw. `_test`, nie nach `data/from_video/`.
   - **Teilung vor dem Ansehen** per Zufall in eine Entwicklungs- und eine Testhälfte: `scripts/clip_check.py
     YouTube_Videos --teilung 0` legt sie einmalig in `YouTube_Videos/teilung.json` fest (wird nie überschrieben; später
     hinzugefügte Clips bleiben ungeteilt). Annotationen `YouTube_Videos/Annotations_dev.xml` bzw. `Annotations_test.xml`
     im bisherigen Format. Die Testhälfte wird einmal gemessen und bleibt danach unberührt.
     - Messen (Entwicklung): `evaluate_videos.py --annotations YouTube_Videos\Annotations_dev.xml --no-labels --out
       data\from_video_youtube_dev`, dann `run_multistep.py --tasks-dir data\from_video_youtube_dev --policies
       data\experiments\20261206_132852\policies --no-standard --yield-n 20` und `end_to_end.py --set YouTube-Entwicklung
       <bericht>.csv <lauf>\yield.json`.
4. **B4 Meilenstein 3.4 – RL-Feintuning** mit Schritt-Belohnung aus der TaskSpec (Strafe für verschobene Objekte):
   der Roboter lernt seine Körpergrenzen; vorgeschriebene Hilfen abschalten.
   - *Selbstverbesserung* (`scripts/self_improve.py`, 29.11.): Die Policy handelt selbst, behalten wird, was gelingt,
     ohne etwas zu verschieben, dann neu trainiert. **Verschlechtert** die Policy (Runde 0/1/2: 2er-Stapel 70/64/50 %,
     Turm 43/38/17 %, zwei ablegen 68/50/33 %, „dicht neben X“ 30/26/21 %; `data/experiments/20261129_184226/`):
     83 % der eigenen Episoden werden behalten, die Auswahl ist zu schwach, und die Policy imitiert ihr eigenes Rauschen
     und Zögern. Nach Runde 2 abgebrochen.
   - *Residual-RL* (`scripts/train_residual.py`, `vidlearn/learn/rl.py`): eine kleine Policy lernt mit PPO eine
     Korrektur der TCP-Position zur festen Flow-Policy; Belohnung Schrittfortschritt + Erfolg, Strafe je verschobenem
     Zentimeter eines anderen Objekts – lernt also auch aus Fehlschlägen. Erster Lauf (`data/experiments/20261129_191605/`,
     460 000 Schritte in Einzelschritt-Szenen, ≈ 17 min auf 6 Kernen): „dicht neben X“ 30 → **44 %**, „neben X“ 55 → 61 %,
     Ausbeute 82 → 85 % – genau das Belohnte (nicht wegschieben) wird gelernt; Mehrschritt-Aufgaben werden schlechter
     (Turm 43 → 32 %, zwei ablegen 68 → 58 %, stapeln-dann-daneben 17 → 9 %), weil die Korrektur Zustände nach dem
     Ablegen und am Schrittwechsel nie gesehen hat. Nächster Schritt: Training in Mehrschritt-Aufgaben (Sequenzer +
     Korrektur, Belohnung je erreichtem Schritt), länger und mit Formung über den Abstand zum Ziel.
   - *Mehrschritt-RL v1* (`--mode mix`, 920 000 Schritte, `data/experiments/20261129_202107/`): **schlechter** –
     nur „dicht neben X“ 30 → 37 %, sonst Verluste (zwei ablegen 68 → 38 %, Ausbeute 82 → 73 %). Unter dem
     Erkundungsrauschen (σ ≈ 0,3 × 1,5 cm) lernt die Korrektur eine Verschiebung, die ohne Rauschen schadet. v2: kleines
     Rauschen, Strafe auf die Korrekturgröße, potentialbasierte Formung über den Abstand Objekt → Ziel
     (`data/experiments/20261129_210433/`): überall leicht schlechter (zwei ablegen 68 → 52 %, „dicht neben X“ 30 → 24 %),
     die Trainingskurve bleibt flach. **Fazit:** Residual-PPO mit ≈ 1 Mio. Schritten bringt hier keinen Gewinn; nötig wären
     deutlich mehr Training oder ein anderer Ansatz (Flow-Policy direkt feintunen). Vorerst zurückgestellt.
5. **B5 Meilenstein 3.3 – bildbasierte Policy** (Front- + Handgelenkkamera, Domain-Randomisierung).
6. **B6 Übertragbarkeit:** zweiter Roboter aus Menagerie in der Simulation, aus denselben Videos trainiert.
7. **B7 Meilenstein 3.5 – Latent-Action-Modell** (Ausblick, sobald B3 eine Videosammlung liefert).
