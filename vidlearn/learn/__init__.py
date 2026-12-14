"""Lernen aus Video-Demos (Phase 3): objektbezogene Datenvermehrung, zielkonditionierte Policy, Auswertung.

- segments.py: Demo in objektbezogene Abschnitte zerlegen und auf eine neue Szene umrechnen
- datagen.py:  viele umgerechnete Demos in zufälligen Szenen ausführen, nur Erfolge behalten (Simulation als Prüfer)
- features.py: Zustandsmerkmale (objektzentriert, zielkonditioniert) und Aktionsdarstellung
- dataset.py:  Episoden laden, Normierung, Aktions-Chunks
- policy.py:   MLP-Policy mit Aktions-Chunks, Training, Agent für die Simulation
- evaluate.py: Auswertung im geschlossenen Regelkreis (ungesehene Seeds, Störungen)
"""
