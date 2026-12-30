"""Oberfläche im Browser: neue Videos annotieren, Auswertungen prüfen, die Netze daraus lernen lassen.

  python scripts/bewerten.py                 # öffnet http://127.0.0.1:8765
  python scripts/bewerten.py --port 9000 --kein-browser

Alles bleibt auf diesem Rechner. Neue Videos landen in Bewertungs_Videos/, Eingaben in data/bewertung/, fertige Annotationen zusätzlich als
Excel-Tabelle Annotations.xml neben den Videos (lesbar für evaluate_videos.py --annotations). Vorhandene, von Hand gepflegte Annotationen werden
nur gelesen, die zurückgehaltene YouTube-Testhälfte ist gesperrt. Beenden mit Strg+C."""
import argparse
import sys
import webbrowser

from vidlearn.bewertung.server import serve


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765, help="Port auf diesem Rechner (Standard 8765)")
    ap.add_argument("--kein-browser", action="store_true", help="Seite nicht automatisch öffnen")
    args = ap.parse_args()
    try:
        server = serve(args.port)
    except OSError:
        print(f"Port {args.port} ist belegt - laeuft die Oberflaeche schon? Sonst: --port {args.port + 1}")
        return 1
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Oberfläche: {url}  (beenden mit Strg+C)")
    if not args.kein_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Beendet.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
