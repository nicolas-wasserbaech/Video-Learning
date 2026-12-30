"""Kleiner Webserver der Oberfläche – nur Standardbibliothek, nur auf diesem Rechner (127.0.0.1) erreichbar."""
from __future__ import annotations

import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from vidlearn.bewertung import store as S
from vidlearn.paths import ROOT

PAGE = Path(__file__).with_name("seite.html")
LOGS = S.HOME / "protokolle"
MAX_UPLOAD = 2 << 30
NEED_MB = 5500  # Qwen und V-JEPA 2 brauchen nacheinander so viel freien Grafikspeicher


def free_gpu_mb() -> int | None:
    """Freier Grafikspeicher in MB; None ohne NVIDIA-Karte."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        return int(out.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class Jobs:
    """Auswerten und Lernen, immer nur eins zur Zeit (8 GB Grafikspeicher). Gestoppt werden nur selbst gestartete Prozesse."""

    def __init__(self, need_mb: int = NEED_MB):
        self.need_mb, self.items, self.queue, self.proc = need_mb, [], deque(), None
        self.wake = threading.Condition()
        threading.Thread(target=self._work, daemon=True).start()

    def add(self, kind: str, title: str, cmd: list[str], clip: str | None = None) -> dict:
        with self.wake:
            for j in self.items:
                if j["art"] == kind and j["clip"] == clip and j["stand"] in ("wartet", "läuft"):
                    return j
            j = {"id": len(self.items) + 1, "art": kind, "titel": title, "clip": clip, "stand": "wartet", "hinweis": "", "beginn": None, "ende": None}
            self.items.append(j)
            self.queue.append((j, cmd))
            self.wake.notify()
            return j

    def stop(self, job_id: int) -> None:
        with self.wake:
            j = next(x for x in self.items if x["id"] == job_id)
            if j["stand"] == "wartet":
                self.queue = deque(q for q in self.queue if q[0] is not j)
                j["stand"] = "abgebrochen"
            elif j["stand"] == "läuft" and self.proc is not None:
                j["stand"] = "abgebrochen"
                if os.name == "nt":  # samt der Unterprozesse, die er gestartet hat
                    subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
                else:
                    self.proc.terminate()

    def log(self, j: dict) -> Path:
        return LOGS / f"{time.strftime('%Y%m%d', time.localtime(j['beginn'] or time.time()))}_{os.getpid()}_{j['id']}.log"

    def view(self) -> list[dict]:
        out = []
        for j in self.items[-12:]:
            d = dict(j)
            if j["beginn"]:
                d["dauer"] = round((j["ende"] or time.time()) - j["beginn"])
                f = self.log(j)
                text = f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""
                d["letzte"] = [x.strip()[:220] for x in re.split(r"[\r\n]+", text) if x.strip() and "%|" not in x][-6:]
            out.append(d)
        return out

    def _work(self) -> None:
        while True:
            with self.wake:
                while not self.queue:
                    self.wake.wait()
                j, cmd = self.queue[0]
            free = free_gpu_mb()
            if free is not None and free < self.need_mb:  # andere Messung oder ein Spiel: nie in den Hauptspeicher auslagern
                j["hinweis"] = f"wartet auf Grafikspeicher ({free / 1024:.1f} GB frei, {self.need_mb / 1024:.1f} GB nötig)"
                time.sleep(5)
                continue
            with self.wake:
                if not self.queue or self.queue[0][0] is not j:
                    continue
                self.queue.popleft()
                j.update(stand="läuft", hinweis="", beginn=time.time())
            LOGS.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
            with open(self.log(j), "w", encoding="utf-8", errors="replace") as f:
                self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
                code = self.proc.wait()
            j["ende"], self.proc = time.time(), None
            if j["stand"] == "läuft":
                j["stand"] = "fertig" if code == 0 else "fehlgeschlagen"


def clip_row(c: S.Clip) -> dict:
    r = S.load_rating(c)
    state = "fertig" if r and r["fertig"] else ("angefangen" if r else ("ausgewertet" if S.result_stem(c) else "neu"))
    return {"key": c.key, "gruppe": c.group, "name": c.name, "stand": state}


def overview(clips: dict[str, S.Clip]) -> dict:
    done = [(c, r) for c, r in ((c, S.load_rating(c)) for c in clips.values()) if r and r["fertig"]]
    total: dict[str, int] = {}
    for _, r in done:
        for k, v in S.mistakes(r).items():
            total[k] = total.get(k, 0) + v
    from vidlearn.understand import apply

    m = apply.latest_model()
    return {"clips": [clip_row(c) for c in clips.values()], "gruppen": {k: v[0] for k, v in S.GROUPS.items()}, "gesperrt": len(S.locked_clips()),
            "fehler": total, "geprueft": len(done), "lernbar": sum(S.learnable(c) for c, _ in done),
            "namen": S.known_names(), "modell": m.name if m else None, "kandidat": apply.candidate()}  # fmt: skip


def detail(c: S.Clip) -> dict:
    stem = S.result_stem(c)
    cmp = None if stem is None else stem.with_name(f"{stem.name}_compare.mp4")
    table = S.table_file(c.group)
    return {"key": c.key, "name": c.name, "gruppe": c.group, "tabelle": f"{table.parent.name}/{table.name}" if table else None,
            "erkannt": S.detected(c), "annotation": S.annotated(c), "korrektur": S.load_rating(c), "kaesten": S.boxes(c),
            "vergleich": bool(cmp and cmp.exists())}  # fmt: skip


class Handler(BaseHTTPRequestHandler):
    jobs: Jobs
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:  # keine Zeile je Anfrage
        pass

    # -------------------------------------------------------------------------------------------- Antworten
    def _send(self, body: bytes, kind: str, code: int = 200, **headers) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in headers.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, code: int = 200) -> None:
        self._send(json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", code)

    def _local(self) -> bool:
        """Nur Aufrufe an diesen Rechner selbst – eine fremde Webseite soll den Server nicht über einen eigenen Namen ansprechen können."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost")

    def _clip(self, key: str) -> S.Clip:
        return S.list_clips()[key]  # nur aufgelistete Clips, nie ein Pfad aus der Anfrage

    def _file(self, path: Path) -> None:
        """Datei mit Range-Unterstützung (der Browser springt sonst im Video nicht)."""
        size = path.stat().st_size
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
        a, b = 0, size - 1
        if m and (m[1] or m[2]):
            a, b = (int(m[1]), min(int(m[2]), size - 1) if m[2] else size - 1) if m[1] else (max(0, size - int(m[2])), size - 1)
            if a > b:
                return self._send(b"", "text/plain", 416, Content_Range=f"bytes */{size}")
        self.send_response(206 if m else 200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        self.send_header("Cache-Control", "no-cache")
        if m:
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(a)
            left = b - a + 1
            while left > 0 and (chunk := f.read(min(1 << 18, left))):
                self.wfile.write(chunk)
                left -= len(chunk)

    # -------------------------------------------------------------------------------------------- Anfragen
    def _run(self, handle) -> None:
        if not self._local():
            return self._send(b"", "text/plain", 403)
        try:
            handle()
        except (ConnectionError, BrokenPipeError):  # Browser hat das Laden abgebrochen (Springen im Video)
            self.close_connection = True
        except (KeyError, StopIteration):
            self._json({"fehler": "Nicht gefunden."}, 404)
        except (ValueError, TypeError) as e:
            self._json({"fehler": str(e)}, 400)

    def do_GET(self) -> None:
        self._run(self._get)

    def do_POST(self) -> None:
        self._run(self._post)

    def _get(self) -> None:
        url = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/":
            self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/favicon.ico":
            self._send(b"", "image/x-icon", 204)
        elif url.path == "/api/clips":
            self._json(overview(S.list_clips()))
        elif url.path == "/api/clip":
            self._json(detail(self._clip(q["key"])))
        elif url.path == "/api/schnitte":
            self._json({"schnitte": S.cuts(self._clip(q["key"]))})
        elif url.path == "/api/auftraege":
            self._json(self.jobs.view())
        elif url.path == "/video":
            c = self._clip(q["key"])
            if q.get("art") == "vergleich":
                stem = S.result_stem(c)
                f = stem.with_name(f"{stem.name}_compare.mp4") if stem else None
                if f is None or not f.exists():
                    raise KeyError(c.key)
                self._file(f)
            else:
                self._file(c.video)
        else:
            raise KeyError(url.path)

    def _post(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if self.headers.get("X-Bewertung") != "1":  # eigene Kopfzeile: fremde Webseiten können sie nicht mitschicken
            self.close_connection = True
            return self._json({"fehler": "Nur aus der Oberfläche."}, 403)
        path = urlsplit(self.path).path
        if path == "/api/hochladen":
            return self._upload(length)
        if length > 5_000_000:
            self.close_connection = True
            raise ValueError("Anfrage zu groß")
        data = json.loads(self.rfile.read(length) or b"{}")
        if path == "/api/korrektur":
            self._json(S.save_rating(self._clip(data["key"]), data))
        elif path == "/api/auswerten":
            self._json(self._analyse(self._clip(data["key"])))
        elif path == "/api/lernen":
            for c, _ in S.finished():  # von Hand annotierte Videos hat die Maschine noch nie gesehen: erst ansehen, dann lernen
                if S.learnable(c) and not S.looked_at(c):
                    self._analyse(c)
            self._json(self.jobs.add("lernen", "Aus Korrekturen lernen", [sys.executable, "scripts/train_understanding.py", "modell", "--korrekturen"]))
        elif path == "/api/uebernehmen":
            from vidlearn.understand import apply

            self._json({"modell": apply.adopt_candidate(bool(data.get("ja", True))).name})
        elif path == "/api/stoppen":
            self.jobs.stop(int(data["id"]))
            self._json({"ok": True})
        else:
            raise KeyError(path)

    def _analyse(self, c: S.Clip) -> dict:
        out = S.OUT / f"{c.group}_{c.name}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "scripts/video_to_trajectory.py", str(c.video), "--compare", "--out", str(out)]
        return self.jobs.add("auswerten", f"{c.name} auswerten", cmd, c.key)

    def _upload(self, length: int) -> None:
        name = Path(unquote(self.headers.get("X-Dateiname") or "")).name
        stem, suffix = re.sub(r"[^\w\-]+", "_", Path(name).stem).strip("_")[:80], Path(name).suffix.lower()
        self.close_connection = True  # bricht der Upload mit einem Fehler ab, bleibt sonst ungelesener Inhalt in der Leitung
        if suffix not in S.SUFFIXES or not stem:
            raise ValueError("Bitte eine Videodatei wählen (mp4, mov, m4v, webm, mkv)")
        if not 0 < length <= MAX_UPLOAD:
            raise ValueError("Datei ist leer oder größer als 2 GB")
        S.NEW_VIDEOS.mkdir(exist_ok=True)
        out, tmp = S.NEW_VIDEOS / (stem + suffix), S.NEW_VIDEOS / f".{stem}.{threading.get_ident()}.teil"
        if any(p.stem == stem for p in S.NEW_VIDEOS.iterdir()):
            raise ValueError(f"Ein Video namens {stem} gibt es schon")
        try:
            with open(tmp, "wb") as f:
                left = length
                while left > 0 and (chunk := self.rfile.read(min(1 << 20, left))):
                    f.write(chunk)
                    left -= len(chunk)
            if left:
                raise ValueError("Upload unvollständig")
            if S.is_locked(tmp):
                raise ValueError("Dieser Clip gehört zur zurückgehaltenen Testhälfte. Er bleibt gesperrt, damit wir am Ende ehrlich messen können.")
            tmp.replace(out)
        finally:
            tmp.unlink(missing_ok=True)
        self._json({"key": f"neu:{stem}"})


def serve(port: int = 8765, jobs: Jobs | None = None) -> ThreadingHTTPServer:
    """Server anlegen (ohne zu starten); Port 0 = irgendein freier."""
    for g in S.GROUPS:  # war eine Tabelle beim letzten Mal in Excel geöffnet, wird sie jetzt nachgezogen
        S.write_table(g)
    handler = type("SeitenHandler", (Handler,), {"jobs": jobs or Jobs()})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server
