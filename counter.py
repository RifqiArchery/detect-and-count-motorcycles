import json
import os
import sqlite3
import threading
import time
import warnings
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

warnings.filterwarnings("ignore", category=FutureWarning)

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
CONFIG = DATA / "config.json"
MOTOR_NAMES = {"motor", "motorcycle", "motorbike", "sepeda motor"}

# bgr
YELLOW, BLUE, ORANGE = (60, 200, 245), (229, 135, 57), (38, 89, 217)


def find_models():
    found = {}
    for folder in (BASE, BASE.parent):
        for p in sorted(folder.glob("*.pt")):
            found.setdefault(p.name, p)
    return found


class LineCounter:
    """+1 saat titik pindah ke sisi positif garis, -1 untuk arah sebaliknya."""

    def __init__(self, a, b, margin):
        self.a, self.b, self.margin = np.array(a, float), np.array(b, float), margin
        self.last = {}

    def _side(self, p):
        d = self.b - self.a
        return (d[0] * (p[1] - self.a[1]) - d[1] * (p[0] - self.a[0])) / (np.hypot(*d) or 1)

    def update(self, tid, p):
        dist = self._side(p)
        # zona mati di sekitar garis supaya kotak yang bergetar tidak terhitung berulang
        if abs(dist) < self.margin:
            return 0
        prev = self.last.get(tid)
        self.last[tid] = (dist, p)
        if prev is None or (prev[0] > 0) == (dist > 0):
            return 0
        t = prev[0] / (prev[0] - dist)
        hit = np.array(prev[1]) + t * (np.array(p) - np.array(prev[1]))
        d = self.b - self.a
        along = np.dot(hit - self.a, d) / (np.dot(d, d) or 1)
        if not 0 <= along <= 1:
            return 0
        return 1 if dist > 0 else -1

    def keep(self, ids):
        self.last = {k: v for k, v in self.last.items() if k in ids}


class Store:
    def __init__(self, path):
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(
            """CREATE TABLE IF NOT EXISTS sessions(id INTEGER PRIMARY KEY, started REAL);
               CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, session INTEGER, ts REAL,
                 direction TEXT, track INTEGER, label TEXT, conf REAL, thumb BLOB);
               CREATE INDEX IF NOT EXISTS ev_session ON events(session, ts);"""
        )
        row = self.db.execute("SELECT MAX(id) FROM sessions").fetchone()
        self.session = row[0] or self.new_session()

    def new_session(self):
        with self.lock, self.db:
            self.session = self.db.execute("INSERT INTO sessions(started) VALUES(?)", (time.time(),)).lastrowid
        return self.session

    def add(self, direction, track, label, conf, thumb):
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO events(session,ts,direction,track,label,conf,thumb) VALUES(?,?,?,?,?,?,?)",
                (self.session, time.time(), direction, track, label, conf, thumb),
            )

    def query(self, sql, args=()):
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def summary(self):
        s = (self.session,)
        counts = dict(self.query("SELECT direction, COUNT(*) FROM events WHERE session=? GROUP BY direction", s))
        recent = self.query(
            "SELECT id,ts,direction,track,label,conf FROM events WHERE session=? ORDER BY id DESC LIMIT 30", s
        )
        return {
            "masuk": counts.get("masuk", 0),
            "keluar": counts.get("keluar", 0),
            "events": [dict(zip(("id", "ts", "direction", "track", "label", "conf"), r)) for r in recent],
            "bins": self._bins(),
        }

    def _bins(self, limit=16):
        s = (self.session,)
        lo, hi = self.query("SELECT MIN(ts), MAX(ts) FROM events WHERE session=?", s)[0]
        if lo is None:
            return {"step": 60, "rows": []}
        offset = -time.timezone
        steps = (60, 300, 900, 3600, 10800, 86400, 604800)
        for step in steps:
            first, last = int((lo + offset) // step), int((hi + offset) // step)
            if last - first < limit or step == steps[-1]:
                break
        first = max(first, last - limit + 1)
        rows = {i: {"ts": i * step - offset, "masuk": 0, "keluar": 0} for i in range(first, last + 1)}
        for i, direction, n in self.query(
            "SELECT CAST((ts+?)/? AS INTEGER), direction, COUNT(*) FROM events WHERE session=? GROUP BY 1,2",
            (offset, step, self.session),
        ):
            if i in rows:
                rows[i][direction] = n
        return {"step": step, "rows": list(rows.values())}


class LiveCapture:
    """Selalu memberi frame terbaru dan menyambung ulang kalau stream putus."""

    def __init__(self, source, stop):
        self.source, self.stop = source, stop
        self.cap = self._open()
        self.ok = self.cap.isOpened()
        self.frame, self.seq, self.seen = None, 0, 0
        self.cond = threading.Condition()
        if self.ok:
            threading.Thread(target=self._loop, daemon=True).start()
        else:
            self.cap.release()

    def _open(self):
        if isinstance(self.source, int):
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            return cap
        return cv2.VideoCapture(self.source)

    def _loop(self):
        while not self.stop.is_set():
            ok, frame = self.cap.read()
            if ok:
                with self.cond:
                    self.frame, self.seq = frame, self.seq + 1
                    self.cond.notify()
                continue
            self.cap.release()
            if self.stop.wait(2):
                break
            self.cap = self._open()
        self.cap.release()

    def read(self, timeout=1.0):
        with self.cond:
            if not self.cond.wait_for(lambda: self.seq != self.seen, timeout):
                return None
            self.seen = self.seq
            return self.frame


class Engine:
    def __init__(self):
        DATA.mkdir(exist_ok=True)
        self.store = Store(DATA / "hitungan.db")
        self.cfg = {"line": [0.05, 0.55, 0.95, 0.55], "flip": False, "conf": 0.35, "model": None}
        if CONFIG.exists():
            self.cfg.update(json.loads(CONFIG.read_text("utf-8")))
        self.models = {}
        self.control = threading.Lock()
        self.cond = threading.Condition()
        self.jpeg, self.jpeg_seq = None, 0
        self.stop_evt, self.thread = threading.Event(), None
        self.line_version = 0
        self.status, self.message = "idle", ""
        self.fps, self.size, self.visible, self.labels, self.is_motor = 0.0, None, 0, [], True

    def configure(self, **kw):
        self.cfg.update(kw)
        self.line_version += 1
        CONFIG.write_text(json.dumps(self.cfg), "utf-8")

    def start(self, source, live, model_name):
        with self.control:
            self._halt()
            self.configure(model=model_name)
            self.stop_evt = threading.Event()
            self.status, self.message = "loading", "Memuat model"
            self.thread = threading.Thread(target=self._guard, args=(source, live, model_name, self.stop_evt), daemon=True)
            self.thread.start()

    def stop(self):
        with self.control:
            self._halt()
            self.status, self.message = "idle", ""

    def _halt(self):
        self.stop_evt.set()
        if self.thread:
            self.thread.join(timeout=8)
            self.thread = None

    def _set(self, stop, status, message=""):
        if not stop.is_set():
            self.status, self.message = status, message

    def _guard(self, source, live, model_name, stop):
        try:
            self._run(source, live, model_name, stop)
        except Exception as e:
            self._set(stop, "error", str(e))
        finally:
            self.fps, self.visible = 0.0, 0

    def _load(self, name):
        if name not in self.models:
            path = find_models()[name]
            hub = Path(torch.hub.get_dir()) / "ultralytics_yolov5_master"
            repo, src = (str(hub), "local") if hub.exists() else ("ultralytics/yolov5", "github")
            m = torch.hub.load(repo, "custom", path=str(path), source=src, verbose=False)
            motor = [i for i, n in m.names.items() if n.lower() in MOTOR_NAMES]
            m.classes, m.agnostic, m.conf = motor or None, True, 0.1
            self.models[name] = (m, [m.names[i] for i in (motor or m.names)], bool(motor))
        return self.models[name]

    def _run(self, source, live, model_name, stop):
        model, self.labels, self.is_motor = self._load(model_name)
        self._set(stop, "loading", "Membuka sumber video")
        if live:
            cap = LiveCapture(source, stop)
            opened, period = cap.ok, 0
        else:
            cap = cv2.VideoCapture(source)
            opened, period = cap.isOpened(), 1 / (cap.get(cv2.CAP_PROP_FPS) or 25)
        if not opened:
            raise RuntimeError("Sumber video tidak bisa dibuka. Periksa nomor kamera, alamat, atau filenya.")

        targs = SimpleNamespace(track_high_thresh=0.35, track_low_thresh=0.1, new_track_thresh=0.35,
                                track_buffer=30, match_thresh=0.8, fuse_score=True)
        tracker = BYTETracker(targs)
        trails, flash, seen = {}, {}, {}
        counter, version, n = None, -1, 0
        times, due = deque(maxlen=30), time.perf_counter()
        self._set(stop, "running")

        while not stop.is_set():
            if live:
                frame = cap.read()
                if frame is None:
                    self._set(stop, "waiting", "Menunggu gambar dari kamera")
                    continue
                self._set(stop, "running")
            else:
                ok, frame = cap.read()
                if not ok:
                    self._set(stop, "done", "Video selesai")
                    break
            n += 1
            h, w = frame.shape[:2]
            self.size = (w, h)
            if version != self.line_version:
                version = self.line_version
                x1, y1, x2, y2 = self.cfg["line"]
                counter = LineCounter((x1 * w, y1 * h), (x2 * w, y2 * h), 0.008 * np.hypot(w, h))
                targs.track_high_thresh = targs.new_track_thresh = self.cfg["conf"]

            det = model(frame[..., ::-1].copy(), size=640).xyxy[0].cpu().numpy()
            tracks = tracker.update(Boxes(det.reshape(-1, 6), (h, w)))
            canvas = frame.copy()
            self.visible = len(tracks)
            for x1, y1, x2, y2, tid, conf, cls, *_ in tracks:
                tid = int(tid)
                center = ((x1 + x2) / 2, (y1 + y2) / 2)
                seen[tid] = n
                trails.setdefault(tid, deque(maxlen=24)).append(center)
                move = counter.update(tid, center)
                if move:
                    direction = "masuk" if (move > 0) != self.cfg["flip"] else "keluar"
                    self.store.add(direction, tid, model.names[int(cls)], float(conf), self._thumb(frame, x1, y1, x2, y2))
                    flash[tid] = (n + 25, BLUE if direction == "masuk" else ORANGE)
                until, color = flash.get(tid, (0, YELLOW))
                self._draw(canvas, (x1, y1, x2, y2), tid, trails[tid], color if n <= until else YELLOW, n <= until)

            if n % 60 == 0:
                alive = {t for t, last in seen.items() if n - last <= 90}
                counter.keep(alive)
                seen = {t: seen[t] for t in alive}
                trails = {t: v for t, v in trails.items() if t in alive}
                flash = {t: v for t, v in flash.items() if t in alive}

            self._publish(canvas, stop)
            if period:
                due = max(due + period, time.perf_counter() - period)
                time.sleep(max(0, due - time.perf_counter()))
            times.append(time.perf_counter())
            if len(times) > 1:
                self.fps = (len(times) - 1) / (times[-1] - times[0])
        if not live:
            cap.release()

    @staticmethod
    def _thumb(frame, x1, y1, x2, y2):
        h, w = frame.shape[:2]
        side = max(x2 - x1, y2 - y1) * 0.6
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        crop = frame[int(max(0, cy - side)):int(min(h, cy + side)) + 1, int(max(0, cx - side)):int(min(w, cx + side)) + 1]
        if not crop.size:
            return None
        return cv2.imencode(".jpg", cv2.resize(crop, (112, 112)), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()

    @staticmethod
    def _draw(img, box, tid, trail, color, strong):
        k = max(1, round(img.shape[1] / 640))
        pts = np.array(trail, np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, color, k, cv2.LINE_AA)
        x1, y1, x2, y2 = map(int, box)
        if strong:
            layer = img.copy()
            cv2.rectangle(layer, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(layer, 0.3, img, 0.7, 0, img)
        c = max(8, min(x2 - x1, y2 - y1) // 4)
        for x, y, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            cv2.polylines(img, [np.array([(x + sx * c, y), (x, y), (x, y + sy * c)], np.int32)], False, color, 2 * k, cv2.LINE_AA)
        cv2.putText(img, str(tid), (x1 + 3 * k, max(12 * k, y1 - 5 * k)), cv2.FONT_HERSHEY_DUPLEX, 0.45 * k, (0, 0, 0), 3 * k, cv2.LINE_AA)
        cv2.putText(img, str(tid), (x1 + 3 * k, max(12 * k, y1 - 5 * k)), cv2.FONT_HERSHEY_DUPLEX, 0.45 * k, color, k, cv2.LINE_AA)

    def _publish(self, img, stop):
        if stop.is_set():
            return
        h, w = img.shape[:2]
        if w > 1280:
            img = cv2.resize(img, (1280, round(h * 1280 / w)), interpolation=cv2.INTER_AREA)
        data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        with self.cond:
            self.jpeg, self.jpeg_seq = data, self.jpeg_seq + 1
            self.cond.notify_all()

    def frames(self):
        seq = -1
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.jpeg_seq != seq and self.jpeg, timeout=1)
                data, seq = self.jpeg, self.jpeg_seq
            if data:
                yield data
            else:
                time.sleep(0.2)

    def state(self):
        return {
            "status": self.status, "message": self.message, "fps": round(self.fps, 1), "size": self.size,
            "visible": self.visible, "labels": self.labels, "is_motor": self.is_motor,
            **{k: self.cfg[k] for k in ("line", "flip", "conf")}, **self.store.summary(),
        }
