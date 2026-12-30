import argparse
import csv
import io
import threading
import webbrowser
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, abort, jsonify, render_template, request
from werkzeug.utils import secure_filename

from counter import BASE, Engine, find_models

VIDEOS = BASE / "videos"
VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"}

app = Flask(__name__)
engine = Engine()


def default_model(models):
    saved = engine.cfg["model"]
    return next((m for m in (saved, "yolov5s.pt", "motor.pt") if m in models), next(iter(models), None))


@app.get("/")
def index():
    models = find_models()
    return render_template("index.html", models=list(models), selected=default_model(models))


@app.get("/stream")
def stream():
    body = (b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n" for j in engine.frames())
    return Response(body, mimetype="multipart/x-mixed-replace; boundary=f")


@app.get("/api/state")
def state():
    return jsonify(engine.state())


@app.post("/api/start")
def start():
    body = request.get_json()
    model, kind, value = body.get("model"), body.get("kind"), str(body.get("value", "")).strip().strip('"')
    if model not in find_models():
        return jsonify(error="Model tidak ditemukan."), 400
    if kind == "camera":
        if not value.isdigit():
            return jsonify(error="Nomor kamera harus angka, misalnya 0."), 400
        engine.start(int(value), True, model)
    elif kind == "file":
        path = VIDEOS / secure_filename(value)
        if not value or not path.is_file():
            return jsonify(error="Pilih file video dulu."), 400
        engine.start(str(path), False, model)
    elif kind == "url" and value:
        is_file = Path(value).is_file()
        engine.start(value, not is_file, model)
    else:
        return jsonify(error="Isi alamat stream atau path file dulu."), 400
    return jsonify(ok=True)


@app.post("/api/stop")
def stop():
    request.get_json()
    engine.stop()
    return jsonify(ok=True)


@app.post("/api/reset")
def reset():
    request.get_json()
    engine.store.new_session()
    return jsonify(ok=True)


@app.post("/api/config")
def config():
    body, out = request.get_json(), {}
    if "line" in body:
        line = [min(1.0, max(0.0, float(v))) for v in body["line"]]
        if len(line) != 4:
            abort(400)
        out["line"] = line
    if "flip" in body:
        out["flip"] = bool(body["flip"])
    if "conf" in body:
        out["conf"] = min(0.9, max(0.15, float(body["conf"])))
    engine.configure(**out)
    return jsonify(ok=True)


@app.post("/api/upload")
def upload():
    f = request.files.get("video")
    name = secure_filename(f.filename) if f else ""
    if Path(name).suffix.lower() not in VIDEO_EXT:
        return jsonify(error="Format harus mp4, avi, mkv, mov, atau webm."), 400
    VIDEOS.mkdir(exist_ok=True)
    dest = VIDEOS / f"{datetime.now():%Y%m%d-%H%M%S}-{name}"
    f.save(dest)
    return jsonify(name=dest.name)


@app.get("/thumb/<int:event_id>")
def thumb(event_id):
    row = engine.store.query("SELECT thumb FROM events WHERE id=?", (event_id,))
    if not row or not row[0][0]:
        abort(404)
    return Response(row[0][0], mimetype="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.get("/export.csv")
def export():
    out = io.StringIO()
    w = csv.writer(out, delimiter=";")
    w.writerow(["waktu", "arah", "id_objek", "kelas", "keyakinan"])
    for ts, *rest in engine.store.query(
        "SELECT ts,direction,track,label,ROUND(conf,2) FROM events WHERE session=? ORDER BY id", (engine.store.session,)
    ):
        w.writerow([f"{datetime.fromtimestamp(ts):%Y-%m-%d %H:%M:%S}", *rest])
    name = f"hitungan-motor-{datetime.now():%Y%m%d-%H%M}.csv"
    return Response("\ufeff" + out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={name}"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.2, webbrowser.open, [url]).start()
    print(f"Penghitung Motor: {url}  (Ctrl+C untuk berhenti)")
    app.run("127.0.0.1", args.port, threaded=True)
