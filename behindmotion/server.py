"""Flask server that powers the Behind Motion web interface."""
from __future__ import annotations

import json
import os
import shutil
import threading
import uuid

from flask import Flask, abort, jsonify, request, send_file, send_from_directory

from .pipeline import AnalysisOptions, analyze, extract_frames
from .render import export_video

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")
RUNS = os.path.join(ROOT, "runs")
SAMPLES = os.path.join(ROOT, "data", "samples")
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024   # 1 GB uploads
SESSIONS: dict = {}
LOCK = threading.Lock()


def _set(sid, **kw):
    with LOCK:
        SESSIONS[sid].update(kw)


def _session(sid):
    s = SESSIONS.get(sid)
    if s is None:
        abort(404, "Unknown session")
    return s


def _start_extract(sid, video_path):
    def job():
        try:
            meta = extract_frames(video_path, SESSIONS[sid]["frames_dir"],
                                  progress=lambda p: _set(sid, progress=p))
            _set(sid, stage="ready", progress=1.0, meta=meta)
        except Exception as e:  # noqa: BLE001
            _set(sid, stage="error", error=str(e))
    threading.Thread(target=job, daemon=True).start()


def _new_session(video_path, name):
    sid = uuid.uuid4().hex[:12]
    d = os.path.join(RUNS, sid)
    os.makedirs(d, exist_ok=True)
    SESSIONS[sid] = {"id": sid, "name": name, "dir": d, "frames_dir": os.path.join(d, "frames"),
                     "stage": "extracting", "progress": 0.0, "meta": None, "error": None}
    _start_extract(sid, video_path)
    return sid


# ---------------------------------------------------------------- pages
@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")


@app.get("/<path:path>")
def static_files(path):
    full = os.path.join(WEB, path)
    if os.path.isfile(full):
        return send_from_directory(WEB, path)
    abort(404)


# ---------------------------------------------------------------- api
@app.get("/api/samples")
def samples():
    items = []
    if os.path.isdir(SAMPLES):
        for f in sorted(os.listdir(SAMPLES)):
            if os.path.splitext(f)[1].lower() in VIDEO_EXT:
                items.append({"name": f, "size_mb": round(os.path.getsize(os.path.join(SAMPLES, f)) / 1e6, 1)})
    return jsonify(items)


@app.post("/api/sample/<name>")
def open_sample(name):
    path = os.path.join(SAMPLES, os.path.basename(name))
    if not os.path.isfile(path):
        abort(404)
    return jsonify({"id": _new_session(path, name)})


@app.post("/api/upload")
def upload():
    f = request.files.get("video")
    if f is None or not f.filename:
        return jsonify({"error": "No file received"}), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in VIDEO_EXT:
        return jsonify({"error": f"Unsupported file type {ext}"}), 400
    os.makedirs(RUNS, exist_ok=True)
    tmp = os.path.join(RUNS, f"upload_{uuid.uuid4().hex}{ext}")
    f.save(tmp)
    return jsonify({"id": _new_session(tmp, f.filename)})


@app.get("/api/session/<sid>")
def status(sid):
    s = _session(sid)
    return jsonify({k: s.get(k) for k in ("id", "name", "stage", "progress", "meta", "error", "summary")})


@app.get("/api/session/<sid>/frame/<int:i>")
def frame(sid, i):
    s = _session(sid)
    p = os.path.join(s["frames_dir"], f"{i:05d}.jpg")
    if not os.path.isfile(p):
        abort(404)
    resp = send_file(p, mimetype="image/jpeg", max_age=3600)
    return resp


@app.post("/api/session/<sid>/analyze")
def run_analysis(sid):
    s = _session(sid)
    if s["stage"] not in ("ready", "done", "error") or not s.get("meta"):
        return jsonify({"error": "Video is not ready yet"}), 409
    body = request.get_json(force=True, silent=True) or {}
    opts = AnalysisOptions(
        mode=body.get("mode", "auto"),
        selections=body.get("selections", []),
        horizon=float(body.get("horizon", 4.0)),
        steady_frame=bool(body.get("steady_frame", True)),
        motion_memory=bool(body.get("motion_memory", True)),
    )
    _set(sid, stage="analyzing", progress=0.0, error=None)

    def job():
        try:
            res = analyze(s["frames_dir"], s["meta"], opts, progress=lambda p: _set(sid, progress=p))
            with open(os.path.join(s["dir"], "result.json"), "w") as f:
                json.dump(res, f, separators=(",", ":"))
            _set(sid, stage="done", progress=1.0, summary=res["summary"])
        except Exception as e:  # noqa: BLE001
            _set(sid, stage="error", error=str(e))
    threading.Thread(target=job, daemon=True).start()
    return jsonify({"ok": True})


@app.get("/api/session/<sid>/result")
def result(sid):
    s = _session(sid)
    p = os.path.join(s["dir"], "result.json")
    if not os.path.isfile(p):
        abort(404)
    return send_file(p, mimetype="application/json")


@app.get("/api/session/<sid>/export")
def export(sid):
    s = _session(sid)
    p = os.path.join(s["dir"], "result.json")
    if not os.path.isfile(p):
        abort(404)
    with open(p) as f:
        res = json.load(f)
    horizon = float(request.args.get("horizon", 2.0))
    out = os.path.join(s["dir"], "behind_motion_export.mp4")
    export_video(s["frames_dir"], res, out, horizon=horizon)
    return send_file(out, as_attachment=True, download_name="behind_motion_export.mp4")


@app.delete("/api/session/<sid>")
def delete(sid):
    s = SESSIONS.pop(sid, None)
    if s:
        shutil.rmtree(s["dir"], ignore_errors=True)
    return jsonify({"ok": True})
