"""
Video pipeline: frames -> tracks -> predictions -> per-frame JSON.

Everything the web interface draws comes from the JSON produced here, so the
overlays can be switched on and off live without re-running the analysis.
"""
from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from .predictor import BehindMotionPredictor, MotionMemory, PredictorConfig, describe_intent
from .tracking import AutoTracker, GuardedTracker, SteadyFrame, _iou, warp_points

MAX_WIDTH = 960
MAX_FRAMES = 3000


@dataclass
class AnalysisOptions:
    mode: str = "auto"                  # "auto" or "select"
    selections: List[dict] = field(default_factory=list)   # [{frame, box:[x,y,w,h]}]
    horizon: float = 4.0                # seconds of future to predict
    step: float = 0.2                   # seconds between predicted points
    steady_frame: bool = True           # camera motion compensation
    motion_memory: bool = True
    check_horizon: float = 1.0          # Truth Check horizon (s)
    history_s: float = 2.5              # trail length stored per frame


# --------------------------------------------------------------------------
# Frame extraction
# --------------------------------------------------------------------------
def extract_frames(video_path: str, out_dir: str, progress: Optional[Callable] = None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open this video. Try MP4, AVI, MOV or MKV.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not (1 <= fps <= 240):
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, MAX_WIDTH / max(w0, 1))
    w, h = int(round(w0 * scale)), int(round(h0 * scale))
    n = 0
    while n < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        if scale < 1.0:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(out_dir, f"{n:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        n += 1
        if progress and n % 10 == 0:
            progress(min(0.99, n / max(total, n + 1)))
    cap.release()
    if n == 0:
        raise ValueError("The video has no readable frames.")
    meta = {"fps": fps, "frames": n, "width": w, "height": h,
            "original_width": w0, "original_height": h0, "truncated": n >= MAX_FRAMES}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f)
    return meta


def read_frame(frames_dir: str, i: int):
    return cv2.imread(os.path.join(frames_dir, f"{i:05d}.jpg"))


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
class _Track:
    def __init__(self, tid):
        self.id = tid
        self.t: deque = deque(maxlen=600)
        self.p: deque = deque(maxlen=600)
        self.probs = None
        self.pending: List[list] = []      # [due_frame, pred_xy, radius, cv_xy]
        self.n = self.hits = 0
        self.err = self.cv_err = 0.0
        self.last_mem_t = -1e9
        self.box = None

    def warp(self, A):
        if len(self.p):
            pts = warp_points(A, np.array(self.p))
            self.p = deque([q for q in pts], maxlen=600)
        for item in self.pending:
            item[1] = warp_points(A, item[1][None])[0]
            item[3] = warp_points(A, item[3][None])[0]


def _r(a, nd=1):
    return np.round(np.asarray(a, float), nd).tolist()


def analyze(frames_dir: str, meta: dict, opts: AnalysisOptions,
            progress: Optional[Callable] = None) -> dict:
    fps, n_frames = meta["fps"], meta["frames"]
    W, H = meta["width"], meta["height"]
    diag = float(np.hypot(W, H))
    still = 0.03 * diag                     # px/s below which an object is standing still
    predictor = BehindMotionPredictor(PredictorConfig(cone_base=0.004 * diag))
    memory = MotionMemory(cell=diag / 28.0, min_count=4) if opts.motion_memory else None
    steady = SteadyFrame() if opts.steady_frame else None
    check_frames = max(1, int(round(opts.check_horizon * fps)))

    if opts.mode == "select":
        if not opts.selections:
            raise ValueError("Select at least one object first.")
        start = int(min(s["frame"] for s in opts.selections))
        pending_sel = sorted(opts.selections, key=lambda s: s["frame"])
        auto = None
    else:
        start = 0
        pending_sel = []
        auto = AutoTracker(W, H)

    selected: Dict[int, GuardedTracker] = {}
    tracks: Dict[int, _Track] = {}
    frames_out: List[Optional[dict]] = [None] * n_frames
    camera_motion = []
    t_start = time.perf_counter()
    pred_time = 0.0
    pred_count = 0
    sel_id = 1

    for fi in range(start, n_frames):
        frame = read_frame(frames_dir, fi)
        if frame is None:
            break
        t_now = fi / fps

        # ---- camera motion -------------------------------------------------
        A = np.eye(3)
        if steady is not None:
            A = steady.step(frame, [tr.box for tr in tracks.values() if tr.box is not None])
            if not np.allclose(A, np.eye(3)):
                for tr in tracks.values():
                    tr.warp(A)
                for st in selected.values():
                    st.warp(A)
        camera_motion.append(float(np.hypot(A[0, 2], A[1, 2])))

        # ---- tracking ------------------------------------------------------
        boxes: Dict[int, np.ndarray] = {}
        states: Dict[int, str] = {}
        if auto is not None:
            boxes = auto.update(frame)
            states = {k: "ok" for k in boxes}
        else:
            fresh = set()
            while pending_sel and int(pending_sel[0]["frame"]) == fi:
                s = pending_sel.pop(0)
                selected[sel_id] = GuardedTracker(sel_id, frame, s["box"], fps)
                selected[sel_id].hist.append((fi, GuardedTracker.centre(selected[sel_id].box)))
                boxes[sel_id] = selected[sel_id].box.copy()
                states[sel_id] = "ok"
                fresh.add(sel_id)
                sel_id += 1
            for tid, st in list(selected.items()):
                if tid in fresh:
                    continue
                others = [o.box for k, o in selected.items() if k != tid and o.state == "ok"]
                b, state = st.update(frame, fi, others)
                if state == "lost":
                    del selected[tid]
                    continue
                boxes[tid], states[tid] = b.copy(), state
            # two trusted boxes on the same object: the less consistent one coasts
            ok_ids = [k for k in boxes if states[k] == "ok" and k not in fresh]
            for i, a in enumerate(ok_ids):
                for bb in ok_ids[i + 1:]:
                    if states[a] == "ok" and states[bb] == "ok" and _iou(boxes[a], boxes[bb]) > 0.45:
                        da = selected[a].drift(fi, GuardedTracker.centre(boxes[a]))
                        db = selected[bb].drift(fi, GuardedTracker.centre(boxes[bb]))
                        loser = a if da > db else bb
                        selected[loser].start_coast(fi)
                        c = selected[loser].coast_position(fi)
                        bx = selected[loser].box
                        selected[loser].box = np.concatenate([c - bx[2:] / 2, bx[2:]])
                        boxes[loser], states[loser] = selected[loser].box.copy(), "coast"
            # forget the untrusted part of the history of objects that started coasting
            for tid, st in selected.items():
                if states.get(tid) == "coast" and tid in tracks and st.anchor is not None:
                    tr = tracks[tid]
                    t_anchor = st.anchor[0] / fps
                    keep = [(t, q) for t, q in zip(tr.t, tr.p) if t <= t_anchor + 1e-9]
                    tr.t = deque([k[0] for k in keep], maxlen=600)
                    tr.p = deque([k[1] for k in keep], maxlen=600)

        objects = []
        for tid, b in boxes.items():
            tr = tracks.setdefault(tid, _Track(tid))
            tr.box = b
            c = b[:2] + b[2:] / 2
            if states.get(tid) == "coast":
                st = selected[tid]
                ft = np.arange(opts.step, opts.horizon + 1e-9, opts.step)
                fused = c[None] + ft[:, None] * st.v[None]
                tr.pending = [q for q in tr.pending if q[0] > fi]
                objects.append({"id": int(tid), "box": _r(b), "c": _r(c), "coast": True,
                                "intent": "Hidden, estimating", "speed": round(float(np.linalg.norm(st.v)), 1),
                                "heading": round(float(np.degrees(np.arctan2(st.v[1], st.v[0]))), 1),
                                "turn": 0.0, "accel": 0.0, "still": False, "probs": {}, "hyps": {},
                                "fused": _r(fused), "radius": _r(0.004 * diag + 0.35 * np.linalg.norm(st.v) * ft),
                                "trail": _r(np.array(tr.p)[-25::3]) if len(tr.p) else []})
                continue
            tr.t.append(t_now)
            tr.p.append(c)

            # ---- Truth Check: score predictions that are now due ----------
            keep = []
            for due, pxy, rad, cvxy in tr.pending:
                if due == fi:
                    e = float(np.linalg.norm(pxy - c))
                    tr.n += 1
                    tr.hits += int(e <= rad)
                    tr.err += e
                    tr.cv_err += float(np.linalg.norm(cvxy - c))
                elif due > fi:
                    keep.append([due, pxy, rad, cvxy])
            tr.pending = keep

            obj = {"id": int(tid), "box": _r(b), "c": _r(c)}
            times = np.array(tr.t)
            pts = np.array(tr.p)
            span = times[-1] - times[0]
            if len(times) >= 3 and span >= 0.25:
                t0 = time.perf_counter()
                pred = predictor.predict(times, pts, horizon=opts.horizon, step=opts.step,
                                         memory=memory, prior_probs=tr.probs)
                pred_time += time.perf_counter() - t0
                pred_count += 1
                tr.probs = pred.probs
                speed = float(np.linalg.norm(pred.velocity))
                intent = describe_intent(pred.velocity, pred.turn_rate, pred.accel, pred.probs,
                                         still_speed=still)
                is_still = speed < still
                if is_still:     # collapse the fan for things that are not moving
                    fused = np.repeat(pred.position[None], len(pred.times), 0)
                    hyps = {k: fused for k in pred.hypotheses}
                else:
                    fused, hyps = pred.fused, pred.hypotheses
                obj.update({
                    "speed": round(speed, 1),
                    "heading": round(float(np.degrees(np.arctan2(pred.velocity[1], pred.velocity[0]))), 1),
                    "turn": round(float(np.degrees(pred.turn_rate)), 1),
                    "accel": round(pred.accel, 1),
                    "intent": intent,
                    "still": bool(is_still),
                    "probs": {k: round(v, 3) for k, v in pred.probs.items()},
                    "fused": _r(fused),
                    "hyps": {k: _r(v) for k, v in hyps.items()},
                    "radius": _r(pred.radius),
                })
                # schedule a Truth Check for this prediction
                k = int(round(opts.check_horizon / opts.step)) - 1
                if 0 <= k < len(fused):
                    if len(times) >= 2:
                        j = max(0, len(times) - 1 - max(1, int(round(0.2 * fps))))
                        dtj = times[-1] - times[j]
                        v_last = (pts[-1] - pts[j]) / dtj if dtj > 0 else np.zeros(2)
                    else:
                        v_last = np.zeros(2)
                    cv_xy = pts[-1] + v_last * opts.check_horizon
                    tr.pending.append([fi + check_frames, fused[k].copy(), float(pred.radius[k]), cv_xy])
                # feed Motion Memory a few times per second per object
                if memory is not None and not is_still and t_now - tr.last_mem_t >= 0.2:
                    memory.add(pred.position, pred.velocity)
                    tr.last_mem_t = t_now
            # trail
            m = times >= t_now - opts.history_s
            stride = max(1, int(round(fps / 10)))
            trail = pts[m][::-1][::stride][::-1]
            obj["trail"] = _r(trail)
            if tr.n:
                obj["truth"] = {"n": tr.n, "hit": round(tr.hits / tr.n, 3),
                                "err": round(tr.err / tr.n, 1), "cv_err": round(tr.cv_err / tr.n, 1)}
            objects.append(obj)

        # drop tracks that disappeared
        for tid in [t for t in tracks if t not in boxes]:
            if (auto is not None and tid not in auto.tracks) or (auto is None and tid not in selected):
                tracks.pop(tid, None)
        frames_out[fi] = {"objects": objects}
        if progress and fi % 5 == 0:
            progress((fi - start + 1) / max(1, n_frames - start))

    # ---- summary ----------------------------------------------------------
    elapsed = time.perf_counter() - t_start
    all_n = sum(tr.n for tr in tracks.values())
    summary = {
        "processed_frames": n_frames - start,
        "seconds": round(elapsed, 2),
        "fps_processing": round((n_frames - start) / max(elapsed, 1e-6), 1),
        "ms_per_prediction": round(1000 * pred_time / max(pred_count, 1), 3),
        "predictions": pred_count,
        "camera_motion_px_mean": round(float(np.mean(camera_motion)) if camera_motion else 0.0, 3),
    }
    # aggregate Truth Check over every object that ever existed in this run
    agg = {"n": 0, "hits": 0, "err": 0.0, "cv_err": 0.0}
    seen = {}
    for fr in frames_out:
        if not fr:
            continue
        for o in fr["objects"]:
            if "truth" in o:
                seen[o["id"]] = o["truth"]
    for t in seen.values():
        agg["n"] += t["n"]
        agg["hits"] += t["hit"] * t["n"]
        agg["err"] += t["err"] * t["n"]
        agg["cv_err"] += t["cv_err"] * t["n"]
    if agg["n"]:
        summary["truth_check"] = {
            "horizon_s": opts.check_horizon, "checks": agg["n"],
            "inside_cone": round(agg["hits"] / agg["n"], 3),
            "mean_error_px": round(agg["err"] / agg["n"], 2),
            "cv_mean_error_px": round(agg["cv_err"] / agg["n"], 2),
            "objects": len(seen),
        }
    return {
        "meta": meta,
        "options": {"mode": opts.mode, "horizon": opts.horizon, "step": opts.step,
                    "steady_frame": opts.steady_frame, "motion_memory": opts.motion_memory},
        "start": start,
        "frames": frames_out,
        "memory": memory.grid() if memory is not None else [],
        "memory_cell": memory.cell if memory is not None else 0,
        "summary": summary,
    }
