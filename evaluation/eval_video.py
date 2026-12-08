"""
Video experiments on the OpenCV pedestrian sequence (data/samples/vtest.avi).

1. Static camera: full pipeline in automatic mode, Truth Check at 1 s.
2. Moving camera: the same footage is cropped with a known moving window
   (slow pan + small shake), so the true camera motion is known exactly.
   Object positions come from experiment 1 and are shifted by the window.
   We then predict 1 s and 2 s ahead
       (a) without compensation, and
       (b) with Steady Frame (camera motion estimated from the pixels),
   and measure the error against where each person really goes, expressed
   in the coordinates of the frame the prediction was made in.

    python evaluation/eval_video.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from behindmotion.pipeline import AnalysisOptions, analyze, extract_frames, read_frame  # noqa: E402
from behindmotion.predictor import BehindMotionPredictor, PredictorConfig  # noqa: E402
from behindmotion.tracking import SteadyFrame, warp_points  # noqa: E402

VIDEO = os.path.join(ROOT, "data", "samples", "vtest.avi")
OUT = os.path.join(ROOT, "evaluation", "results")


def camera_offset(t, rng):
    ox = 64 + 58 * np.sin(2 * np.pi * t / 9.0) + rng.normal(0, 1.5)
    oy = 48 + 36 * np.sin(2 * np.pi * t / 6.0 + 1.0) + rng.normal(0, 1.5)
    return np.array([ox, oy])


def main():
    os.makedirs(OUT, exist_ok=True)
    tmp = tempfile.mkdtemp()
    meta = extract_frames(VIDEO, tmp)
    fps = meta["fps"]

    # ---------------- experiment 1 -----------------------------------------
    res = analyze(tmp, meta, AnalysisOptions(mode="auto", steady_frame=True, motion_memory=True))
    res_nomem = analyze(tmp, meta, AnalysisOptions(mode="auto", steady_frame=True, motion_memory=False))
    static = {"with_memory": res["summary"], "without_memory": res_nomem["summary"]}
    print("static:", json.dumps(static, indent=1))

    # tracks: id -> {frame: centre}
    tracks = {}
    for fi, fr in enumerate(res["frames"]):
        for o in (fr or {}).get("objects", []):
            tracks.setdefault(o["id"], {})[fi] = (np.array(o["c"]), np.array(o["box"]))
    tracks = {k: v for k, v in tracks.items() if len(v) >= 3 * fps}

    # ---------------- experiment 2 -----------------------------------------
    rng = np.random.default_rng(7)
    n = meta["frames"]
    offs = np.array([camera_offset(i / fps, rng) for i in range(n)])
    cw, ch = 640, 480
    steady = SteadyFrame()
    est_A = [np.eye(3)]
    trans_err = []
    for i in range(n):
        fr = read_frame(tmp, i)
        ox, oy = offs[i].round().astype(int)
        crop = fr[oy:oy + ch, ox:ox + cw]
        boxes = []
        for t in tracks.values():
            if i in t:
                b = t[i][1].copy()
                b[:2] -= offs[i].round()
                boxes.append(b)
        A = steady.step(crop, boxes)
        if i > 0:
            est_A.append(A)
            true_shift = -(offs[i].round() - offs[i - 1].round())
            trans_err.append(float(np.linalg.norm(A[:2, 2] - true_shift)))
    pred = BehindMotionPredictor(PredictorConfig(cone_base=3.0))
    horizons = (1.0, 2.0)
    errs = {"no_compensation": {h: [] for h in horizons}, "steady_frame": {h: [] for h in horizons},
            "static_camera": {h: [] for h in horizons}}
    for tid, t in tracks.items():
        frames = sorted(t)
        hist_raw, hist_comp, hist_static, times = [], [], [], []
        for fi in frames:
            if fi - 1 not in t and hist_raw:      # a gap: restart this track segment
                hist_raw, hist_comp, hist_static, times = [], [], [], []
            c = t[fi][0]
            c_img = c - offs[fi].round()          # where the person appears in the moving frame
            if hist_comp:
                hist_comp = list(warp_points(est_A[fi], np.array(hist_comp)))
            hist_raw.append(c_img)
            hist_comp.append(c_img)
            hist_static.append(c)
            times.append(fi / fps)
            if times[-1] - times[0] < 1.0:
                continue
            for h in horizons:
                fut = fi + int(round(h * fps))
                if fut not in t:
                    continue
                # truth: future world position, seen in *this* frame's coordinates
                truth_here = t[fut][0] - offs[fi].round()
                truth_static = t[fut][0]
                ft = h
                for key, hist in (("no_compensation", hist_raw), ("steady_frame", hist_comp),
                                  ("static_camera", hist_static)):
                    p = pred.predict(np.array(times), np.array(hist), horizon=ft, step=ft)
                    target = truth_static if key == "static_camera" else truth_here
                    errs[key][h].append(float(np.linalg.norm(p.fused[-1] - target)))
    moving = {k: {f"{h:.0f}s": round(float(np.mean(v[h])), 2) for h in horizons} for k, v in errs.items()}
    moving["samples"] = {f"{h:.0f}s": len(errs["steady_frame"][h]) for h in horizons}
    moving["camera_estimate_error_px_per_frame"] = round(float(np.mean(trans_err)), 3)
    moving["true_camera_motion_px_per_frame"] = round(float(np.mean(np.linalg.norm(np.diff(offs.round(), axis=0), axis=1))), 3)
    print("moving camera:", json.dumps(moving, indent=1))

    # demo frames of the moving camera for the paper
    with open(os.path.join(OUT, "video_results.json"), "w") as f:
        json.dump({"static_camera_pipeline": static, "moving_camera": moving,
                   "tracks_used": len(tracks), "video": "OpenCV samples/data/vtest.avi",
                   "frames": n, "fps": fps, "resolution": [meta["width"], meta["height"]]}, f, indent=2)
    with open(os.path.join(OUT, "vtest_result.json"), "w") as f:
        json.dump(res, f, separators=(",", ":"))
    print("saved to evaluation/results/")


if __name__ == "__main__":
    main()
