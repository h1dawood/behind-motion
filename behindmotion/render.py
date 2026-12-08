"""Draw Behind Motion overlays with OpenCV (used for video export and figures)."""
from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np

from .pipeline import read_frame

# brand colours (BGR)
BLUE = (255, 122, 0)        # #007AFF
INDIGO = (214, 86, 88)      # #5856D6
TEAL = (199, 199, 48)       # #30C7C7 approx
ORANGE = (10, 159, 255)     # #FF9F0A
PINK = (85, 55, 255)        # #FF3755
WHITE = (255, 255, 255)
HYP_COLORS = {"straight": BLUE, "turning": INDIGO, "slowing": ORANGE, "memory": TEAL}


def _poly(img, pts, color, thick=2):
    pts = np.asarray(pts, float)
    if len(pts) >= 2:
        cv2.polylines(img, [np.round(pts).astype(np.int32)], False, color, thick, cv2.LINE_AA)


def draw(frame, fdata, layers=None, horizon: Optional[float] = None, step=0.2, focus=None):
    layers = layers or {"trail": True, "fan": True, "cone": True, "fused": True, "ghost": True,
                        "labels": True}
    img = frame.copy()
    overlay = img.copy()
    k = None if horizon is None else max(1, int(round(horizon / step)))
    for o in (fdata or {}).get("objects", []):
        if focus is not None and o["id"] != focus:
            continue
        c = np.array(o["c"])
        x, y, w, h = o["box"]
        if layers.get("cone") and "fused" in o and not o.get("still"):
            fused = np.array(o["fused"])[:k]
            rad = np.array(o["radius"])[:k]
            path = np.vstack([c, fused])
            left, right = [], []
            for i in range(len(fused)):
                a = path[i + 1] - path[i]
                n = np.array([-a[1], a[0]])
                n = n / (np.linalg.norm(n) + 1e-9)
                left.append(fused[i] + n * rad[i])
                right.append(fused[i] - n * rad[i])
            poly = np.vstack([c, left, right[::-1]])
            cv2.fillPoly(overlay, [np.round(poly).astype(np.int32)], BLUE, cv2.LINE_AA)
        if layers.get("trail") and o.get("trail"):
            _poly(img, o["trail"], WHITE, 2)
        if layers.get("fan") and "hyps" in o and not o.get("still"):
            for name, pts in o["hyps"].items():
                p = o["probs"].get(name, 0)
                col = HYP_COLORS.get(name, WHITE)
                _poly(img, np.vstack([c, np.array(pts)[:k]]), col, 1 + int(p > 0.3))
        if layers.get("fused") and "fused" in o and not o.get("still"):
            pts = np.vstack([c, np.array(o["fused"])[:k]])
            _poly(img, pts, BLUE, 3)
            tip = pts[-1]
            d = pts[-1] - pts[-2]
            if np.linalg.norm(d) > 1e-3:
                cv2.arrowedLine(img, tuple(np.round(pts[-2]).astype(int)), tuple(np.round(tip).astype(int)),
                                BLUE, 3, cv2.LINE_AA, tipLength=0.9)
        if layers.get("ghost") and "fused" in o and not o.get("still"):
            g = np.array(o["fused"])[:k][-1]
            gx, gy = int(g[0] - w / 2), int(g[1] - h / 2)
            cv2.rectangle(overlay, (gx, gy), (gx + int(w), gy + int(h)), WHITE, 2, cv2.LINE_AA)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), ORANGE if o.get("coast") else WHITE,
                      2 if o.get("coast") else 1, cv2.LINE_AA)
        if layers.get("labels"):
            label = f"#{o['id']} {o.get('intent', 'tracking')}"
            cv2.putText(img, label, (int(x), int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, label, (int(x), int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.28, img, 0.72, 0)


def export_video(frames_dir, result, out_path, horizon=2.0, layers=None, progress=None):
    meta = result["meta"]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(out_path, fourcc, meta["fps"], (meta["width"], meta["height"]))
    n = meta["frames"]
    for i in range(n):
        fr = read_frame(frames_dir, i)
        if fr is None:
            break
        vw.write(draw(fr, result["frames"][i], layers, horizon, result["options"]["step"]))
        if progress and i % 10 == 0:
            progress(i / n)
    vw.release()
    return out_path
