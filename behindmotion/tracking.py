"""
Object tracking for Behind Motion.

Two modes:
  * SelectedTracker - the user draws a box around anything; OpenCV CSRT
    (or KCF / MIL as fallback) follows it.
  * AutoTracker     - finds every moving object with background
    subtraction (MOG2) and links detections over time.

Also holds Steady Frame: camera ego-motion estimation, so a panning or
shaking camera does not look like the object is moving.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# --------------------------------------------------------------------------
# Single-object trackers
# --------------------------------------------------------------------------
def make_cv_tracker():
    """CSRT is the most accurate; fall back so the demo runs on any build."""
    for name in ("TrackerCSRT_create", "TrackerKCF_create", "TrackerMIL_create"):
        fn = getattr(cv2, name, None)
        if fn is None and hasattr(cv2, "legacy"):
            fn = getattr(cv2.legacy, name, None)
        if fn is not None:
            try:
                return fn(), name.replace("Tracker", "").replace("_create", "")
            except Exception:  # pragma: no cover - broken builds
                continue
    raise RuntimeError("No OpenCV tracker available. Install opencv-contrib-python.")


class SelectedTracker:
    def __init__(self, track_id: int, frame: np.ndarray, box: Tuple[float, float, float, float]):
        self.id = track_id
        self.tracker, self.kind = make_cv_tracker()
        x, y, w, h = [int(round(v)) for v in box]
        self.tracker.init(frame, (x, y, max(w, 4), max(h, 4)))
        self.box = np.array([x, y, w, h], float)
        self.lost = 0

    def update(self, frame) -> Optional[np.ndarray]:
        ok, b = self.tracker.update(frame)
        if not ok:
            self.lost += 1
            return None
        self.lost = 0
        self.box = np.array(b, float)
        return self.box


class GuardedTracker:
    """SelectedTracker plus Occlusion Coasting.

    * Identity guard: the box must stay consistent with where the object was
      heading 0.5 s ago. A sudden mismatch usually means the tracker jumped to
      another object at a crossing.
    * Coasting: while the object is hidden or the box is not trusted, its
      position is carried forward along the last good velocity.
    * Re-acquisition: every coasting frame, the stored appearance template is
      searched around the coasted position; a confident match restarts the
      tracker there.
    """

    def __init__(self, track_id, frame, box, fps, max_coast_s=2.5):
        self.id = track_id
        self.fps = fps
        self.base = SelectedTracker(track_id, frame, box)
        self.kind = self.base.kind
        self.box = np.array(box, float)
        self.state = "ok"
        self.hist: List[Tuple[int, np.ndarray]] = []
        self.coast_n = 0
        self.max_coast = int(max_coast_s * fps)
        self.anchor = None
        self.v = np.zeros(2)
        self.template = None
        self.hist_hs = None
        self.tmpl_frame = -10 ** 9
        self.last_reacq = -10 ** 9
        self.frame_size = frame.shape[1], frame.shape[0]
        self._save_template(frame, 0)

    @staticmethod
    def centre(b):
        return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])

    def _save_template(self, frame, fi):
        x, y, w, h = [int(round(v)) for v in self.box]
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x1 - x0 >= 6 and y1 - y0 >= 6 and (x1 - x0) * (y1 - y0) >= 0.6 * w * h:
            crop = frame[y0:y1, x0:x1]
            self.template = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            self.hist_hs = self._hs_hist(crop)
            self.tmpl_frame = fi

    @staticmethod
    def _hs_hist(crop):
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        return cv2.normalize(h, h).flatten()

    def _velocity(self, fi, span_s=0.6):
        """Velocity over the span_s seconds that end at frame fi."""
        pts = [h for h in self.hist if fi - span_s * self.fps - 1e-9 <= h[0] <= fi]
        if len(pts) < 2:
            return np.zeros(2)
        dt = (pts[-1][0] - pts[0][0]) / self.fps
        return (pts[-1][1] - pts[0][1]) / dt if dt > 0 else np.zeros(2)

    def warp(self, A):
        self.hist = [(f, warp_points(A, p[None])[0]) for f, p in self.hist]
        if self.anchor is not None:
            self.anchor = (self.anchor[0], warp_points(A, self.anchor[1][None])[0])
        c = warp_points(A, self.centre(self.box)[None])[0]
        self.box[:2] = c - self.box[2:] / 2

    def drift(self, fi, c):
        """Distance between the observed centre and where the object should
        be if it had kept its velocity from 0.5 s ago."""
        lag = int(round(0.5 * self.fps))
        past = [h for h in self.hist if h[0] <= fi - lag]
        if len(past) < 2:
            return 0.0
        f0, p0 = past[-1]
        older = [h for h in past if h[0] <= f0 - lag]
        if not older:
            return 0.0
        f1, p1 = older[-1]
        v0 = (p0 - p1) / ((f0 - f1) / self.fps)
        exp = p0 + v0 * (fi - f0) / self.fps
        return float(np.linalg.norm(c - exp))

    def gate(self):
        return max(0.75 * self.box[2], 14.0)

    def start_coast(self, fi):
        self.state = "coast"
        # a quick relapse right after re-acquisition keeps counting the old coast
        if fi - self.last_reacq > self.fps:
            self.coast_n = 0
        lag = int(round(0.5 * self.fps))
        trusted = [h for h in self.hist if h[0] <= fi - lag]
        if not trusted:
            trusted = self.hist[:1] if self.hist else [(fi, self.centre(self.box))]
        # the recent (untrusted) part of the history is dropped
        self.hist = trusted
        self.anchor = trusted[-1]
        self.v = self._velocity(self.anchor[0])

    def coast_position(self, fi):
        f0, p0 = self.anchor
        t = (fi - f0) / self.fps
        return p0 + self.v * t

    def try_reacquire(self, frame, fi, others):
        if self.template is None:
            return False
        c = self.coast_position(fi)
        th, tw = self.template.shape
        r = int(max(tw, th) * 1.2 + np.linalg.norm(self.v) * 0.4)
        H, W = frame.shape[:2]
        x0, y0 = int(max(0, c[0] - tw / 2 - r)), int(max(0, c[1] - th / 2 - r))
        x1, y1 = int(min(W, c[0] + tw / 2 + r)), int(min(H, c[1] + th / 2 + r))
        if x1 - x0 <= tw or y1 - y0 <= th:
            return False
        gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < 0.45:
            return False
        box = np.array([x0 + loc[0], y0 + loc[1], tw, th], float)
        bx, by = int(box[0]), int(box[1])
        cand = frame[by:by + th, bx:bx + tw]
        colour = cv2.compareHist(self.hist_hs, self._hs_hist(cand), cv2.HISTCMP_CORREL) if cand.size else 0
        if not (score >= 0.7 or (score >= 0.45 and colour >= 0.6)):
            return False
        if any(_iou(box, o) > 0.35 for o in others):
            return False
        if np.linalg.norm(self.centre(box) - c) > r:
            return False
        self.base = SelectedTracker(self.id, frame, box)
        self.box = box
        self.state = "ok"
        self.last_reacq = fi
        self.hist.append((fi, self.centre(box)))
        return True

    def update(self, frame, fi, others):
        """others: boxes of the other trusted tracks this frame."""
        if self.state == "ok":
            b = self.base.update(frame)
            if b is None:
                self.start_coast(fi)
            else:
                c = self.centre(b)
                W, H = self.frame_size
                if c[0] < 2 or c[1] < 2 or c[0] > W - 2 or c[1] > H - 2:
                    self.state = "lost"
                    return None, "lost"
                grace = fi - self.last_reacq < self.fps   # history has a gap right after re-acquisition
                bad = (not grace) and self.drift(fi, c) > self.gate()
                if bad:
                    self.start_coast(fi)
                else:
                    self.box = b.copy()
                    self.hist.append((fi, c))
                    self.hist = self.hist[-int(4 * self.fps):]
                    crowded = any(_iou(b, o) > 0.1 for o in others)
                    if not crowded and fi - self.tmpl_frame >= 0.5 * self.fps:
                        self._save_template(frame, fi)
                    return self.box, "ok"
        # coasting
        self.coast_n += 1
        if self.try_reacquire(frame, fi, others):
            return self.box, "ok"
        c = self.coast_position(fi)
        W, H = self.frame_size
        outside = c[0] < -0.25 * self.box[2] or c[1] < -0.25 * self.box[3] or c[0] > W + 0.25 * self.box[2] or c[1] > H + 0.25 * self.box[3]
        if self.coast_n > self.max_coast or outside:
            self.state = "lost"
            return None, "lost"
        self.box = np.concatenate([c - self.box[2:] / 2, self.box[2:]])
        return self.box, "coast"


# --------------------------------------------------------------------------
# Automatic multi-object tracker
# --------------------------------------------------------------------------
def _iou(a, b):
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


class AutoTracker:
    """Background subtraction + greedy IoU / distance association."""

    def __init__(self, width: int, height: int, min_area_frac: float = 0.0012,
                 max_missing: int = 8):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=400, varThreshold=28, detectShadows=True)
        self.min_area = min_area_frac * width * height
        self.max_missing = max_missing
        self.diag = float(np.hypot(width, height))
        self.tracks: Dict[int, dict] = {}
        self.next_id = 1
        self.frame_idx = 0
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def detect(self, frame) -> List[np.ndarray]:
        fg = self.bg.apply(frame)
        fg = (fg > 200).astype(np.uint8) * 255           # drop shadows (127)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close)
        fg = cv2.dilate(fg, self.k_open, iterations=2)
        n, _, stats, _ = cv2.connectedComponentsWithStats(fg)
        boxes = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area >= self.min_area:
                boxes.append(np.array([x, y, w, h], float))
        return boxes

    def update(self, frame) -> Dict[int, np.ndarray]:
        self.frame_idx += 1
        dets = self.detect(frame)
        if self.frame_idx < 25:          # let the background model settle
            return {}
        ids = list(self.tracks)
        pairs = []
        for ti in ids:
            tb = self.tracks[ti]["box"]
            tc = tb[:2] + tb[2:] / 2
            for di, db in enumerate(dets):
                dc = db[:2] + db[2:] / 2
                iou = _iou(tb, db)
                dist = np.linalg.norm(tc - dc) / (0.5 * np.hypot(*tb[2:]) + 1e-6)
                if iou > 0.05 or dist < 1.2:
                    pairs.append((iou - 0.1 * dist, ti, di))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            old = self.tracks[ti]["box"]
            new = dets[di]
            # smooth size changes, follow the centre closely
            c = new[:2] + new[2:] / 2
            wh = 0.7 * old[2:] + 0.3 * new[2:]
            self.tracks[ti]["box"] = np.concatenate([c - wh / 2, wh])
            self.tracks[ti]["missing"] = 0
            self.tracks[ti]["hits"] += 1
        for ti in ids:
            if ti not in used_t:
                self.tracks[ti]["missing"] += 1
                if self.tracks[ti]["missing"] > self.max_missing:
                    del self.tracks[ti]
        for di, db in enumerate(dets):
            if di not in used_d:
                self.tracks[self.next_id] = {"box": db, "missing": 0, "hits": 1}
                self.next_id += 1
        # report confirmed, currently visible tracks
        return {ti: t["box"] for ti, t in self.tracks.items() if t["hits"] >= 4 and t["missing"] == 0}


# --------------------------------------------------------------------------
# Steady Frame: camera motion compensation
# --------------------------------------------------------------------------
class SteadyFrame:
    """Estimates the 2D similarity transform that maps the previous frame onto
    the current one, from background feature points (objects masked out)."""

    def __init__(self):
        self.prev_gray = None

    def step(self, frame, boxes: List[np.ndarray]) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        A = np.eye(3)
        if self.prev_gray is not None:
            mask = np.full(gray.shape, 255, np.uint8)
            for b in boxes:
                x, y, w, h = [int(v) for v in b]
                mask[max(0, y):y + h, max(0, x):x + w] = 0
            pts = cv2.goodFeaturesToTrack(self.prev_gray, 300, 0.01, 12, mask=mask)
            if pts is not None and len(pts) >= 12:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, pts, None)
                good = st.reshape(-1) == 1
                if good.sum() >= 10:
                    M, inl = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC,
                                                         ransacReprojThreshold=2.0)
                    if M is not None:
                        shift = np.hypot(M[0, 2], M[1, 2])
                        rot = abs(np.arctan2(M[1, 0], M[0, 0]))
                        # ignore sub-pixel jitter so a still camera stays still
                        if shift > 0.35 or rot > 0.002:
                            A = np.vstack([M, [0, 0, 1]])
        self.prev_gray = gray
        return A


def warp_points(A: np.ndarray, pts: np.ndarray) -> np.ndarray:
    if pts.size == 0:
        return pts
    h = np.hstack([pts, np.ones((len(pts), 1))])
    return (h @ A.T)[:, :2]
