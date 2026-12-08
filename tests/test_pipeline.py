import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from behindmotion.pipeline import AnalysisOptions, analyze, extract_frames  # noqa: E402


def _make_video(path, n=60, fps=20):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
    for i in range(n):
        img = np.full((240, 320, 3), 90, np.uint8)
        cv2.putText(img, "BG", (10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        x = 20 + 4 * i
        cv2.rectangle(img, (x, 100), (x + 24, 140), (30, 200, 240), -1)
        vw.write(img)
    vw.release()


def test_select_mode_predicts_rightward_motion():
    with tempfile.TemporaryDirectory() as d:
        vid = os.path.join(d, "v.avi")
        _make_video(vid)
        frames = os.path.join(d, "f")
        meta = extract_frames(vid, frames)
        assert meta["frames"] == 60
        res = analyze(frames, meta, AnalysisOptions(mode="select", selections=[{"frame": 0, "box": [18, 98, 28, 44]}]))
        late = [o for o in res["frames"][45]["objects"] if "fused" in o]
        assert late, "object should be tracked and predicted"
        o = late[0]
        assert o["fused"][-1][0] > o["c"][0] + 50          # predicted to keep moving right
        assert abs(o["heading"]) < 20
