"""
Command-line use, no browser needed.

    python -m behindmotion.cli data/samples/vtest.avi --out result.mp4
    python -m behindmotion.cli my_video.mp4 --select 120,80,60,140 --out walk.mp4
"""
import argparse
import json
import os
import tempfile

from .pipeline import AnalysisOptions, analyze, extract_frames
from .render import export_video


def main():
    ap = argparse.ArgumentParser(description="Predict where moving objects are going.")
    ap.add_argument("video")
    ap.add_argument("--out", default="behind_motion_output.mp4")
    ap.add_argument("--json", help="also save the per-frame predictions as JSON")
    ap.add_argument("--select", action="append", default=[],
                    help="x,y,w,h box on the first frame (repeat for more objects)")
    ap.add_argument("--horizon", type=float, default=2.0, help="seconds to draw ahead")
    ap.add_argument("--no-steady", action="store_true", help="turn off camera motion compensation")
    a = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        print("Reading frames ...")
        meta = extract_frames(a.video, tmp)
        sels = [{"frame": 0, "box": [float(v) for v in s.split(",")]} for s in a.select]
        opts = AnalysisOptions(mode="select" if sels else "auto", selections=sels,
                               horizon=max(4.0, a.horizon), steady_frame=not a.no_steady)
        print(f"Analysing {meta['frames']} frames ({'selected objects' if sels else 'all moving objects'}) ...")
        res = analyze(tmp, meta, opts, progress=lambda p: print(f"\r  {p*100:5.1f}%", end=""))
        print()
        export_video(tmp, res, a.out, horizon=a.horizon)
        if a.json:
            with open(a.json, "w") as f:
                json.dump(res, f)
    print(json.dumps(res["summary"], indent=2))
    print("Saved", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
