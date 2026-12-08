"""
Evaluate Behind Motion on the ETH/UCY pedestrian benchmark.

Protocol (standard in the literature): observe 8 positions (3.2 s) and predict
the next 12 positions (4.8 s) at 2.5 Hz. Metrics are ADE and FDE in metres.
Motion Memory is built causally: when predicting from frame F it only knows
velocities observed at frames <= F.

Usage:
    python evaluation/eval_ethucy.py            # prints tables, writes JSON/CSV
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from behindmotion.predictor import (BehindMotionPredictor, MotionMemory,  # noqa: E402
                                    PredictorConfig)

SCENES = ["eth", "hotel", "univ", "zara1", "zara2"]
OBS, PRED, DT = 8, 12, 0.4


def load_scene(scene):
    folder = os.path.join(ROOT, "data", "ethucy", scene)
    files = sorted(os.listdir(folder))
    tracks = []      # list of dict frame->pos, one dict per file
    for f in files:
        d = np.loadtxt(os.path.join(folder, f))
        per = defaultdict(dict)
        for fr, pid, x, y in d:
            per[int(pid)][int(fr)] = np.array([x, y])
        tracks.append(per)
    return tracks


def windows(per):
    """All 20-step windows for every pedestrian (frame step = 10)."""
    out = []
    for pid, fr2p in per.items():
        frames = sorted(fr2p)
        fs = set(frames)
        for f0 in frames:
            seq = [f0 + 10 * i for i in range(OBS + PRED)]
            if all(s in fs for s in seq):
                out.append((pid, seq[OBS - 1], np.stack([fr2p[s] for s in seq])))
    out.sort(key=lambda w: w[1])
    return out


def observations(per):
    """(frame, pid, pos, vel) for every consecutive pair, sorted by frame."""
    obs = []
    for pid, fr2p in per.items():
        for f in sorted(fr2p):
            if f - 10 in fr2p:
                v = (fr2p[f] - fr2p[f - 10]) / DT
                obs.append((f, pid, fr2p[f], v))
    obs.sort(key=lambda o: o[0])
    return obs


def ade_fde(pred, gt):
    d = np.linalg.norm(pred - gt, axis=1)
    return d.mean(), d[-1]


def run(cell=0.4, gain=0.15, verbose=True):
    t_obs = np.arange(OBS) * DT
    cfg = PredictorConfig(memory_gain=gain, cone_growth=1.0)
    model = BehindMotionPredictor(cfg)
    methods = ["CV (last step)", "Straight (WLS)", "Turning", "Slowing",
               "Behind Motion (fusion)", "Behind Motion + Memory", "Oracle best hypothesis"]
    res = {m: {} for m in methods}
    coverage = {}
    timing = []
    counts = {}
    per_step = {}
    for scene in SCENES:
        acc = {m: [] for m in methods}
        cov = []
        steps_cv, steps_bm = [], []
        for per in load_scene(scene):
            obs = observations(per)
            mem = MotionMemory(cell=cell, min_count=3)
            oi = 0
            for pid, f_end, seq in windows(per):
                while oi < len(obs) and obs[oi][0] <= f_end:
                    mem.add(obs[oi][2], obs[oi][3])
                    oi += 1
                hist, gt = seq[:OBS], seq[OBS:]
                v_last = (hist[-1] - hist[-2]) / DT
                cvl = hist[-1] + np.arange(1, PRED + 1)[:, None] * DT * v_last
                acc["CV (last step)"].append(ade_fde(cvl, gt))
                t0 = time.perf_counter()
                p_nm = model.predict(t_obs, hist, horizon=PRED * DT, step=DT, memory=None)
                p_m = model.predict(t_obs, hist, horizon=PRED * DT, step=DT, memory=mem)
                timing.append((time.perf_counter() - t0) / 2)
                acc["Straight (WLS)"].append(ade_fde(p_nm.hypotheses["straight"], gt))
                acc["Turning"].append(ade_fde(p_nm.hypotheses["turning"], gt))
                acc["Slowing"].append(ade_fde(p_nm.hypotheses["slowing"], gt))
                acc["Behind Motion (fusion)"].append(ade_fde(p_nm.fused, gt))
                acc["Behind Motion + Memory"].append(ade_fde(p_m.fused, gt))
                best = min((ade_fde(h, gt) for h in p_m.hypotheses.values()), key=lambda x: x[0])
                acc["Oracle best hypothesis"].append(best)
                d = np.linalg.norm(p_m.fused - gt, axis=1)
                cov.append(d <= p_m.radius)
                steps_bm.append(d)
                steps_cv.append(np.linalg.norm(cvl - gt, axis=1))
        counts[scene] = len(acc[methods[0]])
        for m in methods:
            a = np.array(acc[m])
            res[m][scene] = (float(a[:, 0].mean()), float(a[:, 1].mean()))
        coverage[scene] = np.array(cov).mean(0).tolist()
        per_step.setdefault("cv", []).append(np.mean(steps_cv, 0))
        per_step.setdefault("bm", []).append(np.mean(steps_bm, 0))
    for m in methods:
        res[m]["avg"] = (float(np.mean([res[m][s][0] for s in SCENES])),
                         float(np.mean([res[m][s][1] for s in SCENES])))
    allcov = np.mean([coverage[s] for s in SCENES], axis=0)
    out = {"results": res, "counts": counts, "coverage_per_step": allcov.tolist(),
           "mean_ms_per_prediction": 1000 * float(np.mean(timing)),
           "error_per_step_m": {k: np.mean(v, 0).tolist() for k, v in per_step.items()},
           "config": {"cell_m": cell, "memory_gain": gain, "obs": OBS, "pred": PRED, "dt": DT}}
    if verbose:
        print(f"{'method':28s}" + "".join(f"{s:>13s}" for s in SCENES + ['avg']))
        for m in methods:
            print(f"{m:28s}" + "".join(f"{res[m][s][0]:6.3f}/{res[m][s][1]:5.2f}" .rjust(13) for s in SCENES + ['avg']))
        print("windows:", counts)
        print("cone coverage by step:", np.round(allcov, 2))
        print("ms per prediction:", out["mean_ms_per_prediction"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=float, default=0.4)
    ap.add_argument("--gain", type=float, default=0.15)
    a = ap.parse_args()
    out = run(a.cell, a.gain)
    dst = os.path.join(ROOT, "evaluation", "results")
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "ethucy_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(dst, "ethucy_results.csv"), "w") as f:
        f.write("method," + ",".join(f"{s}_ade,{s}_fde" for s in SCENES + ["avg"]) + "\n")
        for m, r in out["results"].items():
            f.write(m + "," + ",".join(f"{r[s][0]:.4f},{r[s][1]:.4f}" for s in SCENES + ["avg"]) + "\n")
    print("saved to evaluation/results/")
