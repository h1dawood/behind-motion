"""
Pick Behind Motion's settings on the ETH/UCY *validation* files only, so the
test scenes in data/ethucy stay untouched for reporting.
"""
import itertools, os, sys
import numpy as np
from collections import defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from behindmotion.predictor import BehindMotionPredictor, MotionMemory, PredictorConfig
from evaluation.eval_ethucy import windows, observations, OBS, PRED, DT

def load_files(folder):
    out = []
    for f in sorted(os.listdir(folder)):
        d = np.loadtxt(os.path.join(folder, f))
        per = defaultdict(dict)
        for fr, pid, x, y in d:
            per[int(pid)][int(fr)] = np.array([x, y])
        out.append(per)
    return out

def score(groups, cfg, cell, use_mem):
    model = BehindMotionPredictor(cfg); t_obs = np.arange(OBS) * DT; errs = []
    for per in groups:
        obs = observations(per); mem = MotionMemory(cell, 3); oi = 0
        for pid, f_end, seq in windows(per):
            while oi < len(obs) and obs[oi][0] <= f_end:
                mem.add(obs[oi][2], obs[oi][3]); oi += 1
            p = model.predict(t_obs, seq[:OBS], PRED * DT, DT, mem if use_mem else None)
            d = np.linalg.norm(p.fused - seq[OBS:], axis=1); errs.append((d.mean(), d[-1]))
    return np.mean(errs, 0)

if __name__ == "__main__":
    groups = load_files(os.path.join(ROOT, "data", "ethucy_val"))
    best = None
    for win, temp, slowp in itertools.product([0.8, 1.2, 2.0], [0.5, 1.0, 2.0], [0.05, 0.15]):
        prior = {"straight": 0.45, "turning": 0.25, "slowing": slowp, "memory": 0.2}
        cfg = PredictorConfig(window_s=win, temperature=temp, prior=prior)
        a = score(groups, cfg, 0.6, False)
        print(f"win={win} temp={temp} slow={slowp}: ADE {a[0]:.3f} FDE {a[1]:.3f}", flush=True)
        if best is None or a[0] < best[0][0]: best = (a, win, temp, slowp)
    print("BEST", best)
    a, win, temp, slowp = best
    for cell, gain in itertools.product([0.4, 0.8, 1.2], [0.15, 0.35, 0.6]):
        prior = {"straight": 0.45, "turning": 0.25, "slowing": slowp, "memory": 0.2}
        cfg = PredictorConfig(window_s=win, temperature=temp, prior=prior, memory_gain=gain)
        m = score(groups, cfg, cell, True)
        print(f"memory cell={cell} gain={gain}: ADE {m[0]:.3f} FDE {m[1]:.3f}", flush=True)
