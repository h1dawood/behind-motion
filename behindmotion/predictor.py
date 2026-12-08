"""
Behind Motion - trajectory prediction core.

The predictor works on a short history of positions (pixels or metres) with
timestamps in seconds, and produces several competing futures ("hypotheses"):

    straight   constant velocity, fitted by weighted least squares
    turning    constant turn rate and speed (CTRV-style arc)
    slowing    exponential speed decay (anticipates stops)
    memory     follows the Motion Memory flow field learned from earlier movers

Each hypothesis is scored by back-testing it on the object's own recent past
(self back-test). The scores become probabilities, the futures are fused into
one prediction, and the spread plus the back-test error give an uncertainty
radius that grows with the horizon (the Confidence Cone).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

HYPOTHESES = ("straight", "turning", "slowing", "memory")


@dataclass
class PredictorConfig:
    window_s: float = 0.8          # history window used to fit motion
    max_turn_rate: float = 1.2     # rad/s clip for the turning hypothesis
    slow_tau: float = 1.2          # s, time constant of the slowing hypothesis
    memory_gain: float = 0.15      # how strongly Motion Memory bends the path
    backtest_lags: Sequence[float] = (0.8, 1.2)   # seconds predicted during back-test
    temperature: float = 2.0       # softmax temperature on back-test errors
    prior: Dict[str, float] = field(default_factory=lambda: {
        "straight": 0.45, "turning": 0.25, "slowing": 0.15, "memory": 0.20})
    cone_base: float = 0.0         # base uncertainty (same unit as positions)
    cone_growth: float = 1.0       # multiplier on the back-test error rate
    min_speed: float = 1e-6


@dataclass
class Prediction:
    times: np.ndarray                       # (K,) future times in seconds
    fused: np.ndarray                       # (K,2)
    hypotheses: Dict[str, np.ndarray]       # name -> (K,2)
    probs: Dict[str, float]
    radius: np.ndarray                      # (K,) uncertainty radius
    velocity: np.ndarray                    # (2,) current velocity estimate
    position: np.ndarray                    # (2,) denoised current position
    turn_rate: float
    accel: float                            # speed change per second
    intent: str


# --------------------------------------------------------------------------
# Motion fitting helpers
# --------------------------------------------------------------------------
def _window(times: np.ndarray, pts: np.ndarray, window_s: float):
    t_now = times[-1]
    m = times >= t_now - window_s - 1e-9
    if m.sum() < 2:
        m[-2:] = True
    return times[m], pts[m]


def fit_linear(times: np.ndarray, pts: np.ndarray, window_s: float):
    """Weighted least squares line through recent points.
    Returns (position_now, velocity)."""
    t, p = _window(times, pts, window_s)
    if len(t) < 2:
        return pts[-1].copy(), np.zeros(2)
    tau = t - t[-1]
    w = np.exp(tau / max(window_s, 1e-6))          # recent points count more
    W = w.sum()
    tm = (w * tau).sum() / W
    pm = (w[:, None] * p).sum(0) / W
    var = (w * (tau - tm) ** 2).sum()
    if var < 1e-12:
        return p[-1].copy(), np.zeros(2)
    v = (w[:, None] * (tau - tm)[:, None] * (p - pm)).sum(0) / var
    p0 = pm + v * (0 - tm)
    # keep the denoised position close to the latest observation
    p0 = 0.5 * p0 + 0.5 * p[-1]
    return p0, v


def fit_turn_and_accel(times: np.ndarray, pts: np.ndarray, window_s: float):
    """Estimate turn rate (rad/s) and speed change (unit/s^2) from the
    sequence of step velocities in the window."""
    t, p = _window(times, pts, window_s * 1.5)
    if len(t) < 3:
        return 0.0, 0.0
    dt = np.diff(t)
    dt[dt <= 0] = 1e-3
    vel = np.diff(p, axis=0) / dt[:, None]
    tc = 0.5 * (t[1:] + t[:-1])
    speed = np.linalg.norm(vel, axis=1)
    moving = speed > 1e-6
    omega = 0.0
    if moving.sum() >= 2:
        ang = np.unwrap(np.arctan2(vel[moving, 1], vel[moving, 0]))
        tt = tc[moving]
        if np.ptp(tt) > 1e-6:
            omega = float(np.polyfit(tt, ang, 1)[0])
    accel = float(np.polyfit(tc, speed, 1)[0]) if np.ptp(tc) > 1e-6 else 0.0
    return omega, accel


# --------------------------------------------------------------------------
# Hypothesis generators (all closed form, vectorised over future times)
# --------------------------------------------------------------------------
def roll_straight(p0, v, ft):
    return p0[None, :] + ft[:, None] * v[None, :]


def roll_turning(p0, v, omega, ft):
    s = np.linalg.norm(v)
    if s < 1e-9 or abs(omega) < 1e-4:
        return roll_straight(p0, v, ft)
    th = np.arctan2(v[1], v[0])
    x = p0[0] + s / omega * (np.sin(th + omega * ft) - np.sin(th))
    y = p0[1] - s / omega * (np.cos(th + omega * ft) - np.cos(th))
    return np.stack([x, y], 1)


def roll_slowing(p0, v, tau, ft):
    d = tau * (1.0 - np.exp(-ft / tau))
    return p0[None, :] + d[:, None] * v[None, :]


def roll_memory(p0, v, memory, ft, gain):
    if memory is None:
        return roll_straight(p0, v, ft)
    s = np.linalg.norm(v)
    out = np.zeros((len(ft), 2))
    p = p0.astype(float).copy()
    cur = v.astype(float).copy()
    prev_t = 0.0
    for i, t in enumerate(ft):
        dt = t - prev_t
        flow, conf = memory.query(p)
        if flow is not None and s > 1e-9:
            fn = np.linalg.norm(flow)
            if fn > 1e-9:
                target = flow / fn * s
                b = gain * conf
                cur = (1 - b) * cur + b * target
                n = np.linalg.norm(cur)
                if n > 1e-9:
                    cur = cur / n * s
        p = p + cur * dt
        out[i] = p
        prev_t = t
    return out


# --------------------------------------------------------------------------
# Predictor
# --------------------------------------------------------------------------
class BehindMotionPredictor:
    def __init__(self, config: Optional[PredictorConfig] = None):
        self.cfg = config or PredictorConfig()

    # one forward pass of every hypothesis from a history
    def _rollouts(self, times, pts, ft, memory):
        cfg = self.cfg
        p0, v = fit_linear(times, pts, cfg.window_s)
        omega, accel = fit_turn_and_accel(times, pts, cfg.window_s)
        omega = float(np.clip(omega, -cfg.max_turn_rate, cfg.max_turn_rate))
        outs = {
            "straight": roll_straight(p0, v, ft),
            "turning": roll_turning(p0, v, omega, ft),
            "slowing": roll_slowing(p0, v, cfg.slow_tau, ft),
        }
        if memory is not None and memory.ready():
            outs["memory"] = roll_memory(p0, v, memory, ft, cfg.memory_gain)
        return outs, p0, v, omega, accel

    def backtest(self, times, pts, memory=None):
        """Predict the recent past from older history; return mean error per
        hypothesis and the error rate per second."""
        errs: Dict[str, List[float]] = {}
        rate = []
        for lag in self.cfg.backtest_lags:
            cut = times <= times[-1] - lag + 1e-9
            if cut.sum() < 3:
                continue
            th, ph = times[cut], pts[cut]
            future_t = times[~cut] - th[-1]
            outs, *_ = self._rollouts(th, ph, future_t, memory)
            truth = pts[~cut]
            for k, traj in outs.items():
                e = float(np.linalg.norm(traj - truth, axis=1).mean())
                errs.setdefault(k, []).append(e)
            rate.append(float(np.linalg.norm(outs["straight"][-1] - truth[-1])) / max(lag, 1e-6))
        mean = {k: float(np.mean(v)) for k, v in errs.items()}
        return mean, (float(np.median(rate)) if rate else None)

    def predict(self, times: Sequence[float], pts: Sequence[Sequence[float]],
                horizon: float = 2.0, step: float = 0.2, memory=None,
                prior_probs: Optional[Dict[str, float]] = None) -> Prediction:
        times = np.asarray(times, float)
        pts = np.asarray(pts, float)
        ft = np.arange(step, horizon + 1e-9, step)
        outs, p0, v, omega, accel = self._rollouts(times, pts, ft, memory)

        # ---- probabilities from self back-test ---------------------------
        errs, rate = self.backtest(times, pts, memory)
        names = list(outs.keys())
        prior = np.array([self.cfg.prior.get(n, 0.1) for n in names])
        if errs and all(n in errs for n in names):
            e = np.array([errs[n] for n in names])
            scale = max(np.median(e), 1e-3 + 0.05 * np.linalg.norm(v)) * self.cfg.temperature
            logit = np.log(prior) - (e / scale) ** 2
            w = np.exp(logit - logit.max())
        else:
            w = prior.copy()
        if prior_probs:   # temporal smoothing supplied by the tracker
            pp = np.array([prior_probs.get(n, 1.0 / len(names)) for n in names])
            w = 0.6 * w / w.sum() + 0.4 * pp / pp.sum()
        w = w / w.sum()
        probs = {n: float(x) for n, x in zip(names, w)}

        stack = np.stack([outs[n] for n in names])            # (H,K,2)
        fused = (w[:, None, None] * stack).sum(0)

        # ---- Confidence Cone ------------------------------------------------
        spread = np.sqrt((w[:, None] * ((stack - fused[None]) ** 2).sum(-1)).sum(0))
        if rate is None:
            rate = 0.25 * np.linalg.norm(v) + 1e-3
        radius = np.sqrt(self.cfg.cone_base ** 2 + (self.cfg.cone_growth * rate * ft) ** 2 + spread ** 2)

        intent = describe_intent(v, omega, accel, probs, self.cfg.min_speed)
        return Prediction(ft, fused, outs, probs, radius, v, p0, omega, accel, intent)


def describe_intent(v, omega, accel, probs, min_speed=1e-6, still_speed=None):
    s = float(np.linalg.norm(v))
    if still_speed is not None and s < still_speed:
        return "Standing still"
    top = max(probs, key=probs.get)
    if top == "slowing" or (accel < -0.35 * max(s, min_speed)):
        return "Slowing down"
    turning = (top == "turning" and abs(omega) > 0.15) or (abs(omega) > 0.35 and probs.get("turning", 0) >= 0.25)
    if turning:
        # image coordinates (y down): positive omega = clockwise = right turn
        return "Turning right" if omega > 0 else "Turning left"
    if top == "memory":
        return "Following the crowd"
    return "Moving straight"


# --------------------------------------------------------------------------
# Motion Memory: a causal flow field learned from everything that moved
# --------------------------------------------------------------------------
class MotionMemory:
    """Grid of running mean velocities. Built online, so at any moment it only
    contains what was seen before (causal)."""

    def __init__(self, cell: float, min_count: int = 3, extent=None):
        self.cell = float(cell)
        self.min_count = min_count
        self.sum: Dict[tuple, np.ndarray] = {}
        self.cnt: Dict[tuple, int] = {}

    def _key(self, p):
        return (int(np.floor(p[0] / self.cell)), int(np.floor(p[1] / self.cell)))

    def add(self, p, v, owner=None):
        k = self._key(p)
        if k not in self.sum:
            self.sum[k] = np.zeros(2)
            self.cnt[k] = 0
        self.sum[k] += v
        self.cnt[k] += 1

    def ready(self):
        return len(self.cnt) > 0

    def query(self, p):
        """Bilinear-ish: average of the 3x3 neighbourhood, weighted by count."""
        kx, ky = self._key(p)
        acc = np.zeros(2)
        n = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                k = (kx + dx, ky + dy)
                c = self.cnt.get(k, 0)
                if c:
                    wgt = 1.0 if (dx == 0 and dy == 0) else 0.5
                    acc += wgt * self.sum[k]
                    n += wgt * c
        if n < self.min_count:
            return None, 0.0
        conf = float(min(1.0, n / (4.0 * self.min_count)))
        return acc / n, conf

    def grid(self):
        """Export as list of [cx, cy, vx, vy, count] for the heat map."""
        out = []
        for k, c in self.cnt.items():
            m = self.sum[k] / c
            out.append([(k[0] + 0.5) * self.cell, (k[1] + 0.5) * self.cell,
                        float(m[0]), float(m[1]), int(c)])
        return out
