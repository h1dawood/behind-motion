import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from behindmotion.predictor import BehindMotionPredictor, MotionMemory  # noqa: E402

T = np.arange(0, 3.2, 0.1)


def test_straight_line_is_predicted_straight():
    pts = np.stack([T * 2.0, T * 0.5], 1)
    p = BehindMotionPredictor().predict(T, pts, horizon=2.0, step=0.5)
    expected = pts[-1] + np.array([2.0, 0.5]) * 2.0
    assert np.linalg.norm(p.fused[-1] - expected) < 0.15
    assert p.probs["straight"] > 0.3
    assert p.intent == "Moving straight"


def test_turning_object_prefers_turning():
    w = 0.8
    # angle grows with time; with image y pointing down that is a clockwise, right-hand turn
    pts = np.stack([np.cos(w * T) * 3, np.sin(w * T) * 3], 1)
    model = BehindMotionPredictor()
    p = model.predict(T, pts, horizon=1.0, step=0.5)
    assert p.turn_rate > 0.4
    assert p.intent == "Turning right"


def test_probabilities_sum_to_one_and_cone_grows():
    rng = np.random.default_rng(0)
    pts = np.stack([T, np.zeros_like(T)], 1) + rng.normal(0, 0.02, (len(T), 2))
    p = BehindMotionPredictor().predict(T, pts, horizon=3.0, step=0.5)
    assert abs(sum(p.probs.values()) - 1) < 1e-9
    assert np.all(np.diff(p.radius) >= -1e-9)


def test_motion_memory_is_used_when_ready():
    mem = MotionMemory(cell=1.0, min_count=2)
    for x in np.arange(0, 10, 0.5):
        mem.add(np.array([x, 0.0]), np.array([0.0, 1.0]))
    flow, conf = mem.query(np.array([3.0, 0.2]))
    assert flow is not None and flow[1] > 0.9 and conf > 0
    pts = np.stack([T, np.zeros_like(T)], 1)
    p = BehindMotionPredictor().predict(T, pts, horizon=2.0, step=0.5, memory=mem)
    assert "memory" in p.hypotheses
    assert p.hypotheses["memory"][-1][1] > p.hypotheses["straight"][-1][1]
