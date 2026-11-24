import math

import pytest

from gesture_control.geometry import angle_at, clamp01, dist, hand_size, palm_center


def test_clamp01():
    assert clamp01(-0.5) == 0.0
    assert clamp01(0.3) == 0.3
    assert clamp01(1.7) == 1.0


def test_dist():
    assert dist((0, 0), (3, 4)) == 5.0


@pytest.mark.parametrize("c, expected", [((1, 0), 180.0), ((0, 1), 90.0), ((-1, 0), 0.0)])
def test_angle_at(c, expected):
    # sommet en (0,0), premier segment vers (-1,0)
    assert angle_at((-1, 0), (0, 0), c) == pytest.approx(expected, abs=1e-9)


def test_angle_at_degenerate_segment_returns_none():
    assert angle_at((0, 0), (0, 0), (1, 1)) is None


def test_hand_size_never_zero():
    pts = [(5.0, 5.0)] * 21
    assert hand_size(pts) > 0


def test_palm_center_is_mean_of_knuckles():
    pts = [(0.0, 0.0)] * 21
    for i, p in zip((5, 9, 13, 17), ((0, 0), (2, 0), (2, 2), (0, 2))):
        pts[i] = p
    assert palm_center(pts) == (1.0, 1.0)
    assert math.isfinite(sum(palm_center(pts)))
