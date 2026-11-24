"""Mouvement du curseur entre deux mesures du thread de vision."""

import pytest

from gesture_control.app import CursorFollower

HZ = 240.0


def run(f, t0, seconds, target, vel=(0.0, 0.0)):
    t, x, y = t0, None, None
    for _ in range(int(seconds * HZ)):
        t += 1.0 / HZ
        x, y = f.update(t, target, vel)
    return t, x, y


def test_converges_to_a_still_target():
    f = CursorFollower(0, 0, 0.0)
    _, x, y = run(f, 0.0, 1.0, (500.0, 300.0))
    assert x == pytest.approx(500.0, abs=0.5) and y == pytest.approx(300.0, abs=0.5)


def test_motion_is_continuous_not_jumpy():
    """Une cible qui saute de 400 px : le curseur y va sans téléporter."""
    f = CursorFollower(0, 0, 0.0)
    t, prev = 0.0, 0.0
    biggest = 0.0
    for _ in range(int(0.5 * HZ)):
        t += 1.0 / HZ
        x, _ = f.update(t, (400.0, 0.0), (0.0, 0.0))
        biggest = max(biggest, x - prev)
        prev = x
    assert biggest < 30.0            # pas de saut de plus de 30 px en 1/240 s


def test_extrapolation_dies_out_when_hand_stops():
    """La vitesse extrapole entre deux mesures, puis s'éteint : pas de dérive."""
    f = CursorFollower(0, 0, 0.0)
    _, x, _ = run(f, 0.0, 2.0, (100.0, 0.0), vel=(800.0, 0.0))
    assert x == pytest.approx(100.0, abs=1.0)


def test_no_target_keeps_cursor_still():
    f = CursorFollower(250, 250, 0.0)
    _, x, y = run(f, 0.0, 0.5, None)
    assert (x, y) == (250.0, 250.0)
