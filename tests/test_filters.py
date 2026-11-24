import pytest

from gesture_control.filters import OneEuroFilter


def test_first_value_passes_through():
    f = OneEuroFilter(0.8, 0.012)
    assert f(100.0, 0.0) == (100.0, 0.0)


def test_constant_signal_stays_constant():
    f = OneEuroFilter(0.8, 0.012)
    for i in range(50):
        x, v = f(42.0, i * 0.033)
    assert x == pytest.approx(42.0) and v == pytest.approx(0.0)


def test_jitter_is_attenuated():
    f = OneEuroFilter(0.8, 0.012)
    out = [f(100.0 + (3.0 if i % 2 else -3.0), i * 0.033)[0] for i in range(60)]
    assert max(out[30:]) - min(out[30:]) < 6.0 * 0.5   # tremblement au moins divisé par 2


def test_fast_motion_is_followed():
    f = OneEuroFilter(0.8, 0.012)
    x = 0.0
    for i in range(30):
        x, _ = f(i * 40.0, i * 0.033)      # déplacement rapide
    assert x > 0.6 * 29 * 40.0
