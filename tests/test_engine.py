"""Sémantique du mini-langage : armement, clics, pause, remappage, scroll."""

import pytest

from gesture_control import config
from gesture_control.engine import GestureEngine

DT = 0.033  # ~30 fps


def run(engine, gesture, seconds, t0, conf=0.9, y=240.0, dy=0.0):
    """Tient un geste pendant ``seconds``. Renvoie (événements, instant final)."""
    events, t = [], t0
    n = max(1, int(round(seconds / DT)))
    for i in range(n):
        t += DT
        ev, _ = engine.update(gesture, conf, y + dy * i, t)
        if ev is not None:
            events.append(ev)
    return events, t


def test_open_hand_clicks_once_per_entry():
    e = GestureEngine()
    events, t = run(e, "OPEN", 2.0, 0.0)
    assert events == ["click"]          # tenir la main ouverte ne spamme pas
    _, t = run(e, "POINT", 0.2, t)      # changer de geste...
    events, _ = run(e, "OPEN", 1.0, t)
    assert events == ["click"]          # ...permet un nouveau clic


def test_click_needs_hold_time():
    e = GestureEngine()
    events, _ = run(e, "OPEN", config.HOLD_TIME * 0.5, 0.0)
    assert events == []


@pytest.mark.parametrize("gesture, action", [("TWO", "double"), ("THUMB", "right")])
def test_other_clicks(gesture, action):
    events, _ = run(GestureEngine(), gesture, 1.0, 0.0)
    assert events == [action]


def test_zoom_requires_arming_by_index():
    e = GestureEngine()
    events, t = run(e, "PINCH", 1.0, 0.0)
    assert events == []                 # pince sans armement : rien (anti-zoom accidentel)
    _, t = run(e, "POINT", 0.3, t)      # « index seul » arme
    assert e.armed
    events, _ = run(e, "PINCH", 1.0, t)
    assert "zoom+" in events and set(events) == {"zoom+"}
    assert not e.armed                  # l'armement est consommé


def test_zoom_out_with_f():
    e = GestureEngine()
    _, t = run(e, "POINT", 0.3, 0.0)
    events, _ = run(e, "F", 1.0, t)
    assert set(events) == {"zoom-"}


def test_scroll_follows_hand_movement():
    e = GestureEngine()
    _, t = run(e, "POINT", 0.3, 0.0)
    events, _ = run(e, "THREE", 1.5, t, dy=-8.0)      # main qui monte
    steps = sum(ev[1] for ev in events if isinstance(ev, tuple))
    assert steps > 0


def test_scroll_invert():
    config.SCROLL_INVERT = True
    e = GestureEngine()
    _, t = run(e, "POINT", 0.3, 0.0)
    events, _ = run(e, "THREE", 1.5, t, dy=-8.0)
    assert sum(ev[1] for ev in events if isinstance(ev, tuple)) < 0


def test_scroll_rate_is_limited():
    e = GestureEngine()
    _, t = run(e, "POINT", 0.3, 0.0)
    events, _ = run(e, "THREE", 1.0, t, dy=-200.0)    # mouvement violent
    steps = sum(abs(ev[1]) for ev in events if isinstance(ev, tuple))
    assert steps <= config.SCROLL_MAX_PER_S


def test_fist_held_toggles_pause_then_resume():
    e = GestureEngine()
    events, t = run(e, "FIST", config.PAUSE_HOLD + 0.2, 0.0)
    assert events == ["pause"] and not e.active
    events, t = run(e, "OPEN", 1.0, t)
    assert events == []                 # en pause : aucun clic
    _, t = run(e, "POINT", 0.2, t)      # sortir du poing (> FIST_GAP)
    _, t = run(e, None, 0.6, t)
    events, _ = run(e, "FIST", config.PAUSE_HOLD + 0.2, t)
    assert events == ["resume"] and e.active


def test_keyboard_pause_toggle():
    e = GestureEngine()
    assert e.toggle_pause(1.0) == "pause" and not e.active
    events, _ = run(e, "OPEN", 1.0, 1.0)
    assert events == []


def test_low_confidence_is_ignored():
    events, _ = run(GestureEngine(), "OPEN", 1.0, 0.0, conf=config.CONF_MIN - 0.1)
    assert events == []


def test_remap_thumb_to_middle_click():
    config.ACTIONS["THUMB"] = "middle"
    events, _ = run(GestureEngine(), "THUMB", 1.0, 0.0)
    assert events == ["middle"]


def test_remap_to_none_disables_gesture():
    config.ACTIONS["OPEN"] = "none"
    events, _ = run(GestureEngine(), "OPEN", 1.0, 0.0)
    assert events == []


def test_remap_click_gesture_to_continuous_zoom():
    config.ACTIONS["OPEN"] = "zoom+"
    e = GestureEngine()
    events, t = run(e, "OPEN", 1.0, 0.0)
    assert events == []                 # action continue : armement requis
    _, t = run(e, "POINT", 0.3, t)
    events, _ = run(e, "OPEN", 1.0, t)
    assert set(events) == {"zoom+"}
