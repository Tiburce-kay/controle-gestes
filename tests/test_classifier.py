import pytest

from gesture_control.classifier import classify, pinch_amount
from gesture_control.fingers import finger_probs

from .conftest import make_hand


def best(pts):
    scores = classify(pts)
    return max(scores, key=scores.get)


def test_no_hand():
    assert classify(None) == {None: 1.0}


@pytest.mark.parametrize("fingers, expected", [
    (dict(thumb=True, index=True, middle=True, ring=True, pinky=True), "OPEN"),
    (dict(), "FIST"),
    (dict(index=True), "POINT"),
    (dict(index=True, middle=True), "TWO"),
    (dict(index=True, middle=True, ring=True), "THREE"),
    (dict(thumb=True), "THUMB"),
])
def test_basic_gestures(fingers, expected):
    assert best(make_hand(**fingers)) == expected


def test_finger_probabilities_follow_extension():
    open_p = finger_probs(make_hand(thumb=True, index=True, middle=True, ring=True, pinky=True))
    fist_p = finger_probs(make_hand())
    for o, f in zip(open_p, fist_p):
        assert o > f


@pytest.mark.parametrize("scale, origin", [(40.0, (100.0, 100.0)), (250.0, (900.0, 700.0))])
def test_classification_is_scale_and_translation_invariant(scale, origin):
    """La main de près ou de loin, à gauche ou à droite : même geste."""
    assert best(make_hand(index=True, middle=True, scale=scale, origin=origin)) == "TWO"


def test_rotation_invariance():
    """Main inclinée de 30° : les angles d'articulation ne changent pas."""
    import math
    pts = make_hand(index=True)
    cx, cy = pts[0]
    a = math.radians(30)
    rot = [(cx + (x - cx) * math.cos(a) - (y - cy) * math.sin(a),
            cy + (x - cx) * math.sin(a) + (y - cy) * math.cos(a)) for x, y in pts]
    assert best(rot) == "POINT"


def test_pinch_detected_when_thumb_touches_index():
    pts = make_hand(pinch=True)
    assert pinch_amount(pts) < 0.05
    assert best(pts) == "PINCH"


def test_f_gesture_pinch_with_three_fingers_up():
    pts = make_hand(pinch=True, middle=True, ring=True, pinky=True)
    assert best(pts) == "F"
