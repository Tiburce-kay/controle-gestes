from gesture_control.recognizer import GestureRecognizer


def scores(**kw):
    base = {"OPEN": 0.1, "POINT": 0.1, "TWO": 0.1, "THREE": 0.1, "FIST": 0.1, "THUMB": 0.1}
    base.update(kw)
    return base


def test_switch_needs_two_frames():
    r = GestureRecognizer()
    r.update(scores(OPEN=0.95), True, 0.0)
    g, _ = r.update(scores(OPEN=0.95), True, 0.03)
    assert g == "OPEN"
    r2 = GestureRecognizer()
    g, _ = r2.update(scores(OPEN=0.95), True, 0.0)
    assert g is None            # une seule frame : pas encore confirmé


def test_single_frame_glitch_is_filtered():
    r = GestureRecognizer()
    for i in range(10):
        r.update(scores(FIST=0.95), True, i * 0.03)
    g, _ = r.update(scores(THUMB=0.99, FIST=0.2), True, 0.4)   # glitch isolé
    assert g == "FIST"


def test_hand_disappearance_is_immediate():
    r = GestureRecognizer()
    for i in range(10):
        r.update(scores(OPEN=0.95), True, i * 0.03)
    g, _ = r.update({None: 1.0}, False, 0.4)
    assert g is None
