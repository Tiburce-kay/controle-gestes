import json

from gesture_control.testbench import analyze_log, expected_gesture


def test_analyze_log(tmp_path):
    records = [
        {"type": "meta", "kind": "live", "version": "5.0", "t": 0.0, "iso": "2026-01-01 10:00:00"},
        {"type": "heartbeat", "t": 0.0, "gesture": "aucune", "fps": 10.0, "infer_ms": 80.0, "variant": "video"},
        {"type": "heartbeat", "t": 1.0, "gesture": "OPEN", "fps": 12.0, "infer_ms": 90.0, "variant": "video"},
        {"type": "event", "t": 1.2, "action": "click"},
        {"type": "heartbeat", "t": 3.0, "gesture": "POINT", "fps": 14.0, "infer_ms": 100.0, "variant": "x0.5"},
        {"type": "state", "t": 3.0, "gesture": "POINT"},
        {"type": "heartbeat", "t": 4.0, "gesture": "aucune", "fps": 10.0, "infer_ms": 80.0, "variant": "video"},
    ]
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records) + "\nligne corrompue\n", encoding="utf-8")
    s = analyze_log(p)
    assert s["duration_s"] == 4.0
    assert s["gesture_time_s"] == {"OPEN": 2.0, "aucune": 1.0, "POINT": 1.0}
    assert s["hand_visible_pct"] == 75.0
    assert s["events"] == {"click": 1}
    assert s["fps_median"] == 11.0


def test_expected_gesture_from_filename():
    assert expected_gesture("pouce_levé.jpeg") == "THUMB"
    assert expected_gesture("deux_doigts.jpeg") == "TWO"
    assert expected_gesture("index.jpeg") == "POINT"
    assert expected_gesture("main_en_point.jpeg") == "FIST"
    assert expected_gesture("photo.jpeg") is None
