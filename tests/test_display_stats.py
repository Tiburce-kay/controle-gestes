import json

from gesture_control.app import DisplayStats
from gesture_control.testbench import analyze_log


class Log:
    def __init__(self):
        self.records = []

    def write(self, rtype, **f):
        self.records.append({"type": rtype, **f})


def test_display_stats_measures_loop_and_stalls():
    log = Log()
    d = DisplayStats(log)
    t, x = d.t0, 0.0
    for i in range(300):                       # ~0,6 s à 500 tours/s...
        t += 0.002 if i != 150 else 0.080      # ...avec un blocage de 80 ms
        x += 3.0
        d.add(t, 0.0005, 0.001, x, 0.0)
    rec = [r for r in log.records if r["type"] == "display"]
    assert len(rec) == 1
    r = rec[0]
    assert 400 < r["loop_hz"] < 600
    assert r["gap_max_ms"] == 80.0
    assert r["imshow_ms"] == 0.5 and r["waitkey_ms"] == 1.0
    assert r["step_px_med"] == 3.0


def test_stats_reports_display(tmp_path):
    recs = [{"type": "meta", "kind": "live", "t": 0},
            {"type": "display", "t": 0.5, "loop_hz": 300.0, "gap_p99_ms": 5.0, "gap_max_ms": 12.0,
             "imshow_ms": 0.4, "waitkey_ms": 2.5, "step_px_med": 2.0, "step_px_max": 9.0}]
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(map(json.dumps, recs)))
    d = analyze_log(p)["display"]
    assert d["loop_hz_median"] == 300.0 and d["gap_max_ms_worst"] == 12.0
