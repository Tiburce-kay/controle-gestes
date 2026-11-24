"""Chaîne temps réel complète, sans webcam ni écran.

Une vidéo est fabriquée à partir des photos de test (index levé, puis « V ») et
le vrai thread de vision la traite comme une webcam : détection, classification,
reconnaissance, moteur, actions et annotations de la fenêtre.
"""

from pathlib import Path

import pytest

from gesture_control import config

FIXTURES = Path(__file__).parent / "fixtures"
pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(),
                                reason="modèle MediaPipe absent (lancer l'application une fois)")


class RecordingMouse:
    def __init__(self):
        self.clicks, self.scrolls = [], []

    def position(self):
        return (0, 0)

    def move_to(self, x, y):
        pass

    def click(self, button="left", double=False):
        self.clicks.append((button, double))

    def scroll(self, steps):
        self.scrolls.append(steps)

    def close(self):
        pass


class RecordingLog:
    def __init__(self):
        self.records = []

    def write(self, rtype, **fields):
        self.records.append({"type": rtype, **fields})

    def error(self, where, exc):
        self.records.append({"type": "error", "where": where, "message": str(exc)})

    def of(self, rtype):
        return [r for r in self.records if r["type"] == rtype]


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    import cv2
    path = tmp_path_factory.mktemp("video") / "gestes.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
    assert out.isOpened()
    import numpy as np
    for name, n in (("index.jpeg", 25), ("deux_doigts.jpeg", 45)):
        img = cv2.imread(str(FIXTURES / name))
        k = min(640 / img.shape[1], 480 / img.shape[0])      # proportions conservées
        img = cv2.resize(img, (int(img.shape[1] * k), int(img.shape[0] * k)))
        frame = np.zeros((480, 640, 3), np.uint8)             # bandes noires
        x0, y0 = (640 - img.shape[1]) // 2, (480 - img.shape[0]) // 2
        frame[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
        for _ in range(n):
            out.write(frame)
    out.release()
    return path


def run_worker(video, monkeypatch, calibrate=False, show_help=False):
    from gesture_control import worker as worker_mod
    from gesture_control.magnifier import NullMagnifier
    monkeypatch.setattr(worker_mod, "make_magnifier", NullMagnifier)  # ne pas toucher au bureau
    mouse, log = RecordingMouse(), RecordingLog()
    w = worker_mod.GestureWorker(str(video), 1920, 1080, mouse, log, calibrate=calibrate)
    w.show_help = show_help
    w.run()                       # synchrone : s'arrête à la fin de la vidéo
    return w, mouse, log


def test_live_pipeline_on_video(video, monkeypatch):
    w, mouse, log = run_worker(video, monkeypatch)
    assert w.error == "webcam_perdue"            # fin de vidéo = fin de flux, sans plantage
    assert not log.of("error"), log.of("error")
    gestures = {r["gesture"] for r in log.of("state")}
    assert {"POINT", "TWO"} <= gestures
    assert log.of("cursor"), "l'index levé doit piloter le curseur"
    assert ("left", True) in mouse.clicks        # le « V » déclenche un double-clic
    assert mouse.clicks.count(("left", True)) == 1   # un seul, malgré 45 images tenues
    assert w.frame is not None and w.frame.shape == (480, 640, 3)


def test_calibration_mode_sends_nothing(video, monkeypatch):
    w, mouse, log = run_worker(video, monkeypatch, calibrate=True, show_help=True)
    assert not log.of("error"), log.of("error")
    assert mouse.clicks == [] and mouse.scrolls == []
    assert not log.of("cursor")                  # pas de pilotage du curseur
    simulated = [r for r in log.of("event") if r.get("simulated")]
    assert any(r["action"] == "double" for r in simulated)   # l'action est seulement journalisée
    assert w.frame is not None                   # aide + barres de calibration dessinées
