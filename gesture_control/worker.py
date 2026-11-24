"""Thread de vision : capture, détection, reconnaissance, actions.

L'inférence coûte ~100 ms sur un CPU modeste : elle tourne ici, en arrière-plan,
pendant que le thread principal garde la fenêtre fluide et déplace le curseur.
Les actions ponctuelles (clics, zoom, scroll) partent d'ici ; le curseur est
déplacé par le thread principal.
"""

import threading
import time

import cv2
import numpy as np
from mediapipe.tasks.python import vision

from . import config
from .classifier import classify
from .detector import HandDetector, make_landmarker
from .engine import GestureEngine
from .filters import OneEuroFilter
from .fingers import finger_probs
from .geometry import palm_center
from .magnifier import NullMagnifier, make_magnifier
from .recognizer import GestureRecognizer
from .session_log import gesture_key, jval

FINGER_LABELS = ("pouce", "index", "majeur", "annul.", "auric.")


def dispatch(event, mouse, magnifier, dt, now):
    """Exécute un événement du moteur sur la souris ou la loupe."""
    if event == "click":
        mouse.click("left")
    elif event == "double":
        mouse.click("left", double=True)
    elif event == "right":
        mouse.click("right")
    elif event == "middle":
        mouse.click("middle")
    elif event == "zoom+":
        magnifier.add(config.ZOOM_RATE * dt, now)
    elif event == "zoom-":
        magnifier.add(-config.ZOOM_RATE * dt, now)
    elif isinstance(event, tuple) and event[0] == "scroll":
        mouse.scroll(event[1])


def _text(frame, txt, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(frame, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2)
    cv2.putText(frame, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def draw_help(frame):
    """Table des gestes en surimpression (touche « h »)."""
    lines = config.gesture_table().splitlines()
    h = 22 * len(lines) + 20
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 60), (frame.shape[1] - 8, 60 + h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    for i, line in enumerate(lines):
        _text(frame, line, (16, 84 + 22 * i), 0.42)


def draw_calibration(frame, probs, scores):
    """Barres de probabilité par doigt et scores par geste (mode --calibrate)."""
    x0, y0 = 10, 70
    _text(frame, "Extension des doigts", (x0, y0), 0.5, (0, 255, 255))
    for i, (name, p) in enumerate(zip(FINGER_LABELS, probs)):
        y = y0 + 12 + 20 * i
        color = (0, 200, 0) if p > config.EXT_MIN else ((0, 0, 255) if p < config.CURL_MAX else (0, 200, 255))
        cv2.rectangle(frame, (x0 + 60, y), (x0 + 60 + int(150 * p), y + 12), color, -1)
        cv2.rectangle(frame, (x0 + 60, y), (x0 + 210, y + 12), (255, 255, 255), 1)
        _text(frame, f"{name}", (x0, y + 11), 0.42)
        _text(frame, f"{p:.2f}", (x0 + 216, y + 11), 0.42)
    y = y0 + 12 + 20 * 5 + 18
    _text(frame, "Scores des gestes", (x0, y), 0.5, (0, 255, 255))
    ranked = sorted(((s, g) for g, s in scores.items() if g is not None), reverse=True)
    for i, (s, g) in enumerate(ranked[:6]):
        yy = y + 12 + 20 * i
        cv2.rectangle(frame, (x0 + 60, yy), (x0 + 60 + int(150 * s), yy + 12),
                      (0, 200, 0) if i == 0 else (120, 120, 120), -1)
        _text(frame, f"{g}", (x0, yy + 11), 0.42)
        _text(frame, f"{s:.2f}", (x0 + 216, yy + 11), 0.42)


class GestureWorker(threading.Thread):
    """Capture + inférence + décisions dans un thread dédié.

    ``calibrate=True`` : on observe sans piloter (ni clic, ni zoom, ni curseur).
    """

    def __init__(self, camera_index, screen_w, screen_h, mouse, log, calibrate=False):
        super().__init__(daemon=True)
        self.camera_index = camera_index
        self.screen_w, self.screen_h = screen_w, screen_h
        self.mouse = mouse
        self.log = log
        self.calibrate = calibrate
        self.frame = None              # dernier frame annoté (lu par le thread principal)
        self.target = None             # cible du curseur, filtrée One-Euro (coords écran)
        self.target_vel = (0.0, 0.0)   # vitesse filtrée de la cible (px/s)
        self.error = None
        self.show_help = False         # bascule par la touche « h »
        self._pause_requested = False  # touche « p »
        self._stop_evt = threading.Event()
        self._closeables = []

    def stop(self):
        self._stop_evt.set()

    def request_pause_toggle(self):
        self._pause_requested = True

    def run(self):
        try:
            self._run()
        except SystemExit as exc:
            self.error = str(exc)
            self.log.write("close", reason=str(exc))
        except Exception as exc:
            self.error = str(exc)
            self.log.error("worker", exc)
        finally:
            self.target = None
            for close in self._closeables:
                try:
                    close()
                except Exception:
                    pass

    def _run(self):
        screen_w, screen_h = self.screen_w, self.screen_h
        detector = HandDetector(make_landmarker(), make_landmarker(vision.RunningMode.VIDEO))
        self._closeables = [detector.close]
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise SystemExit("Webcam introuvable. Essayez --camera 1, ou vérifiez `ls /dev/video*`.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_H)
        self._closeables.insert(0, cap.release)

        magnifier = NullMagnifier() if self.calibrate else make_magnifier()
        self._closeables.append(magnifier.restore)   # pas de loupe laissée active
        engine = GestureEngine()
        recognizer = GestureRecognizer()
        smoothed = None  # landmarks filtrés (EMA), en coordonnées normalisées
        euro_x = OneEuroFilter(config.ONE_EURO_MIN_CUTOFF, config.ONE_EURO_BETA)
        euro_y = OneEuroFilter(config.ONE_EURO_MIN_CUTOFF, config.ONE_EURO_BETA)
        last_point_t = 0.0
        flash_text, flash_until = "", 0.0
        last_now = time.time()
        fps_ema = 0.0
        last_state = (None, None, None)
        last_heartbeat = 0.0
        last_variant_logged = None
        last_factor = magnifier.factor
        log = self.log

        while not self._stop_evt.is_set():
            t_cap = time.time()
            ok, frame = cap.read()
            if not ok:
                print("La webcam ne renvoie plus d'image.")
                self.error = "webcam_perdue"
                break
            cap_ms = (time.time() - t_cap) * 1000.0
            if config.MIRROR:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            now = time.time()
            dt = max(now - last_now, 1e-3)
            last_now = now
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

            pts_norm = detector.detect(frame)
            raw = None
            if pts_norm is not None:
                raw = np.array(pts_norm)
                smoothed = raw if smoothed is None or smoothed.shape != raw.shape \
                    else config.LANDMARK_SMOOTHING * smoothed + (1.0 - config.LANDMARK_SMOOTHING) * raw
                pts = [(x * w, y * h) for x, y in smoothed]
            else:
                pts = None
                if detector.miss_streak >= 6:
                    log.write("detection_loss", streak=detector.miss_streak)

            scores = classify(pts)
            g, conf = recognizer.update(scores, pts is not None, now)

            if self._pause_requested:
                self._pause_requested = False
                event, progress = engine.toggle_pause(now), 0.0
            else:
                event, progress = engine.update(g, conf, palm_center(pts)[1] if pts else None, now)

            if detector.last_variant != last_variant_logged:
                last_variant_logged = detector.last_variant
                log.write("detection_variant", variant=last_variant_logged)

            state = (g, engine.active, engine.armed)
            if state != last_state:
                last_state = state
                log.write("state", gesture=gesture_key(g), conf=jval(conf),
                          active=engine.active, armed=engine.armed)

            if now - last_heartbeat >= 0.5:
                last_heartbeat = now
                log.write("heartbeat", gesture=gesture_key(g), conf=jval(conf),
                          fps=round(fps_ema, 1), variant=detector.last_variant,
                          cap_ms=round(cap_ms, 1), infer_ms=round(detector.last_ms, 1))

            # --- Cible du curseur : base de l'index quand on montre « index seul ».
            # Le point BRUT (non EMA) passe dans One-Euro : lissage fort à
            # l'arrêt, faible en mouvement — fluide sans tremblement ni latence.
            if raw is not None and g == "POINT" and engine.active and not self.calibrate:
                rx = float(np.interp(raw[5][0], (config.MARGIN_X, 1 - config.MARGIN_X),
                                     (0, screen_w - 1)))
                ry = float(np.interp(raw[5][1], (config.MARGIN_Y, 1 - config.MARGIN_Y),
                                     (0, screen_h - 1)))
                if now - last_point_t > 0.5:          # reprise : filtres neufs
                    euro_x = OneEuroFilter(config.ONE_EURO_MIN_CUTOFF, config.ONE_EURO_BETA)
                    euro_y = OneEuroFilter(config.ONE_EURO_MIN_CUTOFF, config.ONE_EURO_BETA)
                last_point_t = now
                sx, vx = euro_x(rx, now)
                sy, vy = euro_y(ry, now)
                self.target = (sx, sy)
                self.target_vel = (vx, vy)
                log.write("cursor", raw_x=round(rx, 1), raw_y=round(ry, 1),
                          x=round(sx, 1), y=round(sy, 1), vx=round(vx, 0), vy=round(vy, 0))

            # --- Événements ---
            if event and not self.calibrate:
                dispatch(event, self.mouse, magnifier, dt, now)
            if event and event not in ("zoom+", "zoom-"):
                rec = {"action": event[0] if isinstance(event, tuple) else event}
                if isinstance(event, tuple):
                    rec["steps"] = event[1]
                if self.calibrate:
                    rec["simulated"] = True
                log.write("event", **rec)
            if abs(magnifier.factor - last_factor) > 0.05:
                last_factor = magnifier.factor
                log.write("zoom", factor=jval(magnifier.factor))
            if event and (event in config.LABELS or isinstance(event, tuple)):
                flash_text = (f"scroll {event[1]:+d}" if isinstance(event, tuple)
                              else config.LABELS[event])
                flash_until = now + 0.8
                print(flash_text + (" (simulé)" if self.calibrate else ""))

            self.frame = self._annotate(frame, pts, g, conf, scores, engine, magnifier,
                                        progress, flash_text if now < flash_until else "",
                                        fps_ema)

    def _annotate(self, frame, pts, g, conf, scores, engine, magnifier, progress, flash, fps):
        h, w = frame.shape[:2]
        if pts:
            for x, y in pts:
                cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 0), -1)
            cv2.circle(frame, (int(pts[5][0]), int(pts[5][1])), 8, (0, 200, 255), 2)
        x1, y1 = int(config.MARGIN_X * w), int(config.MARGIN_Y * h)
        x2, y2 = int((1 - config.MARGIN_X) * w), int((1 - config.MARGIN_Y) * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 1)

        if self.calibrate:
            etat, color = "CALIBRATION (aucune action)", (0, 200, 255)
        else:
            etat = "ACTIF" if engine.active else "EN PAUSE"
            color = (0, 200, 0) if engine.active else (0, 0, 255)
        armed = "arme" if engine.armed else "desarme"
        loupe = f" | loupe x{magnifier.factor:.1f}" if magnifier.enabled else ""
        name = config.GESTURE_NAMES.get(g, str(g))
        _text(frame, f"{etat} | {name} {conf:.0%} | {armed}{loupe}", (10, 28), 0.58, color, 2)
        _text(frame, f"{fps:4.1f} fps   h: aide  p: pause  q: quitter", (10, h - 50), 0.45)
        if progress > 0:
            cv2.rectangle(frame, (10, 40), (10 + int(180 * progress), 52), (0, 200, 255), -1)
            cv2.rectangle(frame, (10, 40), (190, 52), (255, 255, 255), 1)
        if flash:
            _text(frame, flash, (10, h - 16), 1.0, (0, 255, 255), 2)
        if self.calibrate and pts:
            draw_calibration(frame, finger_probs(pts), scores)
        if self.show_help:
            draw_help(frame)
        return frame
