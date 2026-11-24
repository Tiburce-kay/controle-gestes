"""Boucle temps réel : affichage, curseur fluide, raccourcis clavier."""

import fcntl
import math
import time

import cv2

from . import config
from .mouse import NullMouse, make_mouse
from .screen import detect_screen
from .worker import GestureWorker

WINDOW_TITLE = "Controle par gestes (q pour quitter)"


class DisplayStats:
    """Mesure la boucle d'affichage (cadence, blocages, pas du curseur) et
    l'écrit dans le journal toutes les 0,5 s — pour diagnostiquer la fluidité."""

    def __init__(self, log):
        self.log = log
        self._reset(time.time())
        self._last = None
        self._prev_cursor = None

    def _reset(self, now):
        self.t0, self.n, self.gaps, self.imshow, self.waitkey, self.steps = now, 0, [], 0.0, 0.0, []

    def add(self, now, t_imshow, t_waitkey, x, y):
        if self._last is not None:
            self.gaps.append(now - self._last)
        self._last = now
        if self._prev_cursor is not None:
            step = math.hypot(x - self._prev_cursor[0], y - self._prev_cursor[1])
            if step >= 0.5:                      # le curseur bouge
                self.steps.append(step)
        self._prev_cursor = (x, y)
        self.n += 1
        self.imshow += t_imshow
        self.waitkey += t_waitkey
        if now - self.t0 >= 0.5 and self.n:
            g = sorted(self.gaps) or [0.0]
            st = sorted(self.steps) or [0.0]
            self.log.write("display",
                           loop_hz=round(self.n / (now - self.t0), 1),
                           gap_p99_ms=round(1000 * g[int(0.99 * (len(g) - 1))], 1),
                           gap_max_ms=round(1000 * g[-1], 1),
                           imshow_ms=round(1000 * self.imshow / self.n, 2),
                           waitkey_ms=round(1000 * self.waitkey / self.n, 2),
                           step_px_med=round(st[len(st) // 2], 1),
                           step_px_max=round(st[-1], 1))
            self._reset(now)


class CursorFollower:
    """Mouvement du curseur à la cadence de l'affichage, vers la cible publiée
    par le thread de vision (~25 mesures/s) : la vitesse filtrée extrapole le
    mouvement entre deux mesures (amortie sur EXTRAP_MAX), puis rattrapage
    exponentiel en temps (CURSOR_TAU) — mouvement continu."""

    def __init__(self, x, y, now):
        self.x, self.y = float(x), float(y)
        self.tgt = (self.x, self.y)
        self.vel = [0.0, 0.0]
        self.since = now
        self.prev = now

    def update(self, now, target, target_vel):
        dt = min(max(now - self.prev, 1e-3), 0.1)
        self.prev = now
        if target is not None and (target[0], target[1]) != self.tgt:
            self.tgt = (float(target[0]), float(target[1]))
            self.vel[0], self.vel[1] = target_vel
            self.since = now
        self.vel[0] *= math.exp(-dt / 0.09)  # la vitesse s'éteint si la main s'arrête
        self.vel[1] *= math.exp(-dt / 0.09)
        age = now - self.since
        if age < config.EXTRAP_MAX:
            decay = 1.0 - age / config.EXTRAP_MAX
            gx = self.tgt[0] + self.vel[0] * age * decay
            gy = self.tgt[1] + self.vel[1] * age * decay
        else:
            gx, gy = self.tgt
        alpha = 1.0 - math.exp(-dt / config.CURSOR_TAU)
        self.x += (gx - self.x) * alpha
        self.y += (gy - self.y) * alpha
        return self.x, self.y


def acquire_single_instance():
    """Une seule session temps réel à la fois : deux instances se battraient pour
    la webcam et le CPU. Renvoie le handle de verrou (à garder vivant)."""
    config.LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fh = open(config.LOCK_PATH, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fh
    except OSError:
        fh.close()
        raise SystemExit("Une session de contrôle par gestes est déjà en cours "
                         "(fenêtre ouverte ou processus actif).")


def run_live(camera_index, log, calibrate=False):
    screen_w, screen_h = detect_screen()
    log.write("setup", screen=f"{screen_w}x{screen_h}", camera=camera_index,
              calibrate=calibrate, actions=dict(config.ACTIONS))
    mouse = NullMouse(screen_w, screen_h) if calibrate else make_mouse(screen_w, screen_h)
    log.write("setup", mouse=type(mouse).__name__)
    print(f"Écran {screen_w}x{screen_h} | souris : {type(mouse).__name__}")
    if calibrate:
        print("Mode calibration : le PC n'est PAS piloté. Observez les probabilités.")
    print(f"Contrôle par gestes v{config.VERSION} — « q » dans la fenêtre pour quitter.\n"
          f"{config.gesture_table()}\n")

    worker = GestureWorker(camera_index, screen_w, screen_h, mouse, log, calibrate=calibrate)
    worker.start()
    follower = CursorFollower(*mouse.position(), time.time())
    stop_reason = "q"
    window_seen = False   # la fenêtre a-t-elle déjà été vue visible ?
    next_window_check = 0.0
    perf = DisplayStats(log)
    try:
        while True:
            now = time.time()

            frame = worker.frame
            t0 = time.perf_counter()
            if frame is not None:
                cv2.imshow(WINDOW_TITLE, frame)
            t_imshow = time.perf_counter() - t0

            cur_x, cur_y = follower.update(now, worker.target, worker.target_vel)
            mouse.move_to(int(cur_x), int(cur_y))

            if worker.error is not None:
                stop_reason = f"erreur: {worker.error}"
                break
            t0 = time.perf_counter()
            key = cv2.waitKey(1) & 0xFF
            perf.add(now, t_imshow, time.perf_counter() - t0, cur_x, cur_y)
            if key == ord("q"):
                break
            if key == ord("h"):
                worker.show_help = not worker.show_help
            elif key == ord("p"):
                worker.request_pause_toggle()
            # Fenêtre fermée à la souris -> quitter proprement. Vérifié 4 fois par
            # seconde seulement. Selon le moteur graphique d'OpenCV, une fenêtre
            # fermée renvoie 0, -1, ou lève une erreur (Qt) : on ne conclut à une
            # fermeture qu'après avoir vu la fenêtre visible au moins une fois.
            if frame is not None and now >= next_window_check:
                next_window_check = now + 0.25
                try:
                    visible = cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE)
                except cv2.error:
                    visible = 0
                if visible >= 1:
                    window_seen = True
                elif window_seen:
                    stop_reason = "fenetre_fermee"
                    break
    except KeyboardInterrupt:
        print("Arrêt demandé.")
        stop_reason = "clavier"
    finally:
        worker.stop()
        worker.join(timeout=3.0)
        cv2.destroyAllWindows()
        mouse.close()
        log.write("close", reason=stop_reason)
        if worker.error and worker.error != "webcam_perdue":
            print(f"Erreur : {worker.error}")
