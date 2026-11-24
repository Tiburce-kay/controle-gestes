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
    cur_x, cur_y = mouse.position()
    tgt = (float(cur_x), float(cur_y))
    tgt_vel = [0.0, 0.0]      # vitesse de la main (px/s), extrapolée entre mesures
    tgt_since = time.time()
    prev_loop = time.time()
    stop_reason = "q"
    window_seen = False   # la fenêtre a-t-elle déjà été vue visible ?
    try:
        while True:
            now = time.time()
            dt_loop = min(max(now - prev_loop, 1e-3), 0.1)
            prev_loop = now

            frame = worker.frame
            if frame is not None:
                cv2.imshow(WINDOW_TITLE, frame)

            # Le curseur court à la cadence de l'affichage vers la cible publiée
            # par le thread de vision : la cible est déjà dé-bruitée par One-Euro,
            # sa vitesse filtrée extrapole le mouvement entre deux mesures
            # (amortie), puis rattrapage exponentiel en temps — mouvement continu.
            t = worker.target
            if t is not None and (t[0], t[1]) != (tgt[0], tgt[1]):
                tgt = (float(t[0]), float(t[1]))
                tgt_vel[0], tgt_vel[1] = worker.target_vel
                tgt_since = now
            tgt_vel[0] *= math.exp(-dt_loop / 0.09)  # la vitesse s'éteint si la main s'arrête
            tgt_vel[1] *= math.exp(-dt_loop / 0.09)
            age = now - tgt_since
            if age < config.EXTRAP_MAX:
                decay = 1.0 - age / config.EXTRAP_MAX
                gx = tgt[0] + tgt_vel[0] * age * decay
                gy = tgt[1] + tgt_vel[1] * age * decay
            else:
                gx, gy = tgt
            alpha = 1.0 - math.exp(-dt_loop / config.CURSOR_TAU)
            cur_x += (gx - cur_x) * alpha
            cur_y += (gy - cur_y) * alpha
            mouse.move_to(int(cur_x), int(cur_y))

            if worker.error is not None:
                stop_reason = f"erreur: {worker.error}"
                break
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("h"):
                worker.show_help = not worker.show_help
            elif key == ord("p"):
                worker.request_pause_toggle()
            # Fenêtre fermée à la souris -> quitter proprement. Certains moteurs
            # graphiques d'OpenCV ne gèrent pas cette propriété (renvoient -1 ou 0
            # en permanence) : on ne conclut à une fermeture qu'après avoir vu la
            # fenêtre visible au moins une fois.
            if frame is not None:
                visible = cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE)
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
