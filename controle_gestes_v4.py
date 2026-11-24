#!/usr/bin/env python3
"""
v4 — Contrôler son PC uniquement avec la main, via la webcam. Un mini-langage partagé.

Table de traduction (la main « parle », l'ordinateur exécute) :
  Index seul levé ..................... déplacer le curseur (et armer zoom/scroll)
  Main ouverte (5 doigts) ............. clic simple
  Index + majeur levés (V) ............ double-clic
  Pouce seul sorti .................... clic droit
  3 doigts (index, majeur, annulaire) + bouger la main verticalement
                                      .. défilement (scroll)
  Pince : pouce + index collés, autres repliés .... zoom avant (loupe)
  Lettre F : pouce + index collés, 3 autres doigts tendus ... zoom arrière
  Poing fermé tenu 1 seconde .......... pause / reprise

Nouveautés v4 (robustesse) :
  - Extension des doigts estimée par ANGLES D'ARTICULATION (PIP/DIP) combinés à
    des ratios de distance : insensible à la rotation et à l'inclinaison de la main
    (la v3 utilisait un simple ratio pointe/poignet, qui casse dès que la main tourne).
  - Chaque doigt reçoit une PROBABILITÉ d'extension (0..1) plutôt qu'un booléen.
  - Chaque geste est un gabarit de probabilités : le classificateur calcule un
    SCORE (confiance) par geste et retient le meilleur.
  - LISSEMENT TEMPOREL : les scores sont moyennés sur plusieurs frames avec
    hystérésis — un geste doit dominer durablement pour être retenu (fini le
    flicker entre POING et POUCE).
  - DÉTECTION MULTI-ÉCHELLES + ÉCLAIRCISSEMENT : MediaPipe rate parfois la
    main selon la taille de l'image ou un éclairage faible (mains foncées).
    Le détecteur essaie plusieurs échelles, puis une version éclaircie, et
    mémorise la variante qui fonctionne.
  - Zone morte de profondeur : la pince exige pouce+index vraiment collés ET les
    3 autres doigts nettement repliés (fini les zooms accidentels).
  - Bug corrigé : le scroll VERS LE BAS ne déclenchait jamais (limiteur de débit
    unilatéral en v3).

Sémantique des gestes (moteur d'interprétation) :
  PONCTUELS  : OPEN -> clic | TWO -> double-clic | THUMB -> clic droit
               (tenus ~0,3 s ; se répéter exige de changer de geste)
  CONTINU    : PINCH -> zoom+ | F -> zoom- | THREE -> scroll
               (armement « index seul » requis — anti-zoom accidentel)
  BASCULE    : FIST tenu 1 s -> pause / reprise
  POINTEUR   : POINT -> le curseur suit la base de l'index

Sécurité (renforcée v4) : les CLICS répondent au geste tenu ~0,3 s et se
re-déclenchent seulement après un CHANGEMENT de geste (tenir la main
ouverte ne spamme pas de clics). Le zoom et le scroll exigent toujours un
armement préalable par « index seul » (protection anti-zoom accidentel)
et une confiance minimale (CONF_MIN). Après une pause, un court verrou
ignore tout geste parasite. Le changement de geste est confirmé sur 2
frames (anti-flicker POING/POUCE/PINCE).

Zoom : pilote la loupe d'accessibilité de GNOME (gsettings), le vrai zoom
système pensé pour les malvoyants. Facteur <= 1.0 désactive la loupe.

Dépendances (venv) : opencv-python, mediapipe, numpy
  + evdev (Wayland) ou pyautogui (session X11) — détection automatique.
Accès /dev/uinput requis sous Wayland :
  sudo gpasswd -a $USER input   puis   déconnexion / reconnexion.

Utilisation :
  python controle_gestes_v4.py                # contrôle en direct
  python controle_gestes_v4.py --camera 1     # choisir une autre webcam
  python controle_gestes_v4.py --gestures     # afficher la table des gestes
  python controle_gestes_v4.py --test-images  # banc de test sur les photos
  python controle_gestes_v4.py --test-images img1.jpg img2.jpg
"""

import argparse
import fcntl
import json
import math
import os
import platform
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

VERSION = "4.0"

# --------------------------------------------------------------------------
# Réglages
# --------------------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_W, FRAME_H = 640, 480

MARGIN_X, MARGIN_Y = 0.20, 0.20  # zone active : 20 % de marge à chaque bord
CURSOR_TAU = 0.10    # constante de temps du rattrapage du curseur (s)
EXTRAP_MAX = 0.16    # extrapolation de vitesse max entre deux mesures (s)
ONE_EURO_MIN_CUTOFF = 0.8   # Hz — lissage fort à l'arrêt (anti-tremblement)
ONE_EURO_BETA = 0.012       # px/s — ouverture du filtre en mouvement rapide
LANDMARK_SMOOTHING = 0.65        # EMA sur les landmarks (stabilise les angles)

HOLD_TIME = 0.30   # durée du geste avant déclenchement (s)
ARM_HOLD = 0.15    # durée d'« index seul » pour armer (s)
COOLDOWN = 0.40    # délai minimal entre deux clics (s)
PAUSE_HOLD = 1.0   # durée du poing pour pause / reprise (s)
FIST_GAP = 0.5     # coupure de poing tolérée (flicker) sans reset du chrono
LOST_TIMEOUT = 0.5
LOCKOUT_AFTER_PAUSE = 0.6  # verrou après pause/reprise (s)

SCORE_DECAY = 0.50          # poids de l'historique dans le score lissé (0..1)
CONF_MIN = 0.55             # confiance minimale pour qu'un geste soit interprété
SWITCH_MARGIN = 0.08        # écart de score exigé pour changer de geste courant
CONF_NONE = 0.34            # en dessous de ce score lissé -> « aucune main »

FINGER_RATIO = 1.0
PINCH_RATIO = 0.30   # pouce-index « collés » si dist/ (taille de la main) < seuil
CURL_MAX = 0.45      # un doigt est « replié » si sa probabilité d'extension est <
EXT_MIN = 0.55       # un doigt est « tendu » si sa probabilité d'extension est >

ZOOM_RATE = 0.9        # facteur de zoom gagné par seconde de geste tenu
ZOOM_MIN, ZOOM_MAX = 1.0, 8.0
ZOOM_ENABLE_EPS = 1.05 # au-dessus de ce facteur la loupe est active

SCROLL_STEP_PX = 26.0  # déplacement vertical de la main pour un cran de molette
SCROLL_DEADZONE = 6.0  # px de la main ignorés (tremblements)
SCROLL_MAX_PER_S = 14  # crans de molette max par seconde (dans chaque sens)

# Surcharge manuelle si la détection se trompe (None = détection automatique)
SCREEN_W_OVERRIDE, SCREEN_H_OVERRIDE = None, None

# Journalisation : chaque session (banc de test ou utilisation réelle) écrit un
# fichier JSONL dans gestes_logs/ — analyse a posteriori, corrections du prototype.
LOG_DIR = Path(__file__).resolve().parent / "gestes_logs"

LABELS = {
    "click": "CLIC", "double": "DOUBLE-CLIC", "right": "CLIC DROIT",
    "pause": "PAUSE", "resume": "REPRISE",
    "zoom+": "ZOOM AVANT", "zoom-": "ZOOM ARRIERE",
}
GESTURE_NAMES = {
    "POINT": "Index (curseur)", "TWO": "V (double-clic)", "OPEN": "Main ouverte",
    "THUMB": "Pouce (clic droit)", "FIST": "Poing", "THREE": "3 doigts (scroll)",
    "PINCH": "Pince (zoom +)", "F": "F (zoom -)", "OTHER": "...", None: "Aucune main",
}
GESTURE_TABLE = (
    "Index seul levé .......................... déplacer le curseur (arme zoom/scroll)\n"
    "Main ouverte (5 doigts) .................. clic simple\n"
    "Index + majeur levés (V) ................. double-clic\n"
    "Pouce seul sorti ......................... clic droit\n"
    "3 doigts + bouger verticalement .......... défilement (scroll)\n"
    "Pince (pouce+index collés, reste fermé) .. zoom avant\n"
    "Lettre F (pouce+index collés, 3 tendus) .. zoom arrière\n"
    "Poing fermé tenu 1 seconde ............... pause / reprise\n"
    "Touche « q » dans la fenêtre ............. quitter"
)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

# Banc de test : (chemin, geste attendu) — les images fournies par l'utilisateur.
TEST_FIXTURES = [
    ("pouce_levé.jpeg", "THUMB"),
    ("deux_doigts_levés .jpeg", "TWO"),
    ("index_levés.jpeg", "POINT"),
    ("main_en_point.jpeg", "FIST"),           # « main en POING »
    ("main_entiere(les 5 doigts sont levés).jpeg", "OPEN"),
]


# --------------------------------------------------------------------------
# Journal de session (JSONL) : analysable a posteriori pour calibrer le prototype
# --------------------------------------------------------------------------
def _jval(v):
    """Valeur JSON-safe (numpy -> natif, None -> 'aucune' pour les clés)."""
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, float):
        return round(v, 4)
    return v


def _gesture_key(g):
    return "aucune" if g is None else str(g)


class SessionLog:
    """Journal JSONL d'une session. Dégrade en « pas de log » si le dossier
    n'est pas inscriptible (jamais bloquer l'outil pour un problème de log)."""

    def __init__(self, kind, extra=None):
        self.kind = kind
        self.t0 = time.time()
        self.path = None
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.path = LOG_DIR / f"{kind}_{stamp}.jsonl"
            self._fh = open(self.path, "w", encoding="utf-8")
        except OSError as exc:
            print(f"Attention : journalisation impossible ({exc}).")
            self._fh = None
            self.path = None
        meta = {
            "type": "meta", "kind": kind, "version": VERSION,
            "t": 0.0, "iso": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(), "platform": platform.platform(),
            "argv": sys.argv[1:],
        }
        if extra:
            meta.update(extra)
        self.write_dict(meta)

    def write_dict(self, record):
        if self._fh is None:
            return
        try:
            self._fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()
        except (OSError, TypeError, ValueError):
            pass

    def write(self, rtype, **fields):
        rec = {"type": rtype, "t": round(time.time() - self.t0, 3)}
        rec.update(fields)
        self.write_dict(rec)

    def error(self, where, exc):
        self.write("error", where=where, message=str(exc),
                   traceback=traceback.format_exc())

    def close(self, summary=None):
        if summary:
            self.write("summary", **summary)
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None


# --------------------------------------------------------------------------
# Outils géométriques (rotation-invariants : distances + angles)
# --------------------------------------------------------------------------
def clamp01(x):
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def angle_at(a, b, c):
    """Angle (degrés) au sommet b formé par les segments b->a et b->c."""
    abx, aby = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    na = math.hypot(abx, aby)
    nc = math.hypot(bcx, bcy)
    if na < 1e-6 or nc < 1e-6:
        return None
    cos = (abx * bcx + aby * bcy) / (na * nc)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def hand_size(pts):
    return dist(pts[0], pts[9]) or 1e-6


def palm_center(pts):
    return (
        (pts[5][0] + pts[9][0] + pts[13][0] + pts[17][0]) / 4.0,
        (pts[5][1] + pts[9][1] + pts[13][1] + pts[17][1]) / 4.0,
    )


# --------------------------------------------------------------------------
# Estimation de l'extension des doigts (probabilités, pas des booléens)
# --------------------------------------------------------------------------
def finger_ext_prob(pts, mcp, pip, dip, tip):
    """Probabilité [0..1] que le doigt soit tendu, par angles d'articulation."""
    wrist = pts[0]
    a_pip = angle_at(pts[mcp], pts[pip], pts[dip])   # ~175° tendu, <100° replié
    a_dip = angle_at(pts[pip], pts[dip], pts[tip])
    ratio = dist(pts[tip], wrist) / max(dist(pts[pip], wrist), 1e-6)
    # ~1.25 tendu, ~0.85 replié (invariant par rotation)
    p_a1 = clamp01((a_pip - 108.0) / 52.0) if a_pip is not None else 0.5
    p_a2 = clamp01((a_dip - 108.0) / 52.0) if a_dip is not None else 0.5
    p_r = clamp01((ratio - 0.92) / 0.30)
    return 0.50 * p_a1 + 0.15 * p_a2 + 0.35 * p_r


def thumb_ext_prob(pts):
    """Probabilité que le pouce soit sorti/tendu (le plus dur à fiabiliser).

    Combine : écart au petit doigt, écart au centre de la paume, angle IP,
    angle MCP et surtout distance pouce-index (un pouce levé est très loin
    de la pointe de l'index replié ; dans un poing il est collé dessus).
    """
    hand = hand_size(pts)
    d_pinky = dist(pts[4], pts[17]) / hand          # abduction
    d_palm = dist(pts[4], palm_center(pts)) / hand  # loin de la paume
    d_index = dist(pts[4], pts[8]) / hand           # loin de la pointe d'index
    a_ip = angle_at(pts[2], pts[3], pts[4])
    a_mcp = angle_at(pts[1], pts[2], pts[3])
    p_pinky = clamp01((d_pinky - 0.62) / 0.38)
    p_palm = clamp01((d_palm - 1.00) / 0.35)
    p_index = clamp01((d_index - 0.55) / 0.45)
    p_aip = clamp01((a_ip - 100.0) / 60.0) if a_ip is not None else 0.5
    p_amcp = clamp01((a_mcp - 100.0) / 60.0) if a_mcp is not None else 0.5
    return 0.25 * p_pinky + 0.20 * p_palm + 0.25 * p_index + 0.15 * p_aip + 0.15 * p_amcp


def finger_probs(pts):
    """(pouce, index, majeur, annulaire, auriculaire) — probabilités d'extension."""
    return (
        thumb_ext_prob(pts),
        finger_ext_prob(pts, 5, 6, 7, 8),
        finger_ext_prob(pts, 9, 10, 11, 12),
        finger_ext_prob(pts, 13, 14, 15, 16),
        finger_ext_prob(pts, 17, 18, 19, 20),
    )


# --------------------------------------------------------------------------
# Classificateur : gabarits de gestes -> score (confiance) par geste
# --------------------------------------------------------------------------
# Gabarits (pouce, index, majeur, annulaire, auriculaire) : 1 = tendu, 0 = replié.
TEMPLATES = {
    "OPEN":  (1, 1, 1, 1, 1),
    "POINT": (0, 1, 0, 0, 0),
    "TWO":   (0, 1, 1, 0, 0),
    "THREE": (0, 1, 1, 1, 0),
    "FIST":  (0, 0, 0, 0, 0),
    "THUMB": (1, 0, 0, 0, 0),
}
WEIGHTS = (0.75, 1.0, 1.0, 1.0, 1.0)  # le pouce est le doigt le plus bruité


def pinch_amount(pts):
    """Écart pouce-index normalisé (0 = collés)."""
    return dist(pts[4], pts[8]) / hand_size(pts)


def classify(pts):
    """Renvoie {geste: score} — probabilité de chaque geste pour cette main."""
    if pts is None:
        return {None: 1.0}
    probs = finger_probs(pts)
    hand = hand_size(pts)
    touch = pinch_amount(pts)
    thumb_p, index_p, middle_p, ring_p, pinky_p = probs
    scores = {}
    for g, template in TEMPLATES.items():
        total = 0.0
        wsum = 0.0
        for p, t, w in zip(probs, template, WEIGHTS):
            total += w * (p if t else (1.0 - p))
            wsum += w
        s = total / wsum
        # Garde-fous : un pouce ni franchement sorti ni franchement rentré
        # ne doit pas faire basculer entre THUMB et FIST.
        if g == "THUMB" and thumb_p < EXT_MIN:
            s *= 0.45
        if g == "FIST" and thumb_p > 1.0 - CURL_MAX:
            s *= 0.75
        scores[g] = s
    # Gestes « spéciaux » construits sur le contact pouce-index.
    if touch < PINCH_RATIO:
        pinch_ok = (index_p < 0.60 and thumb_p < 0.60
                    and middle_p < CURL_MAX and ring_p < CURL_MAX and pinky_p < CURL_MAX)
        f_ok = (middle_p > EXT_MIN and ring_p > EXT_MIN and pinky_p > EXT_MIN
                and index_p < 0.60 and thumb_p < 0.60)
        if pinch_ok:
            scores["PINCH"] = 0.6 * (1.0 - clamp01(touch / PINCH_RATIO)) \
                + 0.4 * (1.0 - index_p)
        if f_ok:
            scores["F"] = 0.5 * (1.0 - clamp01(touch / PINCH_RATIO)) \
                + 0.5 * (middle_p + ring_p + pinky_p) / 3.0
    return scores


# --------------------------------------------------------------------------
# Reconnaissance temporelle : lissage + hystérésis
# --------------------------------------------------------------------------
class GestureRecognizer:
    """Transforme un flux de scores par frame en geste courant stable.

    - lissage exponentiel des scores (anti-flicker) ;
    - hystérésis : changer de geste exige une avance nette (SWITCH_MARGIN)
      ET une confirmation sur 2 frames consécutives — la disparition de la
      main est, elle, immédiate ;
    - les scores lissés décroissent vite quand la main disparaît.
    """

    def __init__(self):
        self.smooth = {}
        self.current = None
        self._pending = None
        self._pending_n = 0

    def _labels(self):
        return set(self.smooth) | set(TEMPLATES) | {None}

    def update(self, scores, hand_seen, now):
        if hand_seen:
            for g, s in scores.items():
                prev = self.smooth.get(g, 0.0)
                self.smooth[g] = SCORE_DECAY * prev + (1.0 - SCORE_DECAY) * s
        else:
            for g in list(self.smooth):
                self.smooth[g] *= 0.80
                if self.smooth[g] < 0.02:
                    del self.smooth[g]
        self.smooth[None] = 0.34 if hand_seen else 1.0

        best = max(self._labels(), key=lambda g: self.smooth.get(g, 0.0))
        best_s = self.smooth.get(best, 0.0)
        if best_s < CONF_NONE:
            best = None
            best_s = self.smooth.get(None, 0.0)
        cur_s = self.smooth.get(self.current, 0.0)
        if best != self.current:
            if best == self._pending:
                self._pending_n += 1
            else:
                self._pending, self._pending_n = best, 1
            need = 1 if best is None else 2
            if self._pending_n >= need and (best is None or best_s >= cur_s + SWITCH_MARGIN):
                self.current = best
        else:
            self._pending = None
        return self.current, best_s

    def confidence(self, g):
        return self.smooth.get(g, 0.0)


# --------------------------------------------------------------------------
# Moteur d'interprétation : du geste stable à l'action
# --------------------------------------------------------------------------
class GestureEngine:
    """Applique la sémantique du mini-langage sur le geste reconnu.

    Renvoie (événement, progression 0..1) :
      - "click" / "double" / "right"      -> clics (un tir par entrée dans le geste)
      - "zoom+" / "zoom-"                 -> zoom continu tant que tenu
      - ("scroll", n)                     -> n crans de molette (n signé)
      - "pause" / "resume"                -> bascule par poing
    """

    def __init__(self):
        self.active = True
        self.armed = False
        self.cand = None
        self.cand_since = 0.0
        self.last_fire = -999.0
        self.last_seen = 0.0
        self.fist_latched = False
        self.fist_since = None       # début du poing courant (tolérant au flicker)
        self.last_fist_seen = 0.0    # dernière frame où le poing était vu
        self.click_latched = None    # geste clic déjà déclenché (edge-trigger)
        self.zoom_dir = 0            # +1 zoom avant, -1 arrière, 0 inactif
        self.scroll_y = None         # y de la main quand le scroll démarre
        self.scroll_accum = 0.0
        self.scroll_times = deque()  # (instant, |crans|) pour limiter le débit
        self.lockout_until = 0.0

    # -- scroll ------------------------------------------------------------
    def _scroll_update(self, y, now):
        """Cumule le déplacement vertical -> crans de molette (débit limité,
        dans les DEUX sens — la v3 écrêtait le scroll vers le bas)."""
        if self.scroll_y is None:
            self.scroll_y = y
            return 0
        dy = self.scroll_y - y  # main vers le haut = y diminue = défiler vers le haut
        if abs(dy) < SCROLL_DEADZONE:
            return 0
        self.scroll_y = y
        self.scroll_accum += dy
        steps = int(self.scroll_accum / SCROLL_STEP_PX)
        if steps == 0:
            return 0
        while self.scroll_times and now - self.scroll_times[0][0] > 1.0:
            self.scroll_times.popleft()
        used = sum(n for _, n in self.scroll_times)
        allow = SCROLL_MAX_PER_S - used
        if allow <= 0:
            return 0
        steps = max(-allow, min(allow, steps))
        self.scroll_accum = 0.0
        self.scroll_times.extend([(now, abs(steps))] * abs(steps))
        return steps

    # -- boucle ------------------------------------------------------------
    def update(self, g, conf, y, now):
        if g is None or conf < CONF_MIN or now < self.lockout_until:
            self.cand = None
            self.zoom_dir = 0
            self.scroll_y = None
            if self.fist_latched and now - self.last_fist_seen > FIST_GAP:
                self.fist_latched = False
            if now - self.last_seen > LOST_TIMEOUT:
                self.armed = False
            return None, 0.0

        self.last_seen = now
        if g != self.cand:
            self.cand, self.cand_since = g, now
            self.zoom_dir = 0
            self.scroll_y = None
        if g != self.click_latched:
            self.click_latched = None
        held = now - self.cand_since

        # Poing tenu : pause / reprise (prioritaire sur tout le reste).
        # Tolérant au flicker (THUMB/PINCH entre deux poings) : le chrono ne
        # repart à zéro que si le poing a réellement disparu > FIST_GAP.
        if g == "FIST":
            if self.fist_since is None or now - self.last_fist_seen > FIST_GAP:
                self.fist_since = now
                if self.last_fist_seen and now - self.last_fist_seen > FIST_GAP:
                    self.fist_latched = False   # vraie sortie du poing
            self.last_fist_seen = now
            if self.fist_latched:
                return None, 0.0
            held_fist = now - self.fist_since
            if held_fist >= PAUSE_HOLD:
                self.active = not self.active
                self.armed = False
                self.fist_latched = True
                self.lockout_until = now + LOCKOUT_AFTER_PAUSE
                return ("resume" if self.active else "pause"), 0.0
            return None, held_fist / PAUSE_HOLD
        if self.fist_latched and now - self.last_fist_seen > FIST_GAP:
            self.fist_latched = False   # le poing est réellement parti (> FIST_GAP)

        if not self.active:
            return None, 0.0

        # « Index seul » arme le système.
        if g == "POINT":
            if held >= ARM_HOLD:
                self.armed = True
            return None, 0.0

        # Gestes continus : armer, puis rester actifs tant que le geste tient.
        if self.armed and g in ("PINCH", "F", "THREE") and held >= HOLD_TIME:
            if self.zoom_dir == 0 and self.scroll_y is None:
                self.armed = False  # l'armement est consommé par le geste continu
            if g == "PINCH":
                self.zoom_dir = 1
            elif g == "F":
                self.zoom_dir = -1
            else:
                self.scroll_y = y

        if g == "PINCH" and self.zoom_dir == 1:
            return "zoom+", 0.0
        if g == "F" and self.zoom_dir == -1:
            return "zoom-", 0.0
        if g == "THREE" and self.scroll_y is not None:
            steps = self._scroll_update(y, now)
            if steps:
                return ("scroll", steps), 0.0
            return None, 0.0

        # Gestes ponctuels : clics — sans armement (gestes distinctifs),
        # un seul tir par « entrée » dans le geste (tenir ne spamme pas).
        if g in ("OPEN", "TWO", "THUMB") and self.click_latched != g:
            if held >= HOLD_TIME and now - self.last_fire >= COOLDOWN:
                self.click_latched = g
                self.last_fire = now
                return {"OPEN": "click", "TWO": "double", "THUMB": "right"}[g], 0.0
            return None, min(held / HOLD_TIME, 1.0)
        return None, 0.0


# --------------------------------------------------------------------------
# Détection de la résolution (Wayland friendly : DBus Mutter, puis DRM)
# --------------------------------------------------------------------------
def detect_screen():
    if SCREEN_W_OVERRIDE and SCREEN_H_OVERRIDE:
        return int(SCREEN_W_OVERRIDE), int(SCREEN_H_OVERRIDE)
    try:
        out = subprocess.run(
            ["gdbus", "call", "--session", "--dest", "org.gnome.Mutter.DisplayConfig",
             "--object-path", "/org/gnome/Mutter/DisplayConfig",
             "--method", "org.gnome.Mutter.DisplayConfig.GetCurrentState"],
            capture_output=True, text=True, timeout=3, check=True,
        ).stdout
        m = re.search(
            r"'(\d+)x(\d+)@[^']*',\s*(\d+),\s*(\d+),\s*[-\d.]+,\s*(\d+(?:\.\d+)?)"
            r",\s*\[[^\]]*\]\s*,\s*\{'is-current'", out)
        if m:
            w, h, scale = int(m.group(3)), int(m.group(4)), float(m.group(5))
            if w > 0 and h > 0 and scale > 0:
                return max(1, round(w / scale)), max(1, round(h / scale))
    except Exception:
        pass
    for mode_file in sorted(Path("/sys/class/drm").glob("card*-*/modes")):
        first = mode_file.read_text().splitlines()
        m = re.match(r"(\d+)x(\d+)", first[0]) if first else None
        if m:
            return int(m.group(1)), int(m.group(2))
    return 1920, 1080


# --------------------------------------------------------------------------
# Sortie écran : la loupe d'accessibilité de GNOME (zoom réel du bureau)
# --------------------------------------------------------------------------
class GnomeMagnifier:
    """Pilote la loupe GNOME via gsettings. Fonctionne sur X11 et Wayland."""

    KEY_ENABLED = ("org.gnome.desktop.a11y.applications", "screen-magnifier-enabled")
    KEY_FACTOR = ("org.gnome.desktop.a11y.magnifier", "magnification-factor")
    KEY_TRACKING = ("org.gnome.desktop.a11y.magnifier", "mouse-tracking-mode")

    def __init__(self):
        self.enabled = self._read_enabled()
        self.factor = self._read_factor()
        self._last_write = 0.0

    def _gset(self, key, value):
        subprocess.run(["gsettings", "set", key[0], key[1], value],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)

    def _gget(self, key):
        try:
            return subprocess.run(["gsettings", "get", key[0], key[1]],
                                  capture_output=True, text=True,
                                  timeout=3).stdout.strip()
        except Exception:
            return ""

    def _read_enabled(self):
        return "true" in self._gget(self.KEY_ENABLED)

    def _read_factor(self):
        m = re.search(r"\d+(?:\.\d+)?", self._gget(self.KEY_FACTOR))
        return float(m.group(0)) if m else 2.0

    def add(self, delta, now):
        """Ajuste le facteur de zoom ; active/désactive la loupe autour de 1.0."""
        new = max(ZOOM_MIN, min(ZOOM_MAX, self.factor + delta))
        if abs(new - self.factor) < 1e-4:
            return
        self.factor = new
        if now - self._last_write < 0.08:  # gsettings n'aime pas les rafales
            return
        self._last_write = now
        self._gset(self.KEY_FACTOR, f"{self.factor:.2f}")
        enabled = self._read_enabled()
        if self.factor > ZOOM_ENABLE_EPS and not enabled:
            self._gset(self.KEY_TRACKING, "'centered'")  # la loupe suit le curseur
            self._gset(self.KEY_ENABLED, "true")
        elif self.factor <= ZOOM_ENABLE_EPS and enabled:
            self._gset(self.KEY_ENABLED, "false")
        self.enabled = self.factor > ZOOM_ENABLE_EPS


# --------------------------------------------------------------------------
# Sortie souris : uinput (Wayland) ou pyautogui (X11)
# --------------------------------------------------------------------------
class UInputMouse:
    """Souris virtuelle ABS (tablet) via /dev/uinput : positionnement absolu,
    sans daemon, compatible GNOME Wayland. Verrouillée : le curseur bouge dans
    le thread d'affichage pendant que clics/scroll partent du thread de vision."""

    def __init__(self, screen_w, screen_h):
        try:
            from evdev import AbsInfo, UInput, UInputError, ecodes
        except ImportError as exc:
            raise SystemExit("Le paquet « evdev » manque. Dans le venv : pip install evdev") from exc
        caps = {
            ecodes.EV_KEY: [ecodes.BTN_LEFT, ecodes.BTN_RIGHT],
            ecodes.EV_REL: [ecodes.REL_WHEEL],
            ecodes.EV_ABS: [
                (ecodes.ABS_X, AbsInfo(0, 0, screen_w - 1, 0, 0, 25)),
                (ecodes.ABS_Y, AbsInfo(0, 0, screen_h - 1, 0, 0, 25)),
            ],
        }
        try:
            self.ui = UInput(caps, name="geste-souris-v4")
        except (UInputError, OSError) as exc:
            raise SystemExit(
                "Acces a /dev/uinput refuse (souris virtuelle impossible).\n"
                "Lancez une fois :\n"
                "  sudo gpasswd -a $USER input\n"
                "puis deconnectez/reconnectez votre session, et relancez.\n"
                f"Details : {exc}"
            ) from exc
        self._pos = (screen_w // 2, screen_h // 2)
        self._write = self.ui.write
        self._syn = self.ui.syn
        self._lock = threading.Lock()

    def position(self):
        with self._lock:
            return self._pos

    def move_to(self, x, y):
        from evdev import ecodes
        with self._lock:
            if (x, y) == self._pos:
                return
            self._pos = (x, y)
            self._write(ecodes.EV_ABS, ecodes.ABS_X, x)
            self._write(ecodes.EV_ABS, ecodes.ABS_Y, y)
            self._syn()

    def _button(self, code, press):
        from evdev import ecodes
        with self._lock:
            self._write(ecodes.EV_KEY, code, 1 if press else 0)
            self._syn()

    def click(self, double=False, right=False):
        from evdev import ecodes
        code = ecodes.BTN_RIGHT if right else ecodes.BTN_LEFT
        for _ in range(2 if double else 1):
            self._button(code, True)
            time.sleep(0.012)
            self._button(code, False)
            time.sleep(0.06 if double else 0.03)

    def scroll(self, steps):
        from evdev import ecodes
        with self._lock:
            for _ in range(abs(steps)):
                self._write(ecodes.EV_REL, ecodes.REL_WHEEL, 1 if steps > 0 else -1)
                self._syn()
                time.sleep(0.01)

    def close(self):
        self.ui.close()


class PyAutoGuiMouse:
    """Session X11 : pyautogui, comme la v2."""

    def __init__(self):
        try:
            import pyautogui
        except ImportError as exc:
            raise SystemExit("Le paquet « pyautogui » manque. Dans le venv : pip install pyautogui") from exc
        pyautogui.PAUSE = 0
        pyautogui.FAILSAFE = True
        self._mod = pyautogui

    def position(self):
        return self._mod.position()

    def move_to(self, x, y):
        self._mod.moveTo(x, y)

    def click(self, double=False, right=False):
        if double:
            self._mod.doubleClick()
        elif right:
            self._mod.rightClick()
        else:
            self._mod.click()

    def scroll(self, steps):
        self._mod.scroll(steps * 40)

    def close(self):
        pass


def make_mouse(screen_w, screen_h):
    session = os.environ.get("XDG_SESSION_TYPE", "")
    if session == "wayland" or "DISPLAY" not in os.environ:
        return UInputMouse(screen_w, screen_h)
    return PyAutoGuiMouse()


# --------------------------------------------------------------------------
# Modèle
# --------------------------------------------------------------------------
def ensure_model():
    if MODEL_PATH.exists():
        return
    print("Téléchargement du modèle de détection des mains (une seule fois)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as exc:
        raise SystemExit(
            f"Impossible de télécharger le modèle : {exc}\n"
            f"Téléchargez-le manuellement depuis :\n{MODEL_URL}\n"
            f"et placez-le ici : {MODEL_PATH}"
        )


def make_landmarker(mode=vision.RunningMode.IMAGE):
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mode,
        num_hands=1,
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    return vision.HandLandmarker.create_from_options(options)


GAMMA_DARK = 0.5  # luminosité d'appoint (gamma < 1 = éclaircit)


class HandDetector:
    """Détection de main à deux étages : suivi rapide, puis recherche.

    Étage 1 (temps réel) : landmarker en mode VIDEO — une main déjà vue est
    SUIVIE d'une frame à l'autre sans redétecter la paume (~75 ms).
    Étage 2 (recherche) : landmarker en mode IMAGE sur plusieurs variantes
    (échelles, éclaircissement gamma) — seulement à l'acquisition ou quand
    le suivi échoue, et espacé d'une frame sur trois pour préserver le CPU.
    La variante qui réussit est mémorisée et réessayée en premier.
    """

    SCALES = (0.5, 1.0, 0.25)  # l'échelle rapide (0.5) d'abord : fps en temps réel

    def __init__(self, landmarker_image, landmarker_video=None):
        self.landmarker = landmarker_image
        self.landmarker_video = landmarker_video   # None -> pas de suivi vidéo
        self._preferred = (False, 0.5)   # (éclairci gamma ?, échelle)
        self._miss_streak = 0
        self.last_variant = "?"          # variante de la dernière détection
        self.last_ms = 0.0               # durée de la dernière recherche (ms)
        self._video_ts = int(time.time() * 1000)

    @staticmethod
    def _gamma(im):
        return np.clip((im / 255.0) ** GAMMA_DARK * 255.0, 0, 255).astype(np.uint8)

    def _try(self, im):
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        return res.hand_landmarks[0] if res.hand_landmarks else None

    def _try_video(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._video_ts += 33  # horloge monotone ~30 fps pour le mode VIDEO
        res = self.landmarker_video.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self._video_ts)
        return res.hand_landmarks[0] if res.hand_landmarks else None

    def detect(self, frame, extended=None, allow_video=True):
        """Landmarks normalisés (0..1) dans le repère du frame original, ou None."""
        t_search = time.time()
        search_due = extended or (self._miss_streak >= 2 and self._miss_streak % 3 == 0)

        # Étage 1 : suivi vidéo (le moins cher, tourne à chaque frame).
        if allow_video and self.landmarker_video is not None:
            lm = self._try_video(frame)
            if lm is not None:
                self._preferred = (False, 0.5)
                self._miss_streak = 0
                self.last_variant = "video"
                self.last_ms = (time.time() - t_search) * 1000.0
                return [(p.x, p.y) for p in lm]
            if self._miss_streak > 2 and not search_due:
                # La recherche d'images n'apporte rien de plus que la
                # redétection vidéo déjà faite : on économise le CPU.
                self._miss_streak += 1
                self.last_variant = "aucune"
                self.last_ms = (time.time() - t_search) * 1000.0
                return None

        # Étage 2 : recherche par variantes (acquisition, perte, main sombre).
        if extended is None:
            extended = search_due
        pref = self._preferred
        if extended:
            variants = [(g, s) for g in (False, True) for s in self.SCALES]
            variants.sort(key=lambda v: v != pref)
        elif self._miss_streak > 8:
            variants = [pref]
        else:
            fallback = (False, self.SCALES[1])
            variants = [pref] + ([fallback] if fallback != pref else [])

        for gamma, scale in variants:
            im = frame
            if gamma:
                im = self._gamma(im)
            if scale != 1.0:
                im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            lm = self._try(im)
            if lm is not None:
                pts = [(p.x * scale, p.y * scale) for p in lm]
                self._preferred = (gamma, scale)
                self._miss_streak = 0
                self.last_variant = f"{'gamma+' if gamma else ''}x{scale}"
                self.last_ms = (time.time() - t_search) * 1000.0
                return pts
        self._miss_streak += 1
        self.last_variant = "aucune"
        self.last_ms = (time.time() - t_search) * 1000.0
        return None


# --------------------------------------------------------------------------
# Banc de test : classer des images fixes
# --------------------------------------------------------------------------
def expected_gesture(path):
    name = path.name.lower()
    if "pouce" in name:
        return "THUMB"
    if "deux" in name:
        return "TWO"
    if "main_entiere" in name or "5 doigts" in name:
        return "OPEN"
    if "main_en_point" in name:
        return "FIST"      # « main en poing »
    if "index" in name:
        return "POINT"
    return None


def run_test_images(paths, log):
    ensure_model()
    detector = HandDetector(make_landmarker())
    ok_all = True
    passed = failed = 0
    print(f"{'image':<46}{'attendu':<8}{'reconnu':<8}{'conf':>5}   prob. doigts (p i m r a)")
    print("-" * 108)
    for p in paths:
        record = {"file": p.name}
        img = cv2.imread(str(p))
        if img is None:
            print(f"{p.name:<46}{'?':<8}LECTURE IMPOSSIBLE")
            record["error"] = "lecture impossible"
            log.write("image", **record)
            ok_all = False
            failed += 1
            continue
        exp = expected_gesture(p)
        record["expected"] = exp
        pts_norm = detector.detect(img, extended=True)
        record["detection_variant"] = detector.last_variant
        if pts_norm is None:
            print(f"{p.name:<46}{exp or '?':<8}{'AUCUNE MAIN':<8}")
            record["detected"] = "AUCUNE MAIN"
            log.write("image", **record)
            ok_all = False
            failed += 1
            continue
        h, w = img.shape[:2]
        pts = [(x * w, y * h) for x, y in pts_norm]
        scores = classify(pts)
        best = max(scores, key=scores.get)
        conf = scores[best]
        probs = finger_probs(pts)
        probs_txt = " ".join(f"{p:.2f}" for p in probs)
        verdict = "OK" if exp in (None, best) else "ECHEC"
        if verdict == "ECHEC":
            ok_all = False
            failed += 1
        else:
            passed += 1
        runner_up = sorted((s for g, s in scores.items() if g != best), reverse=True)
        margin = f"+{conf - runner_up[0]:.2f}" if runner_up else ""
        record.update({
            "detected": best, "conf": round(conf, 4),
            "scores": {_gesture_key(g): _jval(s) for g, s in scores.items()},
            "finger_probs": [_jval(p) for p in probs],
            "landmarks": [[_jval(x), _jval(y)] for x, y in pts_norm],
            "verdict": verdict,
        })
        log.write("image", **record)
        print(f"{p.name:<46}{exp or '?':<8}{best:<8}{conf:>5.2f}   {probs_txt}   {verdict} {margin}")
    detector.landmarker.close()
    print("-" * 108)
    verdict_txt = "SUCCES" if ok_all else "ECHEC"
    print("BANC DE TEST :", verdict_txt)
    log.close(summary={"kind": "test", "verdict": verdict_txt,
                       "passed": passed, "failed": failed,
                       "images": len(paths)})
    return 0 if ok_all else 1

# --------------------------------------------------------------------------
# Rejeu hors-ligne : faire tourner tout le pipeline sur une vidéo
# --------------------------------------------------------------------------
def run_replay(video_path, log):
    """Fait tourner détection + classification + interprétation sur une vidéo,
    sans souris ni loupe (à sec). Horloge = celle de la vidéo : les durées
    (HOLD_TIME, cooldowns) se comportent comme en temps réel. Journalise tout :
    per-frame, changements d'état, événements, résumé."""
    ensure_model()
    landmarker_img = make_landmarker()
    landmarker_vid = make_landmarker(vision.RunningMode.VIDEO)
    detector = HandDetector(landmarker_img, landmarker_vid)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Vidéo illisible : {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    log.write("setup", video=video_path.name, fps=fps, frames=total)

    recognizer = GestureRecognizer()
    engine = GestureEngine()
    zoom_factor = 1.0
    counts = {}
    events = []
    switches = 0
    prev_g = None
    detected = 0
    idx = 0
    t_wall0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        now = idx / fps  # horloge de la vidéo
        pts_norm = detector.detect(frame)
        if pts_norm is not None:
            detected += 1
            pts = pts_norm
        else:
            pts = None
        scores = classify(pts)
        g, conf = recognizer.update(scores, pts is not None, now)
        event, _ = engine.update(
            g, conf, palm_center(pts)[1] if pts else None, now)

        if prev_g != g:
            switches += 1
            log.write("state", gesture=_gesture_key(g), conf=_jval(conf),
                      active=engine.active, armed=engine.armed)
            prev_g = g
        counts[g] = counts.get(g, 0) + 1
        log.write("frame", gesture=_gesture_key(g), conf=_jval(conf),
                  variant=detector.last_variant, infer_ms=round(detector.last_ms, 1))

        if event:
            if event == "zoom+":
                zoom_factor = min(ZOOM_MAX, zoom_factor + ZOOM_RATE / fps)
                events.append((now, "zoom+"))
                log.write("event", action="zoom+")
            elif event == "zoom-":
                zoom_factor = max(ZOOM_MIN, zoom_factor - ZOOM_RATE / fps)
                events.append((now, "zoom-"))
                log.write("event", action="zoom-")
            else:
                name = event[0] if isinstance(event, tuple) else event
                detail = f" x{event[1]}" if isinstance(event, tuple) else ""
                events.append((now, name + detail))
                log.write("event", action=name,
                          **({"steps": event[1]} if isinstance(event, tuple) else {}))
        idx += 1
    wall = time.time() - t_wall0
    cap.release()
    landmarker_img.close()
    landmarker_vid.close()

    print(f"Vidéo : {idx} frames @ {fps:.0f} fps | rejeté en {wall:.0f} s "
          f"(≈ {idx / max(wall, 1e-6):.1f} fps de traitement)")
    print(f"Main détectée : {detected}/{idx} frames ({100.0 * detected / max(idx, 1):.0f} %)")
    print(f"Changements de geste : {switches} ({switches / max(idx / fps, 1e-6):.1f} /s)")
    hist = ", ".join(f"{_gesture_key(g)}={n}" for g, n in
                     sorted(counts.items(), key=lambda kv: -kv[1]))
    print(f"Répartition (frames) : {hist}")
    print(f"Événements produits : {len(events)}")
    for t, name in events[:40]:
        print(f"  {t:6.2f} s  {name}")
    if len(events) > 40:
        print(f"  ... (+{len(events) - 40})")
    log.close(summary={"kind": "replay", "frames": idx, "detected": detected,
                       "switches": switches,
                       "events": {_gesture_key(g): n for g, n in counts.items()},
                       "n_events": len(events), "wall_s": round(wall, 1)})
    return 0


# --------------------------------------------------------------------------
# Programme principal (temps réel)
# --------------------------------------------------------------------------
def run_live(camera_index, log):
    ensure_model()
    screen_w, screen_h = detect_screen()
    log.write("setup", screen=f"{screen_w}x{screen_h}", camera=camera_index)
    mouse = make_mouse(screen_w, screen_h)
    log.write("setup", mouse=type(mouse).__name__)
    print(f"Écran {screen_w}x{screen_h} | souris : {type(mouse).__name__}")
    print(f"Contrôle par gestes v{VERSION} — « q » dans la fenêtre pour quitter.\n{GESTURE_TABLE}\n")

    worker = GestureWorker(camera_index, screen_w, screen_h, mouse, log)
    worker.start()
    cur_x, cur_y = mouse.position()
    tgt = (float(cur_x), float(cur_y))
    tgt_vel = [0.0, 0.0]      # vitesse de la main (px/s), extrapolée entre mesures
    tgt_since = time.time()
    prev_loop = time.time()
    stop_reason = "q"
    try:
        while True:
            now = time.time()
            dt_loop = min(max(now - prev_loop, 1e-3), 0.1)
            prev_loop = now

            frame = worker.frame
            if frame is not None:
                cv2.imshow(WINDOW_TITLE, frame)

            # Le curseur court à la cadence de l'affichage (~200 fps) vers la
            # cible publiée par le thread de vision (~12 mesures/s) : la cible
            # est déjà dé-bruitée par One-Euro, sa vitesse filtrée extrapole
            # le mouvement entre deux mesures (amortie), puis rattrapage
            # exponentiel EN TEMPS — mouvement continu et stable.
            t = worker.target
            if t is not None and (t[0], t[1]) != (tgt[0], tgt[1]):
                tgt = (float(t[0]), float(t[1]))
                tgt_vel[0], tgt_vel[1] = worker.target_vel
                tgt_since = now
            tgt_vel[0] *= math.exp(-dt_loop / 0.09)  # la vitesse s'éteint si la main s'arrête
            tgt_vel[1] *= math.exp(-dt_loop / 0.09)
            age = now - tgt_since
            if age < EXTRAP_MAX:
                decay = 1.0 - age / EXTRAP_MAX
                gx = tgt[0] + tgt_vel[0] * age * decay
                gy = tgt[1] + tgt_vel[1] * age * decay
            else:
                gx, gy = tgt
            alpha = 1.0 - math.exp(-dt_loop / CURSOR_TAU)
            cur_x += (gx - cur_x) * alpha
            cur_y += (gy - cur_y) * alpha
            mouse.move_to(int(cur_x), int(cur_y))

            if worker.error is not None:
                stop_reason = f"erreur: {worker.error}"
                break
            if cv2.waitKey(1) & 0xFF == ord("q"):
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
        if worker.error and worker.error not in ("webcam_perdue",):
            print(f"Erreur : {worker.error}")


WINDOW_TITLE = "Controle par gestes v4 (q pour quitter)"


class OneEuroFilter:
    """Filtre One-Euro (Casiez 2012) : lissage fort quand la main est stable
    (supprime le tremblement), lissage faible quand elle bouge vite (pas de
    latence perçue). Renvoie (position filtrée, vitesse filtrée px/s)."""

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x = None
        self.dx = 0.0
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.t = float(x), t
            return self.x, 0.0
        dt = max(t - self.t, 1e-3)
        self.t = t
        dx_raw = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx_raw + (1.0 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1.0 - a) * self.x
        return self.x, self.dx


class GestureWorker(threading.Thread):
    """Capture + inférence + décisions dans un thread dédié.

    L'inférence coûte ~100 ms sur un CPU modeste : elle tourne en arrière-plan
    pendant que le thread d'affichage garde la fenêtre fluide et déplace le
    curseur à la cadence caméra. Les actions (clics, zoom, scroll) sont
    exécutées ici ; le curseur est déplacé par le thread principal.
    """

    def __init__(self, camera_index, screen_w, screen_h, mouse, log):
        super().__init__(daemon=True)
        self.camera_index = camera_index
        self.screen_w, self.screen_h = screen_w, screen_h
        self.mouse = mouse
        self.log = log
        self.frame = None      # dernier frame annoté (lecture seule côté IHM)
        self.target = None     # cible du curseur, filtrée One-Euro (coords écran)
        self.target_vel = (0.0, 0.0)  # vitesse filtrée de la cible (px/s)
        self.target_raw = None  # cible brute (diagnostic, journalisée)
        self.error = None
        self._stop_evt = threading.Event()
        self._closeables = []

    def stop(self):
        self._stop_evt.set()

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
        landmarker_img = make_landmarker()
        landmarker_vid = make_landmarker(vision.RunningMode.VIDEO)
        detector = HandDetector(landmarker_img, landmarker_vid)
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise SystemExit(
                "Webcam introuvable. Essayez --camera 1, ou vérifiez `ls /dev/video*`."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        self._closeables = [cap.release, landmarker_img.close,
                            landmarker_vid.close, self.mouse.close]

        magnifier = GnomeMagnifier()
        engine = GestureEngine()
        recognizer = GestureRecognizer()
        smoothed = None  # landmarks filtrés (EMA), en coordonnées normalisées
        euro_x = OneEuroFilter(ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA)
        euro_y = OneEuroFilter(ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA)
        last_point_t = 0.0
        flash_text, flash_until = "", 0.0
        last_now = time.time()
        fps_ema = 0.0
        last_state = (None, None, None)   # (geste, actif, armé) déjà journalisé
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

            frame = cv2.flip(frame, 1)  # effet miroir : plus naturel
            h, w = frame.shape[:2]

            now = time.time()
            dt = max(now - last_now, 1e-3)
            last_now = now
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

            pts_norm = detector.detect(frame)
            if pts_norm is not None:
                raw = np.array(pts_norm)
                smoothed = raw if smoothed is None or smoothed.shape != raw.shape \
                    else LANDMARK_SMOOTHING * smoothed + (1.0 - LANDMARK_SMOOTHING) * raw
                pts = [(x * w, y * h) for x, y in smoothed]
            else:
                pts = None
                if detector._miss_streak >= 6:
                    log.write("detection_loss", streak=detector._miss_streak)

            scores = classify(pts)
            g, conf = recognizer.update(scores, pts is not None, now)

            event, progress = engine.update(
                g, conf, palm_center(pts)[1] if pts else None, now)

            # Journal : changement de variante de détection (éclairage, distance...)
            if detector.last_variant != last_variant_logged:
                last_variant_logged = detector.last_variant
                log.write("detection_variant", variant=last_variant_logged)

            # Journal : changement d'état (geste reconnu, pause, armement)
            state = (g, engine.active, engine.armed)
            if state != last_state:
                last_state = state
                log.write("state", gesture=_gesture_key(g), conf=_jval(conf),
                          active=engine.active, armed=engine.armed)

            # Journal : battement périodique (trace de stabilité / flicker)
            if now - last_heartbeat >= 0.5:
                last_heartbeat = now
                log.write("heartbeat", gesture=_gesture_key(g), conf=_jval(conf),
                          fps=round(fps_ema, 1), variant=detector.last_variant,
                          cap_ms=round(cap_ms, 1), infer_ms=round(detector.last_ms, 1))

            # --- Cible du curseur : base de l'index quand on montre « index seul ».
            # Le point BRUT (non EMA) passe dans One-Euro : lissage fort à
            # l'arrêt, faible en mouvement — fluide sans tremblement ni latence.
            if pts and g == "POINT" and engine.active:
                rx = float(np.interp(raw[5][0], (MARGIN_X, 1 - MARGIN_X),
                                     (0, screen_w - 1)))
                ry = float(np.interp(raw[5][1], (MARGIN_Y, 1 - MARGIN_Y),
                                     (0, screen_h - 1)))
                if now - last_point_t > 0.5:          # reprise : filtres neufs
                    euro_x = OneEuroFilter(ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA)
                    euro_y = OneEuroFilter(ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA)
                last_point_t = now
                sx, vx = euro_x(rx, now)
                sy, vy = euro_y(ry, now)
                self.target_raw = (rx, ry)
                self.target = (sx, sy)
                self.target_vel = (vx, vy)
                log.write("cursor", raw_x=round(rx, 1), raw_y=round(ry, 1),
                          x=round(sx, 1), y=round(sy, 1),
                          vx=round(vx, 0), vy=round(vy, 0))

            # --- Événements ---
            if event == "click":
                self.mouse.click()
            elif event == "double":
                self.mouse.click(double=True)
            elif event == "right":
                self.mouse.click(right=True)
            elif event == "zoom+":
                magnifier.add(ZOOM_RATE * dt, now)
            elif event == "zoom-":
                magnifier.add(-ZOOM_RATE * dt, now)
            elif isinstance(event, tuple) and event[0] == "scroll":
                self.mouse.scroll(event[1])

            # Journal : actions déclenchées (clics ponctuels, scroll, bascule)
            if event and not (event in ("zoom+", "zoom-")):
                ev = event[0] if isinstance(event, tuple) else event
                rec = {"action": ev}
                if isinstance(event, tuple):
                    rec["steps"] = event[1]
                log.write("event", **rec)
            # Journal : zoom — un point par variation de facteur (pas par frame)
            if abs(magnifier.factor - last_factor) > 0.05:
                last_factor = magnifier.factor
                log.write("zoom", factor=_jval(magnifier.factor))

            if event and (event in LABELS or isinstance(event, tuple)):
                flash_text = event[0] if isinstance(event, tuple) else LABELS[event]
                flash_until = now + 0.8
                print(flash_text)

            # --- Annotation du frame (affiché tel quel par le thread principal) ---
            if pts:
                for x, y in pts:
                    cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 0), -1)
                cv2.circle(frame, (int(pts[5][0]), int(pts[5][1])), 8, (0, 200, 255), 2)
            x1, y1 = int(MARGIN_X * w), int(MARGIN_Y * h)
            x2, y2 = int((1 - MARGIN_X) * w), int((1 - MARGIN_Y) * h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 1)

            etat = "ACTIF" if engine.active else "EN PAUSE"
            armed = "arme" if engine.armed else "desarme"
            loupe = f" | loupe x{magnifier.factor:.1f}" if magnifier.enabled else ""
            color = (0, 200, 0) if engine.active else (0, 0, 255)
            cv2.putText(frame, f"{etat} | {GESTURE_NAMES[g]} {conf:.0%} | {armed}{loupe}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
            if progress > 0:
                cv2.rectangle(frame, (10, 40), (10 + int(180 * progress), 52), (0, 200, 255), -1)
                cv2.rectangle(frame, (10, 40), (190, 52), (255, 255, 255), 1)
            if now < flash_until:
                cv2.putText(frame, flash_text, (10, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            self.frame = frame


def acquire_single_instance():
    """Une seule session temps réel à la fois : deux instances se battraient
    pour la webcam et le CPU. Renvoie le handle de verrou (à garder vivant)."""
    lock_path = Path(__file__).resolve().parent / ".gestes_session.lock"
    fh = open(lock_path, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fh
    except OSError:
        fh.close()
        raise SystemExit(
            "Une session de contrôle par gestes est déjà en cours "
            "(fenêtre ouverte ou processus actif)."
        )


def main():
    cv2.setNumThreads(1)  # OpenCV en un thread : place au modèle de détection
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        prog="controle_gestes_v4",
        description=f"Contrôle du PC par gestes de la main, v{VERSION}.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Table des gestes :\n" + GESTURE_TABLE,
    )
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX,
                        help="indice de la webcam (défaut : 0)")
    parser.add_argument("--gestures", action="store_true",
                        help="afficher la table des gestes et quitter")
    parser.add_argument("--test-images", nargs="*", metavar="IMAGE",
                        help="classer des images fixes (sans argument : banc intégré)")
    parser.add_argument("--replay", metavar="VIDEO",
                        help="faire tourner le pipeline sur une vidéo, à sec")
    args = parser.parse_args()

    if args.gestures:
        print(f"Contrôle par gestes v{VERSION}\n{GESTURE_TABLE}")
        return 0
    if args.replay:
        vp = Path(args.replay)
        if not vp.exists():
            print(f"Vidéo introuvable : {vp}", file=sys.stderr)
            return 2
        log = SessionLog("replay")
        try:
            return run_replay(vp, log)
        except Exception as exc:
            log.error("main", exc)
            raise
        finally:
            log.close()
            if log.path:
                print(f"Journal : {log.path}")
    if args.test_images is not None:
        paths = [Path(p) for p in args.test_images] if args.test_images else \
            [here / name for name, _ in TEST_FIXTURES if (here / name).exists()]
        if not paths:
            print("Aucune image de test trouvée.", file=sys.stderr)
            return 2
        log = SessionLog("test")
        try:
            return run_test_images(paths, log)
        except Exception as exc:
            log.error("main", exc)
            raise
        finally:
            log.close()
            if log.path:
                print(f"Journal : {log.path}")
    log = SessionLog("live")
    try:
        lock = acquire_single_instance()
        run_live(args.camera, log)
        return 0
    except Exception as exc:
        log.error("main", exc)
        raise
    finally:
        log.close()
        if log.path:
            print(f"Journal : {log.path}")


if __name__ == "__main__":
    sys.exit(main())
