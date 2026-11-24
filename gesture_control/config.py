"""Réglages du contrôle par gestes.

Toutes les constantes réglables sont ici. Les autres modules les lisent au
moment de l'appel (``config.NOM``) : un fichier de configuration chargé au
démarrage (voir :func:`load_file`) s'applique donc partout.

Les valeurs par défaut sont celles de la v4, calibrées sur un usage réel.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

VERSION = "5.0"

# --------------------------------------------------------------------------
# Caméra et zone active
# --------------------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_W, FRAME_H = 640, 480
MIRROR = True                    # effet miroir (plus naturel face à la webcam)
MARGIN_X, MARGIN_Y = 0.20, 0.20  # zone active : 20 % de marge à chaque bord

# --------------------------------------------------------------------------
# Curseur (lissage One-Euro + rattrapage temporel)
# --------------------------------------------------------------------------
CURSOR_TAU = 0.10            # constante de temps du rattrapage du curseur (s)
EXTRAP_MAX = 0.16            # extrapolation de vitesse max entre deux mesures (s)
ONE_EURO_MIN_CUTOFF = 0.8    # Hz — lissage fort à l'arrêt (anti-tremblement)
ONE_EURO_BETA = 0.012        # px/s — ouverture du filtre en mouvement rapide
LANDMARK_SMOOTHING = 0.65    # EMA sur les landmarks (stabilise les angles)

# --------------------------------------------------------------------------
# Temporisations du moteur de gestes
# --------------------------------------------------------------------------
HOLD_TIME = 0.30             # durée du geste avant déclenchement (s)
ARM_HOLD = 0.15              # durée d'« index seul » pour armer (s)
COOLDOWN = 0.40              # délai minimal entre deux clics (s)
PAUSE_HOLD = 1.0             # durée du poing pour pause / reprise (s)
FIST_GAP = 0.5               # coupure de poing tolérée (flicker) sans reset du chrono
LOST_TIMEOUT = 0.5           # main perdue depuis plus longtemps -> désarmement
LOCKOUT_AFTER_PAUSE = 0.6    # verrou après pause/reprise (s)

# --------------------------------------------------------------------------
# Reconnaissance (scores lissés + hystérésis)
# --------------------------------------------------------------------------
SCORE_DECAY = 0.50           # poids de l'historique dans le score lissé (0..1)
CONF_MIN = 0.55              # confiance minimale pour qu'un geste soit interprété
SWITCH_MARGIN = 0.08         # écart de score exigé pour changer de geste courant
CONF_NONE = 0.34             # en dessous de ce score lissé -> « aucune main »

# --------------------------------------------------------------------------
# Classification des doigts
# --------------------------------------------------------------------------
PINCH_RATIO = 0.30           # pouce-index « collés » si dist / taille de main < seuil
CURL_MAX = 0.45              # doigt « replié » si probabilité d'extension <
EXT_MIN = 0.55               # doigt « tendu » si probabilité d'extension >

# --------------------------------------------------------------------------
# Zoom (loupe d'accessibilité)
# --------------------------------------------------------------------------
ZOOM_RATE = 0.9              # facteur de zoom gagné par seconde de geste tenu
ZOOM_MIN, ZOOM_MAX = 1.0, 8.0
ZOOM_ENABLE_EPS = 1.05       # au-dessus de ce facteur la loupe est active

# --------------------------------------------------------------------------
# Défilement
# --------------------------------------------------------------------------
SCROLL_STEP_PX = 26.0        # déplacement vertical de la main pour un cran de molette
SCROLL_DEADZONE = 6.0        # px de la main ignorés (tremblements)
SCROLL_MAX_PER_S = 14        # crans de molette max par seconde (dans chaque sens)
SCROLL_INVERT = False        # True : main vers le haut = défiler vers le bas

# --------------------------------------------------------------------------
# Écran (None = détection automatique)
# --------------------------------------------------------------------------
SCREEN_W_OVERRIDE, SCREEN_H_OVERRIDE = None, None

# --------------------------------------------------------------------------
# Correspondance geste -> action (remappable dans le fichier de config)
# Actions possibles : click, double, right, middle, zoom+, zoom-, scroll, none
# --------------------------------------------------------------------------
ACTIONS = {
    "OPEN": "click",
    "TWO": "double",
    "THUMB": "right",
    "PINCH": "zoom+",
    "F": "zoom-",
    "THREE": "scroll",
}

# --------------------------------------------------------------------------
# Emplacements des données (XDG, surchargeables par variable d'environnement)
# --------------------------------------------------------------------------
def _xdg(var, default):
    return Path(os.environ.get(var) or Path.home() / default)


DATA_DIR = Path(os.environ.get("CONTROLE_GESTES_DIR")
                or _xdg("XDG_DATA_HOME", ".local/share") / "controle-gestes")
MODEL_PATH = DATA_DIR / "hand_landmarker.task"
LOG_DIR = DATA_DIR / "logs"
LOCK_PATH = DATA_DIR / "session.lock"
CONFIG_PATH = _xdg("XDG_CONFIG_HOME", ".config") / "controle-gestes" / "config.toml"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# --------------------------------------------------------------------------
# Libellés
# --------------------------------------------------------------------------
LABELS = {
    "click": "CLIC", "double": "DOUBLE-CLIC", "right": "CLIC DROIT",
    "middle": "CLIC MILIEU", "pause": "PAUSE", "resume": "REPRISE",
    "zoom+": "ZOOM AVANT", "zoom-": "ZOOM ARRIERE",
}
GESTURE_NAMES = {
    "POINT": "Index (curseur)", "TWO": "V", "OPEN": "Main ouverte",
    "THUMB": "Pouce", "FIST": "Poing", "THREE": "3 doigts",
    "PINCH": "Pince", "F": "F", "OTHER": "...", None: "Aucune main",
}

# Réglages qu'un fichier de configuration peut modifier (nom -> type attendu).
_TUNABLE = {
    name: type(value)
    for name, value in dict(globals()).items()
    if name.isupper() and isinstance(value, (int, float, bool))
    and name not in {"VERSION"}
}
_TUNABLE.update({"SCREEN_W_OVERRIDE": int, "SCREEN_H_OVERRIDE": int})

ACTION_NAMES = {"click", "double", "right", "middle", "zoom+", "zoom-", "scroll", "none"}


class ConfigError(ValueError):
    """Fichier de configuration invalide."""


def gesture_table():
    """Table des gestes, construite à partir de la correspondance courante."""
    desc = {
        "click": "clic simple", "double": "double-clic", "right": "clic droit",
        "middle": "clic milieu", "zoom+": "zoom avant", "zoom-": "zoom arrière",
        "scroll": "défilement (bouger la main verticalement)", "none": "(désactivé)",
    }
    rows = [("Index seul levé", "déplacer le curseur (arme zoom/scroll)")]
    shapes = {
        "OPEN": "Main ouverte (5 doigts)",
        "TWO": "Index + majeur levés (V)",
        "THUMB": "Pouce seul sorti",
        "THREE": "3 doigts (index, majeur, annulaire)",
        "PINCH": "Pince (pouce+index collés, reste fermé)",
        "F": "Lettre F (pouce+index collés, 3 tendus)",
    }
    for g, label in shapes.items():
        rows.append((label, desc.get(ACTIONS.get(g, "none"), ACTIONS.get(g, "none"))))
    rows.append(("Poing fermé tenu 1 seconde", "pause / reprise"))
    rows.append(("Touches h / p / q (fenêtre)", "aide / pause / quitter"))
    width = max(len(a) for a, _ in rows) + 3
    return "\n".join(f"{a} {'.' * (width - len(a))} {b}" for a, b in rows)


def load_file(path):
    """Applique un fichier TOML de configuration. Renvoie la liste des clés modifiées.

    Format ::

        [reglages]
        HOLD_TIME = 0.35
        SCROLL_INVERT = true

        [actions]
        OPEN = "click"
        THUMB = "middle"
    """
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Fichier de configuration introuvable : {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} : TOML invalide ({exc})") from exc

    unknown_sections = set(data) - {"reglages", "actions"}
    if unknown_sections:
        raise ConfigError(f"{path} : section(s) inconnue(s) : {', '.join(sorted(unknown_sections))}")

    changed = []
    g = globals()
    for key, value in data.get("reglages", {}).items():
        name = key.upper()
        if name not in _TUNABLE:
            raise ConfigError(f"{path} : réglage inconnu « {key} »")
        expected = _TUNABLE[name]
        if expected is bool and not isinstance(value, bool):
            raise ConfigError(f"{path} : « {key} » doit être true ou false")
        if expected in (int, float) and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ConfigError(f"{path} : « {key} » doit être un nombre")
        g[name] = int(value) if expected is int and name.endswith("_OVERRIDE") else (
            float(value) if expected is float else value)
        changed.append(name)

    for gesture, action in data.get("actions", {}).items():
        gname = gesture.upper()
        if gname not in ACTIONS:
            raise ConfigError(f"{path} : geste inconnu « {gesture} » "
                              f"(possibles : {', '.join(ACTIONS)})")
        if action not in ACTION_NAMES:
            raise ConfigError(f"{path} : action inconnue « {action} » "
                              f"(possibles : {', '.join(sorted(ACTION_NAMES))})")
        ACTIONS[gname] = action
        changed.append(f"actions.{gname}")
    return changed


def dump_defaults():
    """Fichier de configuration d'exemple, avec les valeurs courantes."""
    lines = ["# Configuration du contrôle par gestes",
             f"# Emplacement par défaut : {CONFIG_PATH}", "", "[reglages]"]
    g = globals()
    for name in _TUNABLE:
        value = g[name]
        if value is None:
            lines.append(f"# {name} = 1920")
        elif isinstance(value, bool):
            lines.append(f"{name} = {'true' if value else 'false'}")
        else:
            lines.append(f"{name} = {value}")
    lines += ["", "# Actions : click, double, right, middle, zoom+, zoom-, scroll, none", "[actions]"]
    lines += [f'{g_} = "{a}"' for g_, a in ACTIONS.items()]
    return "\n".join(lines) + "\n"
