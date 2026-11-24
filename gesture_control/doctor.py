"""Diagnostic de l'installation : chaque prérequis, avec la correction à appliquer.

N'allume pas la webcam : vérifie seulement la présence et les droits des périphériques.
"""

import glob
import grp
import importlib.util
import os
import platform
import pwd

from . import config
from .magnifier import gnome_magnifier_available

OK, WARN, FAIL = "OK", "ATTENTION", "ÉCHEC"

UDEV_RULE = ('KERNEL=="uinput", SUBSYSTEM=="misc", MODE="0660", GROUP="input", '
             'OPTIONS+="static_node=uinput"')


def _user_groups_configured():
    """Groupes de l'utilisateur dans /etc/group (pas seulement ceux de la session)."""
    user = pwd.getpwuid(os.getuid()).pw_name
    return {g.gr_name for g in grp.getgrall() if user in g.gr_mem}


def check_python():
    v = platform.python_version_tuple()
    ok = (int(v[0]), int(v[1])) >= (3, 11)
    return (OK if ok else FAIL), f"Python {platform.python_version()}", \
        None if ok else "Python 3.11 ou plus récent est requis."


def check_packages():
    missing = [p for p in ("mediapipe", "cv2", "numpy") if importlib.util.find_spec(p) is None]
    if missing:
        return FAIL, "paquets manquants : " + ", ".join(missing), "pip install -e ."
    return OK, "mediapipe, OpenCV, numpy présents", None


def check_model():
    if config.MODEL_PATH.exists():
        size = config.MODEL_PATH.stat().st_size / 1e6
        return OK, f"modèle présent ({size:.1f} Mo) : {config.MODEL_PATH}", None
    return WARN, "modèle absent", "Il sera téléchargé au premier lancement (~8 Mo, connexion requise)."


def check_webcam():
    devices = sorted(glob.glob("/dev/video*"))
    if not devices:
        return FAIL, "aucune webcam (/dev/video*)", "Branchez une webcam ou vérifiez le pilote."
    readable = [d for d in devices if os.access(d, os.R_OK | os.W_OK)]
    if not readable:
        return FAIL, f"webcam(s) sans droit d'accès : {', '.join(devices)}", \
            "Ajoutez-vous au groupe video : sudo gpasswd -a $USER video, puis reconnectez-vous."
    return OK, f"{len(devices)} périphérique(s) vidéo : {', '.join(devices)}", None


def session_type():
    return os.environ.get("XDG_SESSION_TYPE") or ("x11" if "DISPLAY" in os.environ else "inconnue")


def check_mouse_backend():
    session = session_type()
    if session != "wayland" and "DISPLAY" in os.environ:
        if importlib.util.find_spec("pyautogui") is None:
            return FAIL, f"session {session} : pyautogui manquant", "pip install -e '.[x11]'"
        return OK, f"session {session} : souris via pyautogui", None

    # Wayland (ou sans affichage X) : souris virtuelle par /dev/uinput
    if importlib.util.find_spec("evdev") is None:
        return FAIL, "evdev manquant (souris virtuelle Wayland)", "pip install -e ."
    if not os.path.exists("/dev/uinput"):
        return FAIL, "/dev/uinput absent", "Chargez le module : sudo modprobe uinput"
    if os.access("/dev/uinput", os.W_OK):
        return OK, f"session {session} : souris virtuelle via /dev/uinput (accès autorisé)", None

    st = os.stat("/dev/uinput")
    owner_group = grp.getgrgid(st.st_gid).gr_name
    configured = "input" in _user_groups_configured()
    in_session = "input" in {grp.getgrgid(g).gr_name for g in os.getgroups()}
    detail = f"/dev/uinput non accessible (groupe « {owner_group} », mode {oct(st.st_mode & 0o777)})"
    if not configured:
        fix = "sudo gpasswd -a $USER input, puis déconnexion / reconnexion."
    elif owner_group != "input":
        fix = ("Les droits de /dev/uinput ne sont pas appliqués : c'est un nœud créé au démarrage,\n"
               "la règle udev doit contenir OPTIONS+=\"static_node=uinput\". Par exemple :\n"
               f"  echo '{UDEV_RULE}' | sudo tee /etc/udev/rules.d/60-controle-gestes-uinput.rules\n"
               "  sudo udevadm control --reload && sudo modprobe uinput && sudo udevadm trigger --name-match=/dev/uinput")
    elif not in_session:
        fix = "Le groupe « input » n'est pas encore actif dans cette session : reconnectez-vous (ou utilisez lancer.sh)."
    else:
        fix = "Vérifiez les droits de /dev/uinput."
    return FAIL, detail, fix


def check_magnifier():
    if gnome_magnifier_available():
        return OK, "loupe GNOME disponible (zoom par gestes)", None
    return WARN, "loupe GNOME indisponible", "Les gestes de zoom seront ignorés (fonctionne sous GNOME)."


def check_config():
    path = config.CONFIG_PATH
    if not path.exists():
        return OK, f"configuration par défaut (aucun fichier {path})", None
    return OK, f"fichier de configuration : {path}", None


CHECKS = (
    ("Python", check_python),
    ("Paquets", check_packages),
    ("Modèle", check_model),
    ("Webcam", check_webcam),
    ("Souris", check_mouse_backend),
    ("Zoom", check_magnifier),
    ("Config", check_config),
)


def run_diagnostic():
    print(f"Diagnostic du contrôle par gestes v{config.VERSION} "
          f"(bureau : {os.environ.get('XDG_CURRENT_DESKTOP', '?')}, session : {session_type()})\n")
    worst = OK
    for name, check in CHECKS:
        try:
            status, detail, fix = check()
        except Exception as exc:  # un test qui plante ne doit pas masquer les autres
            status, detail, fix = FAIL, f"vérification impossible : {exc}", None
        print(f"  [{status:^9}] {name:<8} {detail}")
        if fix:
            print("              -> " + fix.replace("\n", "\n" + " " * 17))
        if status == FAIL or (status == WARN and worst == OK):
            worst = status
    print()
    print({OK: "Tout est prêt.", WARN: "Utilisable, avec des limites (voir ci-dessus).",
           FAIL: "Des corrections sont nécessaires (voir ci-dessus)."}[worst])
    return 1 if worst == FAIL else 0
