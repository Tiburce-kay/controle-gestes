"""Sortie souris : uinput (Wayland, ou toute session sans X) ou pyautogui (X11)."""

import os
import threading
import time


class UInputMouse:
    """Souris virtuelle absolue (type tablette) via /dev/uinput : positionnement
    absolu, sans démon, compatible GNOME Wayland. Verrouillée : le curseur bouge
    dans le thread d'affichage pendant que clics et scroll partent du thread de vision."""

    def __init__(self, screen_w, screen_h):
        try:
            from evdev import AbsInfo, UInput, UInputError, ecodes
        except ImportError as exc:
            raise SystemExit("Le paquet « evdev » manque : pip install evdev") from exc
        self._ec = ecodes
        caps = {
            ecodes.EV_KEY: [ecodes.BTN_LEFT, ecodes.BTN_RIGHT, ecodes.BTN_MIDDLE],
            ecodes.EV_REL: [ecodes.REL_WHEEL],
            ecodes.EV_ABS: [
                (ecodes.ABS_X, AbsInfo(0, 0, screen_w - 1, 0, 0, 25)),
                (ecodes.ABS_Y, AbsInfo(0, 0, screen_h - 1, 0, 0, 25)),
            ],
        }
        try:
            self.ui = UInput(caps, name="controle-gestes-souris")
        except (UInputError, OSError) as exc:
            raise SystemExit(
                "Accès à /dev/uinput refusé (souris virtuelle impossible).\n"
                "Lancez une fois :\n"
                "  sudo gpasswd -a $USER input\n"
                "puis déconnectez/reconnectez votre session, et relancez.\n"
                f"Détails : {exc}"
            ) from exc
        self._pos = (screen_w // 2, screen_h // 2)
        self._lock = threading.Lock()
        self._buttons = {"left": ecodes.BTN_LEFT, "right": ecodes.BTN_RIGHT,
                         "middle": ecodes.BTN_MIDDLE}

    def position(self):
        with self._lock:
            return self._pos

    def move_to(self, x, y):
        ec = self._ec
        with self._lock:
            if (x, y) == self._pos:
                return
            self._pos = (x, y)
            self.ui.write(ec.EV_ABS, ec.ABS_X, x)
            self.ui.write(ec.EV_ABS, ec.ABS_Y, y)
            self.ui.syn()

    def _button(self, code, press):
        with self._lock:
            self.ui.write(self._ec.EV_KEY, code, 1 if press else 0)
            self.ui.syn()

    def click(self, button="left", double=False):
        code = self._buttons[button]
        for _ in range(2 if double else 1):
            self._button(code, True)
            time.sleep(0.012)
            self._button(code, False)
            time.sleep(0.06 if double else 0.03)

    def scroll(self, steps):
        ec = self._ec
        with self._lock:
            for _ in range(abs(steps)):
                self.ui.write(ec.EV_REL, ec.REL_WHEEL, 1 if steps > 0 else -1)
                self.ui.syn()
                time.sleep(0.01)

    def close(self):
        self.ui.close()


class PyAutoGuiMouse:
    """Session X11 : pyautogui."""

    def __init__(self):
        try:
            import pyautogui
        except ImportError as exc:
            raise SystemExit("Le paquet « pyautogui » manque : pip install pyautogui") from exc
        pyautogui.PAUSE = 0
        pyautogui.FAILSAFE = True
        self._mod = pyautogui

    def position(self):
        return self._mod.position()

    def move_to(self, x, y):
        self._mod.moveTo(x, y)

    def click(self, button="left", double=False):
        if double:
            self._mod.doubleClick(button=button)
        else:
            self._mod.click(button=button)

    def scroll(self, steps):
        self._mod.scroll(steps * 40)

    def close(self):
        pass


class NullMouse:
    """Aucune sortie : mode calibration (on observe sans piloter le PC)."""

    def __init__(self, screen_w=1920, screen_h=1080):
        self._pos = (screen_w // 2, screen_h // 2)

    def position(self):
        return self._pos

    def move_to(self, x, y):
        self._pos = (x, y)

    def click(self, button="left", double=False):
        pass

    def scroll(self, steps):
        pass

    def close(self):
        pass


def make_mouse(screen_w, screen_h):
    session = os.environ.get("XDG_SESSION_TYPE", "")
    if session == "wayland" or "DISPLAY" not in os.environ:
        return UInputMouse(screen_w, screen_h)
    return PyAutoGuiMouse()
