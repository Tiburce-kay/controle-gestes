"""Zoom : loupe d'accessibilité de GNOME, pilotée par gsettings.

Hors GNOME (ou sans gsettings), :func:`make_magnifier` renvoie une loupe
inactive : les gestes de zoom sont simplement ignorés, sans planter.
"""

import re
import shutil
import subprocess

from . import config

SCHEMA_APPS = "org.gnome.desktop.a11y.applications"
SCHEMA_MAG = "org.gnome.desktop.a11y.magnifier"


class NullMagnifier:
    """Loupe absente : aucun effet."""

    available = False
    enabled = False
    factor = 1.0

    def add(self, delta, now):
        pass

    def restore(self):
        pass


class GnomeMagnifier:
    """Pilote la loupe GNOME. Fonctionne sur X11 et Wayland."""

    available = True
    KEY_ENABLED = (SCHEMA_APPS, "screen-magnifier-enabled")
    # Noms réels des clés GNOME (la v4 utilisait « magnification-factor » et
    # « mouse-tracking-mode », qui n'existent pas : le facteur ne changeait jamais).
    KEY_FACTOR = (SCHEMA_MAG, "mag-factor")
    KEY_TRACKING = (SCHEMA_MAG, "mouse-tracking")

    def __init__(self):
        self.enabled = self._read_enabled()
        self.factor = self._read_factor()
        # État d'origine, rétabli à la sortie (ne pas laisser l'utilisateur zoomé)
        self._initial = (self.enabled, self.factor, self._gget(self.KEY_TRACKING))
        self._last_write = 0.0

    @staticmethod
    def _gset(key, value):
        try:
            subprocess.run(["gsettings", "set", key[0], key[1], value],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
        except (OSError, subprocess.SubprocessError):
            pass

    @staticmethod
    def _gget(key):
        try:
            return subprocess.run(["gsettings", "get", key[0], key[1]],
                                  capture_output=True, text=True, timeout=3).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    def _read_enabled(self):
        return "true" in self._gget(self.KEY_ENABLED)

    def _read_factor(self):
        m = re.search(r"\d+(?:\.\d+)?", self._gget(self.KEY_FACTOR))
        return float(m.group(0)) if m else 2.0

    def add(self, delta, now):
        """Ajuste le facteur de zoom ; active/désactive la loupe autour de 1.0."""
        new = max(config.ZOOM_MIN, min(config.ZOOM_MAX, self.factor + delta))
        if abs(new - self.factor) < 1e-4:
            return
        self.factor = new
        if now - self._last_write < 0.08:  # gsettings n'aime pas les rafales
            return
        self._last_write = now
        self._gset(self.KEY_FACTOR, f"{self.factor:.2f}")
        enabled = self._read_enabled()
        if self.factor > config.ZOOM_ENABLE_EPS and not enabled:
            self._gset(self.KEY_TRACKING, "'centered'")  # la loupe suit le curseur
            self._gset(self.KEY_ENABLED, "true")
        elif self.factor <= config.ZOOM_ENABLE_EPS and enabled:
            self._gset(self.KEY_ENABLED, "false")
        self.enabled = self.factor > config.ZOOM_ENABLE_EPS

    def restore(self):
        """Rétablit l'état de la loupe tel qu'il était au démarrage."""
        enabled, factor, tracking = self._initial
        self._gset(self.KEY_FACTOR, f"{factor:.2f}")
        if tracking:
            self._gset(self.KEY_TRACKING, tracking)
        self._gset(self.KEY_ENABLED, "true" if enabled else "false")


def gnome_magnifier_available():
    if shutil.which("gsettings") is None:
        return False
    try:
        r = subprocess.run(["gsettings", "list-keys", SCHEMA_MAG],
                           capture_output=True, text=True, timeout=3)
        keys = r.stdout.split()
        return r.returncode == 0 and "mag-factor" in keys and "mouse-tracking" in keys
    except (OSError, subprocess.SubprocessError):
        return False


def make_magnifier():
    if gnome_magnifier_available():
        return GnomeMagnifier()
    print("Loupe GNOME indisponible : les gestes de zoom seront ignorés.")
    return NullMagnifier()
