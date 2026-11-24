"""Détection de la résolution d'écran (compatible Wayland : DBus Mutter, puis DRM)."""

import re
import subprocess
from pathlib import Path

from . import config


def detect_screen():
    """Renvoie (largeur, hauteur) logiques de l'écran principal."""
    if config.SCREEN_W_OVERRIDE and config.SCREEN_H_OVERRIDE:
        return int(config.SCREEN_W_OVERRIDE), int(config.SCREEN_H_OVERRIDE)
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
        try:
            first = mode_file.read_text().splitlines()
        except OSError:
            continue
        m = re.match(r"(\d+)x(\d+)", first[0]) if first else None
        if m:
            return int(m.group(1)), int(m.group(2))
    return 1920, 1080
