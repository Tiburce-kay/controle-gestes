"""Outils communs aux tests : mains synthétiques et isolation de la configuration."""

import copy
import math

import pytest

from gesture_control import config


@pytest.fixture(autouse=True)
def isolated_config():
    """Chaque test part de la configuration par défaut (le module est global)."""
    saved = {k: copy.deepcopy(v) for k, v in vars(config).items() if k.isupper()}
    yield
    for k, v in saved.items():
        setattr(config, k, v)


def _finger(base, direction, extended, length=1.0):
    """MCP, PIP, DIP, pointe d'un doigt. Replié : la pointe revient vers la paume."""
    dx, dy = direction
    mcp = base
    if extended:
        pip = (mcp[0] + 0.45 * length * dx, mcp[1] + 0.45 * length * dy)
        dip = (mcp[0] + 0.75 * length * dx, mcp[1] + 0.75 * length * dy)
        tip = (mcp[0] + 1.00 * length * dx, mcp[1] + 1.00 * length * dy)
    else:
        pip = (mcp[0] + 0.40 * length * dx, mcp[1] + 0.40 * length * dy)
        dip = (pip[0] + 0.05 * length, pip[1] + 0.30 * length)   # replié vers le poignet
        tip = (dip[0] - 0.02 * length, dip[1] + 0.25 * length)
    return [mcp, pip, dip, tip]


def make_hand(thumb=False, index=False, middle=False, ring=False, pinky=False,
              pinch=False, scale=100.0, origin=(320.0, 400.0)):
    """Main droite synthétique (21 repères MediaPipe), paume face à la caméra.

    Le poignet est en bas, les doigts vers le haut (y décroissant). ``pinch`` amène
    la pointe du pouce contre la pointe de l'index.
    """
    ox, oy = origin
    s = scale

    def P(x, y):
        return (ox + x * s, oy + y * s)

    wrist = P(0.0, 0.0)
    # Bases des doigts (MCP) : index, majeur, annulaire, auriculaire
    mcps = [P(-0.35, -1.0), P(-0.10, -1.05), P(0.15, -1.0), P(0.38, -0.9)]
    up = (0.0, -1.0)
    fingers = []
    for mcp, ext in zip(mcps, (index, middle, ring, pinky)):
        fingers.append(_finger(mcp, (up[0] * s, up[1] * s), ext))

    # Pouce : CMC, MCP, IP, pointe
    cmc = P(-0.30, -0.25)
    if thumb:
        mcp_t, ip_t, tip_t = P(-0.65, -0.45), P(-0.95, -0.60), P(-1.25, -0.75)
    else:  # replié contre la paume / l'index
        mcp_t, ip_t, tip_t = P(-0.45, -0.55), P(-0.30, -0.80), P(-0.15, -0.95)
    if pinch:
        tip_t = fingers[0][3]
        ip_t = (tip_t[0] - 0.12 * s, tip_t[1] + 0.12 * s)
    pts = [wrist, cmc, mcp_t, ip_t, tip_t]
    for f in fingers:
        pts.extend(f)
    assert len(pts) == 21
    return pts


@pytest.fixture
def hand():
    return make_hand


def angle(deg):
    return math.radians(deg)
