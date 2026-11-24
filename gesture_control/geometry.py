"""Outils géométriques invariants par rotation (distances et angles).

Les points sont des tuples (x, y). Les indices suivent les 21 repères
MediaPipe : 0 = poignet, 4 = pointe du pouce, 8 = pointe de l'index, etc.
"""

import math


def clamp01(x):
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def angle_at(a, b, c):
    """Angle (degrés) au sommet b formé par les segments b->a et b->c.

    Renvoie None si un des segments est dégénéré (longueur quasi nulle).
    """
    abx, aby = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    na = math.hypot(abx, aby)
    nc = math.hypot(bcx, bcy)
    if na < 1e-6 or nc < 1e-6:
        return None
    cos = (abx * bcx + aby * bcy) / (na * nc)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def hand_size(pts):
    """Taille de référence de la main : poignet -> base du majeur."""
    return dist(pts[0], pts[9]) or 1e-6


def palm_center(pts):
    return (
        (pts[5][0] + pts[9][0] + pts[13][0] + pts[17][0]) / 4.0,
        (pts[5][1] + pts[9][1] + pts[13][1] + pts[17][1]) / 4.0,
    )
