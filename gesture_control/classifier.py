"""Classificateur : chaque geste est un gabarit de doigts tendus/repliés.

Pour une main donnée, :func:`classify` renvoie un score (confiance) par geste.
"""

from . import config
from .fingers import finger_probs
from .geometry import clamp01, dist, hand_size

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


def template_score(probs, template):
    """Accord pondéré entre les probabilités des doigts et un gabarit (0..1)."""
    total = 0.0
    wsum = 0.0
    for p, t, w in zip(probs, template, WEIGHTS):
        total += w * (p if t else (1.0 - p))
        wsum += w
    return total / wsum


def classify(pts):
    """Renvoie {geste: score} — probabilité de chaque geste pour cette main.

    ``pts`` : 21 points (x, y) en pixels, ou None si aucune main.
    """
    if pts is None:
        return {None: 1.0}
    probs = finger_probs(pts)
    touch = pinch_amount(pts)
    thumb_p, index_p, middle_p, ring_p, pinky_p = probs
    curl_max, ext_min, pinch_ratio = config.CURL_MAX, config.EXT_MIN, config.PINCH_RATIO

    scores = {}
    for g, template in TEMPLATES.items():
        s = template_score(probs, template)
        # Garde-fous : un pouce ni franchement sorti ni franchement rentré
        # ne doit pas faire basculer entre THUMB et FIST.
        if g == "THUMB" and thumb_p < ext_min:
            s *= 0.45
        if g == "FIST" and thumb_p > 1.0 - curl_max:
            s *= 0.75
        scores[g] = s

    # Gestes « spéciaux » construits sur le contact pouce-index.
    if touch < pinch_ratio:
        closeness = 1.0 - clamp01(touch / pinch_ratio)
        pinch_ok = (index_p < 0.60 and thumb_p < 0.60
                    and middle_p < curl_max and ring_p < curl_max and pinky_p < curl_max)
        f_ok = (middle_p > ext_min and ring_p > ext_min and pinky_p > ext_min
                and index_p < 0.60 and thumb_p < 0.60)
        if pinch_ok:
            scores["PINCH"] = 0.6 * closeness + 0.4 * (1.0 - index_p)
        if f_ok:
            scores["F"] = 0.5 * closeness + 0.5 * (middle_p + ring_p + pinky_p) / 3.0
    return scores
