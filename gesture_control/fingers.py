"""Estimation de l'extension des doigts : des probabilités, pas des booléens.

L'extension est déduite des angles d'articulation (PIP/DIP) combinés à des
ratios de distance — insensible à la rotation et à l'inclinaison de la main.
"""

from .geometry import angle_at, clamp01, dist, hand_size, palm_center

# (MCP, PIP, DIP, pointe) pour index, majeur, annulaire, auriculaire
FINGER_JOINTS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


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
    return (thumb_ext_prob(pts),) + tuple(finger_ext_prob(pts, *j) for j in FINGER_JOINTS)
