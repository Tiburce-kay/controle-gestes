"""Reconnaissance temporelle : du score par frame au geste courant stable."""

from . import config
from .classifier import TEMPLATES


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
        """Intègre les scores d'une frame. Renvoie (geste courant, confiance)."""
        decay = config.SCORE_DECAY
        if hand_seen:
            for g, s in scores.items():
                prev = self.smooth.get(g, 0.0)
                self.smooth[g] = decay * prev + (1.0 - decay) * s
        else:
            for g in list(self.smooth):
                self.smooth[g] *= 0.80
                if self.smooth[g] < 0.02:
                    del self.smooth[g]
        self.smooth[None] = 0.34 if hand_seen else 1.0

        best = max(self._labels(), key=lambda g: self.smooth.get(g, 0.0))
        best_s = self.smooth.get(best, 0.0)
        if best_s < config.CONF_NONE:
            best = None
            best_s = self.smooth.get(None, 0.0)
        cur_s = self.smooth.get(self.current, 0.0)
        if best != self.current:
            if best == self._pending:
                self._pending_n += 1
            else:
                self._pending, self._pending_n = best, 1
            need = 1 if best is None else 2
            if self._pending_n >= need and (best is None or best_s >= cur_s + config.SWITCH_MARGIN):
                self.current = best
        else:
            self._pending = None
        return self.current, best_s

    def confidence(self, g):
        return self.smooth.get(g, 0.0)
