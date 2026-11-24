"""Filtre One-Euro (Casiez, Roussel et Vogel, CHI 2012)."""

import math


class OneEuroFilter:
    """Lissage fort quand le signal est stable (supprime le tremblement),
    faible quand il varie vite (pas de latence perçue).

    Appel : ``filtre(x, t)`` -> (position filtrée, vitesse filtrée par seconde).
    """

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x = None
        self.dx = 0.0
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.t = float(x), t
            return self.x, 0.0
        dt = max(t - self.t, 1e-3)
        self.t = t
        dx_raw = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx_raw + (1.0 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1.0 - a) * self.x
        return self.x, self.dx
