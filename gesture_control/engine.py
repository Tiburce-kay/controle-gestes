"""Moteur d'interprétation : du geste stable à l'action.

Gestes structurels (fixes) :
  POINT -> le curseur suit la main ; tenu ARM_HOLD, il « arme » les actions continues
  FIST  -> tenu PAUSE_HOLD : pause / reprise

Gestes remappables (``config.ACTIONS``), selon l'action associée :
  ponctuelle (click, double, right, middle) : un tir par entrée dans le geste,
      après HOLD_TIME, en respectant COOLDOWN ;
  continue (zoom+, zoom-, scroll) : exige un armement préalable par POINT,
      puis reste active tant que le geste est tenu ;
  none : ignoré.

:meth:`GestureEngine.update` renvoie (événement, progression 0..1), l'événement
étant l'une des chaînes d'action, ``("scroll", n)``, ``"pause"`` ou ``"resume"``.
"""

from collections import deque

from . import config

PONCTUAL = {"click", "double", "right", "middle"}
CONTINUOUS = {"zoom+", "zoom-", "scroll"}


class GestureEngine:
    def __init__(self):
        self.active = True
        self.armed = False
        self.cand = None
        self.cand_since = 0.0
        self.last_fire = -999.0
        self.last_seen = 0.0
        self.fist_latched = False
        self.fist_since = None       # début du poing courant (tolérant au flicker)
        self.last_fist_seen = 0.0    # dernière frame où le poing était vu
        self.click_latched = None    # geste ponctuel déjà déclenché (edge-trigger)
        self.continuous = None       # action continue en cours (zoom+/zoom-/scroll)
        self.scroll_y = None         # y de la main quand le scroll démarre
        self.scroll_accum = 0.0
        self.scroll_times = deque()  # (instant, |crans|) pour limiter le débit
        self.lockout_until = 0.0

    # -- pause -------------------------------------------------------------
    def toggle_pause(self, now):
        """Bascule pause/reprise (poing tenu, ou touche « p »)."""
        self.active = not self.active
        self.armed = False
        self.continuous = None
        self.scroll_y = None
        self.lockout_until = now + config.LOCKOUT_AFTER_PAUSE
        return "resume" if self.active else "pause"

    # -- scroll ------------------------------------------------------------
    def _scroll_update(self, y, now):
        """Cumule le déplacement vertical -> crans de molette, débit limité
        dans les deux sens."""
        if self.scroll_y is None:
            self.scroll_y = y
            return 0
        dy = self.scroll_y - y  # main vers le haut = y diminue = défiler vers le haut
        if abs(dy) < config.SCROLL_DEADZONE:
            return 0
        self.scroll_y = y
        self.scroll_accum += dy
        steps = int(self.scroll_accum / config.SCROLL_STEP_PX)
        if steps == 0:
            return 0
        while self.scroll_times and now - self.scroll_times[0][0] > 1.0:
            self.scroll_times.popleft()
        used = sum(n for _, n in self.scroll_times)
        allow = config.SCROLL_MAX_PER_S - used
        if allow <= 0:
            return 0
        steps = max(-allow, min(allow, steps))
        self.scroll_accum = 0.0
        self.scroll_times.extend([(now, abs(steps))] * abs(steps))
        return -steps if config.SCROLL_INVERT else steps

    # -- boucle ------------------------------------------------------------
    def update(self, g, conf, y, now):
        if g is None or conf < config.CONF_MIN or now < self.lockout_until:
            self.cand = None
            self.continuous = None
            self.scroll_y = None
            if self.fist_latched and now - self.last_fist_seen > config.FIST_GAP:
                self.fist_latched = False
            if now - self.last_seen > config.LOST_TIMEOUT:
                self.armed = False
            return None, 0.0

        self.last_seen = now
        if g != self.cand:
            self.cand, self.cand_since = g, now
            self.continuous = None
            self.scroll_y = None
        if g != self.click_latched:
            self.click_latched = None
        held = now - self.cand_since

        # Poing tenu : pause / reprise (prioritaire sur tout le reste).
        # Tolérant au flicker : le chrono ne repart à zéro que si le poing a
        # réellement disparu plus de FIST_GAP.
        if g == "FIST":
            if self.fist_since is None or now - self.last_fist_seen > config.FIST_GAP:
                self.fist_since = now
                if self.last_fist_seen and now - self.last_fist_seen > config.FIST_GAP:
                    self.fist_latched = False   # vraie sortie du poing
            self.last_fist_seen = now
            if self.fist_latched:
                return None, 0.0
            held_fist = now - self.fist_since
            if held_fist >= config.PAUSE_HOLD:
                self.fist_latched = True
                return self.toggle_pause(now), 0.0
            return None, held_fist / config.PAUSE_HOLD
        if self.fist_latched and now - self.last_fist_seen > config.FIST_GAP:
            self.fist_latched = False   # le poing est réellement parti

        if not self.active:
            return None, 0.0

        # « Index seul » arme le système.
        if g == "POINT":
            if held >= config.ARM_HOLD:
                self.armed = True
            return None, 0.0

        action = config.ACTIONS.get(g, "none")

        # Actions continues : armer, puis rester actives tant que le geste tient.
        if action in CONTINUOUS:
            if self.armed and held >= config.HOLD_TIME:
                if self.continuous is None and self.scroll_y is None:
                    self.armed = False  # l'armement est consommé par le geste continu
                self.continuous = action
                if action == "scroll":
                    self.scroll_y = y
            if self.continuous in ("zoom+", "zoom-"):
                return self.continuous, 0.0
            if self.continuous == "scroll" and self.scroll_y is not None:
                steps = self._scroll_update(y, now)
                return (("scroll", steps), 0.0) if steps else (None, 0.0)
            return None, 0.0

        # Actions ponctuelles : un seul tir par « entrée » dans le geste.
        if action in PONCTUAL and self.click_latched != g:
            if held >= config.HOLD_TIME and now - self.last_fire >= config.COOLDOWN:
                self.click_latched = g
                self.last_fire = now
                return action, 0.0
            return None, min(held / config.HOLD_TIME, 1.0)
        return None, 0.0
