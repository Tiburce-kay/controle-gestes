"""Détection de la main (MediaPipe Hand Landmarker), robuste aux conditions réelles."""

import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from . import config

GAMMA_DARK = 0.5  # luminosité d'appoint (gamma < 1 = éclaircit)


def ensure_model():
    """Télécharge le modèle de détection une seule fois (téléchargement atomique)."""
    path = config.MODEL_PATH
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Téléchargement du modèle de détection des mains (une seule fois)...")
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(config.MODEL_URL, tmp)
        tmp.replace(path)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"Impossible de télécharger le modèle : {exc}\n"
            f"Téléchargez-le manuellement depuis :\n{config.MODEL_URL}\n"
            f"et placez-le ici : {path}"
        ) from exc
    return path


def make_landmarker(mode=vision.RunningMode.IMAGE):
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(config.MODEL_PATH)),
        running_mode=mode,
        num_hands=1,
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    return vision.HandLandmarker.create_from_options(options)


class HandDetector:
    """Détection de main à deux étages : suivi rapide, puis recherche.

    Étage 1 (temps réel) : landmarker en mode VIDEO — une main déjà vue est
    SUIVIE d'une frame à l'autre sans redétecter la paume.
    Étage 2 (recherche) : landmarker en mode IMAGE sur plusieurs variantes
    (échelles, éclaircissement gamma) — seulement à l'acquisition ou quand
    le suivi échoue, espacé d'une frame sur trois pour préserver le CPU.
    La variante qui réussit est mémorisée et réessayée en premier.
    """

    SCALES = (0.5, 1.0, 0.25)  # l'échelle rapide (0.5) d'abord : fps en temps réel

    def __init__(self, landmarker_image, landmarker_video=None):
        self.landmarker = landmarker_image
        self.landmarker_video = landmarker_video   # None -> pas de suivi vidéo
        self._preferred = (False, 0.5)   # (éclairci gamma ?, échelle)
        self.miss_streak = 0             # frames consécutives sans main
        self.last_variant = "?"          # variante de la dernière détection
        self.last_ms = 0.0               # durée de la dernière détection (ms)
        self._video_ts = int(time.time() * 1000)

    @staticmethod
    def _gamma(im):
        return np.clip((im / 255.0) ** GAMMA_DARK * 255.0, 0, 255).astype(np.uint8)

    def _try(self, im):
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        return res.hand_landmarks[0] if res.hand_landmarks else None

    def _try_video(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._video_ts += 33  # horloge monotone ~30 fps pour le mode VIDEO
        res = self.landmarker_video.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self._video_ts)
        return res.hand_landmarks[0] if res.hand_landmarks else None

    def _found(self, pts, variant, t0):
        self.miss_streak = 0
        self.last_variant = variant
        self.last_ms = (time.time() - t0) * 1000.0
        return pts

    def _missed(self, t0):
        self.miss_streak += 1
        self.last_variant = "aucune"
        self.last_ms = (time.time() - t0) * 1000.0
        return None

    def detect(self, frame, extended=None, allow_video=True):
        """Landmarks normalisés (0..1) dans le repère du frame original, ou None."""
        t0 = time.time()
        search_due = extended or (self.miss_streak >= 2 and self.miss_streak % 3 == 0)

        # Étage 1 : suivi vidéo (le moins cher, tourne à chaque frame).
        if allow_video and self.landmarker_video is not None:
            lm = self._try_video(frame)
            if lm is not None:
                self._preferred = (False, 0.5)
                return self._found([(p.x, p.y) for p in lm], "video", t0)
            if self.miss_streak > 2 and not search_due:
                # La recherche d'images n'apporterait rien de plus que la
                # redétection vidéo déjà faite : on économise le CPU.
                return self._missed(t0)

        # Étage 2 : recherche par variantes (acquisition, perte, main sombre).
        if extended is None:
            extended = search_due
        pref = self._preferred
        if extended:
            variants = [(g, s) for g in (False, True) for s in self.SCALES]
            variants.sort(key=lambda v: v != pref)
        elif self.miss_streak > 8:
            variants = [pref]
        else:
            fallback = (False, self.SCALES[1])
            variants = [pref] + ([fallback] if fallback != pref else [])

        for gamma, scale in variants:
            im = self._gamma(frame) if gamma else frame
            if scale != 1.0:
                im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            lm = self._try(im)
            if lm is not None:
                self._preferred = (gamma, scale)
                variant = f"{'gamma+' if gamma else ''}x{scale}"
                # Coordonnées normalisées : indépendantes de l'échelle de l'image.
                # (La v4 les multipliait par l'échelle : points décalés vers le
                # coin haut-gauche à chaque réacquisition de la main.)
                return self._found([(p.x, p.y) for p in lm], variant, t0)
        return self._missed(t0)

    def close(self):
        self.landmarker.close()
        if self.landmarker_video is not None:
            self.landmarker_video.close()
