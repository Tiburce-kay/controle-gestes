"""Bout en bout sur de vraies photos : détection MediaPipe + classification.

Nécessite le modèle (téléchargé au premier lancement de l'application, ou
emplacement donné par CONTROLE_GESTES_DIR). Sauté sinon.
"""

from pathlib import Path

import pytest

from gesture_control import config

FIXTURES = Path(__file__).parent / "fixtures"
CASES = [("deux_doigts.jpeg", "TWO"), ("index.jpeg", "POINT")]

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(),
                                reason="modèle MediaPipe absent (lancer l'application une fois)")


@pytest.fixture(scope="module")
def detector():
    from gesture_control.detector import HandDetector, make_landmarker
    d = HandDetector(make_landmarker())
    yield d
    d.close()


@pytest.mark.parametrize("name, expected", CASES)
def test_real_photo(detector, name, expected):
    import cv2

    from gesture_control.classifier import classify

    img = cv2.imread(str(FIXTURES / name))
    assert img is not None
    pts_norm = detector.detect(img, extended=True)
    assert pts_norm is not None, "aucune main détectée"
    h, w = img.shape[:2]
    scores = classify([(x * w, y * h) for x, y in pts_norm])
    assert max(scores, key=scores.get) == expected


def test_landmarks_are_in_frame_coordinates(detector):
    """Les repères doivent être normalisés dans le repère de l'image d'origine,
    quelle que soit l'échelle de recherche (régression du bug v4 « * scale »)."""
    import cv2

    img = cv2.imread(str(FIXTURES / "index.jpeg"))
    detector._preferred = (False, 0.5)          # forcer la recherche à l'échelle 0,5
    small = detector.detect(img, extended=True)
    assert detector.last_variant == "x0.5"
    detector._preferred = (False, 1.0)
    full = detector.detect(img, extended=True)
    assert detector.last_variant == "x1.0"
    # même poignet, à quelques pixels près — et non divisé par deux
    assert abs(small[0][0] - full[0][0]) < 0.02
    assert abs(small[0][1] - full[0][1]) < 0.02
