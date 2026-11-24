"""Outils hors temps réel : banc de test sur images, rejeu vidéo, analyse de journaux."""

import collections
import json
import statistics
import time
from pathlib import Path

import cv2
from mediapipe.tasks.python import vision

from . import config
from .classifier import classify
from .detector import HandDetector, ensure_model, make_landmarker
from .engine import GestureEngine
from .fingers import finger_probs
from .geometry import palm_center
from .recognizer import GestureRecognizer
from .session_log import gesture_key, jval

# Mots-clés dans le nom de fichier -> geste attendu (banc de test sur images)
FILENAME_HINTS = (
    ("pouce", "THUMB"), ("thumb", "THUMB"),
    ("deux", "TWO"), ("two", "TWO"), ("v_", "TWO"),
    ("main_entiere", "OPEN"), ("5 doigts", "OPEN"), ("open", "OPEN"),
    ("poing", "FIST"), ("main_en_point", "FIST"), ("fist", "FIST"),
    ("trois", "THREE"), ("three", "THREE"),
    ("pince", "PINCH"), ("pinch", "PINCH"),
    ("index", "POINT"), ("point", "POINT"),
)


def expected_gesture(path):
    """Geste attendu, déduit du nom de fichier (None si inconnu)."""
    name = Path(path).name.lower()
    for hint, gesture in FILENAME_HINTS:
        if hint in name:
            return gesture
    return None


def run_test_images(paths, log):
    """Classe des images fixes et compare au geste attendu. Code de sortie 0 = tout bon."""
    ensure_model()
    detector = HandDetector(make_landmarker())
    passed = failed = 0
    print(f"{'image':<36}{'attendu':<8}{'reconnu':<8}{'conf':>5}  {'marge':>6}   doigts (p i m a a)")
    print("-" * 100)
    for p in map(Path, paths):
        record = {"file": p.name}
        img = cv2.imread(str(p))
        if img is None:
            print(f"{p.name:<36}{'?':<8}LECTURE IMPOSSIBLE")
            log.write("image", **record, error="lecture impossible")
            failed += 1
            continue
        exp = expected_gesture(p)
        record["expected"] = exp
        pts_norm = detector.detect(img, extended=True)
        record["detection_variant"] = detector.last_variant
        if pts_norm is None:
            print(f"{p.name:<36}{exp or '?':<8}AUCUNE MAIN")
            log.write("image", **record, detected="AUCUNE MAIN")
            failed += 1
            continue
        h, w = img.shape[:2]
        pts = [(x * w, y * h) for x, y in pts_norm]
        scores = classify(pts)
        best = max(scores, key=scores.get)
        conf = scores[best]
        probs = finger_probs(pts)
        runner_up = max((s for g, s in scores.items() if g != best), default=0.0)
        verdict = "OK" if exp in (None, best) else "ECHEC"
        passed += verdict == "OK"
        failed += verdict != "OK"
        record.update({
            "detected": best, "conf": round(conf, 4), "margin": round(conf - runner_up, 4),
            "scores": {gesture_key(g): jval(s) for g, s in scores.items()},
            "finger_probs": [jval(x) for x in probs],
            "landmarks": [[jval(x), jval(y)] for x, y in pts_norm],
            "verdict": verdict,
        })
        log.write("image", **record)
        probs_txt = " ".join(f"{x:.2f}" for x in probs)
        print(f"{p.name:<36}{exp or '?':<8}{best:<8}{conf:>5.2f}  {conf - runner_up:>+6.2f}"
              f"   {probs_txt}   {verdict}")
    detector.close()
    print("-" * 100)
    verdict_txt = "SUCCES" if failed == 0 else "ECHEC"
    print(f"BANC DE TEST : {verdict_txt} ({passed} réussi(s), {failed} échec(s))")
    log.close(summary={"kind": "test", "verdict": verdict_txt,
                       "passed": passed, "failed": failed, "images": len(paths)})
    return 0 if failed == 0 else 1


def run_replay(video_path, log):
    """Fait tourner détection + classification + interprétation sur une vidéo,
    sans souris ni loupe. Horloge = celle de la vidéo : les durées (HOLD_TIME,
    cooldowns) se comportent comme en temps réel."""
    ensure_model()
    detector = HandDetector(make_landmarker(), make_landmarker(vision.RunningMode.VIDEO))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        detector.close()
        raise SystemExit(f"Vidéo illisible : {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    log.write("setup", video=Path(video_path).name, fps=fps,
              frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    recognizer, engine = GestureRecognizer(), GestureEngine()
    counts, events = collections.Counter(), []
    switches, prev_g, detected, idx = 0, None, 0, 0
    t_wall0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if config.MIRROR:
            frame = cv2.flip(frame, 1)
        now = idx / fps
        h, w = frame.shape[:2]
        pts_norm = detector.detect(frame)
        pts = [(x * w, y * h) for x, y in pts_norm] if pts_norm is not None else None
        detected += pts is not None
        g, conf = recognizer.update(classify(pts), pts is not None, now)
        event, _ = engine.update(g, conf, palm_center(pts)[1] if pts else None, now)
        if prev_g != g:
            switches += 1
            log.write("state", gesture=gesture_key(g), conf=jval(conf),
                      active=engine.active, armed=engine.armed)
            prev_g = g
        counts[gesture_key(g)] += 1
        if event:
            name = event[0] if isinstance(event, tuple) else event
            extra = {"steps": event[1]} if isinstance(event, tuple) else {}
            events.append((now, name + (f" x{event[1]}" if extra else "")))
            log.write("event", action=name, **extra)
        idx += 1
    wall = time.time() - t_wall0
    cap.release()
    detector.close()

    print(f"Vidéo : {idx} frames @ {fps:.0f} fps | traitée en {wall:.0f} s "
          f"(≈ {idx / max(wall, 1e-6):.1f} fps)")
    print(f"Main détectée : {detected}/{idx} frames ({100.0 * detected / max(idx, 1):.0f} %)")
    print(f"Changements de geste : {switches} ({switches / max(idx / fps, 1e-6):.1f} /s)")
    print("Répartition (frames) : " + ", ".join(f"{g}={n}" for g, n in counts.most_common()))
    print(f"Événements produits : {len(events)}")
    for t, name in events[:40]:
        print(f"  {t:6.2f} s  {name}")
    if len(events) > 40:
        print(f"  ... (+{len(events) - 40})")
    log.close(summary={"kind": "replay", "frames": idx, "detected": detected,
                       "switches": switches, "gestures": dict(counts),
                       "n_events": len(events), "wall_s": round(wall, 1)})
    return 0


def analyze_log(path):
    """Statistiques d'une session à partir de son journal JSONL (dict)."""
    meta, last_t = {}, 0.0
    gestures = collections.Counter()     # temps passé par geste (s), via les battements
    events = collections.Counter()
    fps, infer, variants = [], [], collections.Counter()
    errors, switches, losses = [], 0, 0
    loop_hz, gap_max, imshow_ms, waitkey_ms, step_max = [], [], [], [], []
    prev_hb = None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = r.get("t", last_t)
            last_t = max(last_t, t)
            kind = r.get("type")
            if kind == "meta":
                meta = r
            elif kind == "heartbeat":
                if prev_hb is not None:
                    gestures[prev_hb[1]] += t - prev_hb[0]
                prev_hb = (t, r.get("gesture", "aucune"))
                if r.get("fps"):
                    fps.append(r["fps"])
                if r.get("infer_ms") is not None:
                    infer.append(r["infer_ms"])
                variants[r.get("variant", "?")] += 1
            elif kind == "display":
                loop_hz.append(r["loop_hz"]); gap_max.append(r["gap_max_ms"])
                imshow_ms.append(r["imshow_ms"]); waitkey_ms.append(r["waitkey_ms"])
                step_max.append(r["step_px_max"])
            elif kind == "event":
                events[r.get("action", "?")] += 1
            elif kind == "state":
                switches += 1
            elif kind == "detection_loss":
                losses += 1
            elif kind == "error":
                errors.append(r.get("message", ""))
    total = sum(gestures.values())
    hand = total - gestures.get("aucune", 0.0)
    return {
        "file": Path(path).name, "kind": meta.get("kind", "?"),
        "version": meta.get("version", "?"), "date": meta.get("iso", "?"),
        "duration_s": round(last_t, 1),
        "hand_visible_pct": round(100 * hand / total, 1) if total else 0.0,
        "gesture_time_s": {g: round(s, 1) for g, s in gestures.most_common()},
        "events": dict(events.most_common()),
        "state_changes": switches,
        "fps_median": round(statistics.median(fps), 1) if fps else None,
        "infer_ms_median": round(statistics.median(infer), 1) if infer else None,
        "detection_variants": dict(variants.most_common()),
        "detection_losses": losses,
        "errors": errors,
        "display": None if not loop_hz else {
            "loop_hz_median": round(statistics.median(loop_hz), 1),
            "gap_max_ms_worst": max(gap_max),
            "gap_max_ms_median": round(statistics.median(gap_max), 1),
            "imshow_ms_median": round(statistics.median(imshow_ms), 2),
            "waitkey_ms_median": round(statistics.median(waitkey_ms), 2),
            "cursor_step_px_max_median": round(statistics.median(step_max), 1),
        },
    }


def print_stats(stats):
    s = stats
    print(f"Journal      : {s['file']}  ({s['kind']}, v{s['version']}, {s['date']})")
    print(f"Durée        : {s['duration_s']} s — main visible {s['hand_visible_pct']} % du temps")
    if s["fps_median"] is not None:
        infer = f", inférence {s['infer_ms_median']} ms médiane" if s["infer_ms_median"] is not None else ""
        print(f"Performance  : {s['fps_median']} fps médian{infer}")
    if s["gesture_time_s"]:
        print("Temps par geste :")
        for g, sec in s["gesture_time_s"].items():
            print(f"  {g:<10}{sec:>8.1f} s")
    print(f"Actions      : " + (", ".join(f"{a}={n}" for a, n in s["events"].items()) or "aucune"))
    if s.get("display"):
        d = s["display"]
        print(f"Affichage    : boucle {d['loop_hz_median']} tours/s, plus long blocage "
              f"{d['gap_max_ms_median']} ms (pire {d['gap_max_ms_worst']} ms), imshow "
              f"{d['imshow_ms_median']} ms, waitKey {d['waitkey_ms_median']} ms, "
              f"pas max du curseur {d['cursor_step_px_max_median']} px")
    print(f"Changements d'état : {s['state_changes']} | pertes de détection : {s['detection_losses']}")
    if s["errors"]:
        print(f"Erreurs ({len(s['errors'])}) : " + " | ".join(e[:80] for e in s["errors"][:3]))
