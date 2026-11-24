"""Journal de session JSONL : chaque session écrit un fichier analysable a posteriori."""

import json
import platform
import sys
import time
import traceback

import numpy as np

from . import config


def jval(v):
    """Valeur JSON-safe (numpy -> natif, flottants arrondis)."""
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, float):
        return round(v, 4)
    return v


def gesture_key(g):
    return "aucune" if g is None else str(g)


class SessionLog:
    """Journal JSONL d'une session. Se dégrade en « pas de journal » si le dossier
    n'est pas inscriptible : un problème de log ne bloque jamais l'outil."""

    def __init__(self, kind, extra=None, enabled=True):
        self.kind = kind
        self.t0 = time.time()
        self.path = None
        self._fh = None
        if enabled:
            try:
                config.LOG_DIR.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                self.path = config.LOG_DIR / f"{kind}_{stamp}.jsonl"
                self._fh = open(self.path, "w", encoding="utf-8")
            except OSError as exc:
                print(f"Attention : journalisation impossible ({exc}).")
                self._fh = None
                self.path = None
        meta = {
            "type": "meta", "kind": kind, "version": config.VERSION,
            "t": 0.0, "iso": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(), "platform": platform.platform(),
            "argv": sys.argv[1:],
        }
        if extra:
            meta.update(extra)
        self.write_dict(meta)

    def write_dict(self, record):
        if self._fh is None:
            return
        try:
            self._fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()
        except (OSError, TypeError, ValueError):
            pass

    def write(self, rtype, **fields):
        rec = {"type": rtype, "t": round(time.time() - self.t0, 3)}
        rec.update(fields)
        self.write_dict(rec)

    def error(self, where, exc):
        self.write("error", where=where, message=str(exc),
                   traceback=traceback.format_exc())

    def close(self, summary=None):
        if summary:
            self.write("summary", **summary)
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None
