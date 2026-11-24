"""Loupe GNOME : bonnes clés gsettings, repli sans GNOME, restauration à la sortie."""

import subprocess

from gesture_control import magnifier
from gesture_control.magnifier import GnomeMagnifier, NullMagnifier, make_magnifier


def test_uses_real_gnome_keys():
    # Régression v4 : « magnification-factor » et « mouse-tracking-mode » n'existent pas.
    assert GnomeMagnifier.KEY_FACTOR[1] == "mag-factor"
    assert GnomeMagnifier.KEY_TRACKING[1] == "mouse-tracking"


def test_falls_back_without_gsettings(monkeypatch, capsys):
    monkeypatch.setattr(magnifier.shutil, "which", lambda _: None)
    m = make_magnifier()
    assert isinstance(m, NullMagnifier) and not m.available
    m.add(1.0, 0.0)          # ne plante pas, ne fait rien
    m.restore()
    assert "zoom seront ignorés" in capsys.readouterr().out


class FakeGsettings:
    """Simule gsettings en mémoire."""

    def __init__(self):
        self.store = {"screen-magnifier-enabled": "false", "mag-factor": "2.0",
                      "mouse-tracking": "'proportional'"}

    def __call__(self, cmd, **kw):
        _, op, _schema, key, *rest = cmd
        if op == "set":
            self.store[key] = rest[0]
            out = ""
        else:
            out = self.store.get(key, "")
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")


def test_zoom_enables_then_restores(monkeypatch):
    fake = FakeGsettings()
    monkeypatch.setattr(magnifier.subprocess, "run", fake)
    m = GnomeMagnifier()
    m.factor = 1.0
    m.add(0.5, now=1.0)
    assert fake.store["mag-factor"] == "1.50"
    assert fake.store["screen-magnifier-enabled"] == "true"
    assert fake.store["mouse-tracking"] == "'centered'"
    m.restore()
    assert fake.store == {"screen-magnifier-enabled": "false", "mag-factor": "2.00",
                          "mouse-tracking": "'proportional'"}


def test_zoom_is_clamped(monkeypatch):
    monkeypatch.setattr(magnifier.subprocess, "run", FakeGsettings())
    m = GnomeMagnifier()
    m.add(100.0, now=1.0)
    assert m.factor == 8.0
