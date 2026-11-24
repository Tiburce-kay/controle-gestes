import os

from gesture_control import doctor


def test_diagnostic_runs_all_checks(capsys):
    code = doctor.run_diagnostic()
    out = capsys.readouterr().out
    assert code in (0, 1)
    for name, _ in doctor.CHECKS:
        assert name in out


def test_uinput_static_node_advice(monkeypatch):
    """Groupe input configuré mais /dev/uinput resté en root : conseiller static_node."""
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setattr(doctor.os.path, "exists", lambda p: True)
    monkeypatch.setattr(doctor.os, "access", lambda p, m: False)

    class St:
        st_gid = 0
        st_mode = 0o20600
    monkeypatch.setattr(doctor.os, "stat", lambda p: St())
    monkeypatch.setattr(doctor, "_user_groups_configured", lambda: {"input"})
    status, detail, fix = doctor.check_mouse_backend()
    assert status == doctor.FAIL
    assert "static_node=uinput" in fix


def test_uinput_ok_when_writable(monkeypatch):
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setattr(doctor.os.path, "exists", lambda p: True)
    monkeypatch.setattr(doctor.os, "access", lambda p, m: True)
    status, _, fix = doctor.check_mouse_backend()
    assert status == doctor.OK and fix is None
