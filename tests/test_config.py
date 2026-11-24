import re

import pytest

from gesture_control import config


def write(tmp_path, text):
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_load_valid_file(tmp_path):
    p = write(tmp_path, '[reglages]\nhold_time = 0.4\nSCROLL_INVERT = true\n'
                        '[actions]\nTHUMB = "middle"\n')
    changed = config.load_file(p)
    assert config.HOLD_TIME == 0.4 and config.SCROLL_INVERT is True
    assert config.ACTIONS["THUMB"] == "middle"
    assert set(changed) == {"HOLD_TIME", "SCROLL_INVERT", "actions.THUMB"}


def test_int_value_accepted_for_float_setting(tmp_path):
    config.load_file(write(tmp_path, "[reglages]\nPAUSE_HOLD = 2\n"))
    assert config.PAUSE_HOLD == 2.0 and isinstance(config.PAUSE_HOLD, float)


@pytest.mark.parametrize("text, message", [
    ('[reglages]\nHOLD_TIME = "lent"\n', "doit être un nombre"),
    ("[reglages]\nMIRROR = 1\n", "true ou false"),
    ("[reglages]\nHOLD_TYME = 0.3\n", "réglage inconnu"),
    ('[actions]\nOPEN = "voler"\n', "action inconnue"),
    ('[actions]\nSALUT = "click"\n', "geste inconnu"),
    ("[autre]\nx = 1\n", "section(s) inconnue(s)"),
    ("[reglages\n", "TOML invalide"),
])
def test_invalid_files_are_rejected(tmp_path, text, message):
    with pytest.raises(config.ConfigError, match=re.escape(message)):
        config.load_file(write(tmp_path, text))


def test_missing_file(tmp_path):
    with pytest.raises(config.ConfigError, match="introuvable"):
        config.load_file(tmp_path / "absent.toml")


def test_dumped_defaults_load_back_unchanged(tmp_path):
    before = {k: getattr(config, k) for k in config._TUNABLE} | {"ACTIONS": dict(config.ACTIONS)}
    config.load_file(write(tmp_path, config.dump_defaults()))
    after = {k: getattr(config, k) for k in config._TUNABLE} | {"ACTIONS": dict(config.ACTIONS)}
    assert after == before


def test_gesture_table_reflects_mapping():
    config.ACTIONS["THUMB"] = "middle"
    assert "clic milieu" in config.gesture_table()
