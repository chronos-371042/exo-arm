"""CLI smoke tests (headless, virtual time, scripted keys)."""
import json

import pytest

from exoarm import cli


def _json_tail(out: str) -> dict:
    return json.loads(out[out.index("\n{") + 1:])


def test_info_and_urdf(capsys, tmp_path):
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert "hardware actuation: disabled" in out and "verified=False" in out
    assert cli.main(["urdf", "--out", str(tmp_path / "a.urdf")]) == 0
    assert "<robot" in (tmp_path / "a.urdf").read_text()


def test_manual_run_stop_is_latched_and_not_auto_released(capsys):
    rc = cli.main(["run", "--manual-only", "--seconds", "6", "--status-every", "100",
                   "--script", "0.5:x,0.6:c,1:d,1.4:space,2:u,4:c"])
    out = capsys.readouterr().out
    s = _json_tail(out)
    assert rc == 0
    assert s["final_state"] == "ESTOP"                       # release alone never resumes; activate refused
    assert any(c[1] == "MOVE_RIGHT" and c[2] == "manual" and c[3] for c in s["commands"])
    assert [t[2] for t in s["transitions"]] == ["READY", "ACTIVE", "ESTOP"]


def test_bci_run_on_synthetic_profile_is_labelled_synthetic(capsys):
    rc = cli.main(["run", "--seconds", "8", "--status-every", "100", "--imagery", "right_hand",
                   "--script", "3:x,3.1:c"])
    out = capsys.readouterr().out
    assert rc == 0 and "[SYNTHETIC]" in out
    s = _json_tail(out)
    assert s["decisions"] > 20


def test_hardware_actuation_needs_config_and_flag(capsys):
    with pytest.raises(SystemExit, match="enable_actuation is false"):
        cli.main(["run", "--manual-only", "--transport", "udp", "--udp-port", "9", "--seconds", "0.1",
                  "--enable-hardware-actuation"])
