import json
import subprocess
from types import SimpleNamespace

import pytest

from scripts import check_env


def test_hardware_from_cim(monkeypatch):
    def command(name, *_args):
        if name == "powershell.exe":
            return json.dumps({
                "cpu": "Example CPU", "cores": 8, "ram": 16 * 2**30,
                "adapters": ["GPU A", "GPU B"],
            })
        return "GPU B, 500.00, 8192 MiB"

    monkeypatch.setattr(check_env.platform, "system", lambda: "Windows")
    monkeypatch.setattr(check_env.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(check_env, "_run", command)
    assert check_env.hardware() == {
        "cpu": "Example CPU", "physical_cores": 8, "logical_cpus": 16,
        "ram_gib": 16.0, "display_adapters": ["GPU A", "GPU B"],
        "nvidia_name_driver_vram": ["GPU B, 500.00, 8192 MiB"],
    }


def test_missing_tools_and_driver(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("probe", 10)

    def missing():
        raise OSError("unavailable")

    monkeypatch.setattr(check_env.subprocess, "run", timeout)
    monkeypatch.setattr(check_env, "_load_driver", missing)
    assert check_env._windows_info() == {}
    assert check_env.cuda()["status"] == "driver_unavailable"


@pytest.mark.parametrize("error, expected", [(0, "available"), (100, "driver_error_100")])
def test_driver_initialization(monkeypatch, error, expected):
    def write(ref, value):
        ref._obj.value = value
        return 0

    driver = SimpleNamespace(
        cuDriverGetVersion=lambda ref: write(ref, 12080),
        cuInit=lambda _flags: error,
        cuDeviceGetCount=lambda ref: write(ref, 2),
    )
    monkeypatch.setattr(check_env, "_load_driver", lambda: driver)
    monkeypatch.setattr(check_env, "_run", lambda *_args: "release 12.1, V12.1.0")
    assert check_env.cuda() == {
        "status": expected, "driver_api": "12.8", "nvcc_release": "12.1",
        "device_count": None if error else 2,
    }


@pytest.mark.parametrize("missing_required, exit_code", [(False, 0), (True, 1)])
def test_cli_dependency_gate(monkeypatch, capsys, tmp_path, missing_required, exit_code):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("# comment\nnumpy  # required\n\n", encoding="utf-8")

    def version(name):
        if name == "numpy" and not missing_required:
            return "1.26"
        raise check_env.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(check_env, "REQUIREMENTS", requirements)
    monkeypatch.setattr(check_env.metadata, "version", version)
    monkeypatch.setattr(check_env, "hardware", lambda: {})
    monkeypatch.setattr(check_env, "cuda", lambda: {"status": "driver_unavailable"})
    assert check_env.main() == exit_code
    report = json.loads(capsys.readouterr().out)
    assert report["requirements_met"] == (not missing_required)
    assert report["required"] == {"numpy": None if missing_required else "1.26"}
    assert report["optional"]["torch"] is None
