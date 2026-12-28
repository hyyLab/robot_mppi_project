"""Print a machine-readable phase 1 inventory without host names or user paths."""

import ctypes
import json
import os
import platform
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"
OPTIONAL = ("numba", "torch")


def _run(*args):
    """Hardware utilities are optional. Never echo their diagnostics."""
    try:
        return subprocess.run(
            args, check=True, capture_output=True, encoding="utf-8",
            errors="replace", timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _windows_info():
    # Select only model names and capacities. CIM also lists virtual adapters.
    raw = _run("powershell.exe", "-NoProfile", "-NonInteractive", "-Command", """
        [Console]::OutputEncoding = [Text.UTF8Encoding]::new()
        $cpu = Get-CimInstance Win32_Processor
        [PSCustomObject]@{
            cpu = ($cpu.Name -join ', ')
            cores = ($cpu | Measure-Object NumberOfCores -Sum).Sum
            ram = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
            adapters = @((Get-CimInstance Win32_VideoController).Name)
        } | ConvertTo-Json -Compress
    """)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def hardware():
    info = _windows_info() if platform.system() == "Windows" else {}
    ram = info.get("ram")
    if not ram and hasattr(os, "sysconf"):
        try:
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (OSError, ValueError):
            pass
    nvidia = _run(
        "nvidia-smi", "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader",
    )
    return {
        "cpu": info.get("cpu") or platform.processor() or platform.machine(),
        "physical_cores": info.get("cores") or None,
        "logical_cpus": os.cpu_count(),
        "ram_gib": round(ram / 2**30, 2) if ram and ram > 0 else None,
        "display_adapters": info.get("adapters") or [],
        "nvidia_name_driver_vram": nvidia.splitlines(),
    }


def _load_driver():
    if platform.system() == "Windows":
        # LOAD_LIBRARY_SEARCH_SYSTEM32 avoids loading DLLs from a working directory.
        return ctypes.WinDLL("nvcuda.dll", winmode=0x800)
    return ctypes.CDLL("libcuda.so.1")


def cuda():
    """Probe CUDA directly. A driver version alone does not prove availability."""
    match = re.search(r"release\s+([\d.]+)", _run("nvcc", "--version"))
    report = {
        "nvcc_release": match.group(1) if match else None,
        "driver_api": None,
        "device_count": None,
        "status": "driver_unavailable",
    }
    try:
        driver = _load_driver()
        version = ctypes.c_int()
        if driver.cuDriverGetVersion(ctypes.byref(version)) == 0:
            report["driver_api"] = f"{version.value // 1000}.{version.value % 1000 // 10}"
        error = driver.cuInit(0)
        count = ctypes.c_int()
        if not error:
            error = driver.cuDeviceGetCount(ctypes.byref(count))
        if error:
            report["status"] = f"driver_error_{error}"
        else:
            report["device_count"] = count.value
            report["status"] = "available" if count.value else "no_device"
    except (OSError, AttributeError):
        pass
    return report


def _versions(names):
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def collect_report():
    """Check package presence for this project's unpinned requirements."""
    lines = REQUIREMENTS.read_text(encoding="utf-8").splitlines()
    names = (line.partition("#")[0].strip() for line in lines)
    required = _versions(name for name in names if name)
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": platform.python_version(),
        "hardware": hardware(),
        "cuda": cuda(),
        "required": required,
        "optional": _versions(OPTIONAL),
        "requirements_met": sys.version_info >= (3, 10) and all(required.values()),
    }


def main():
    report = collect_report()
    print(json.dumps(report, indent=2))
    return 0 if report["requirements_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
