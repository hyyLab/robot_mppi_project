"""Check the delivery bundle without rerunning experiments or freezing results."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
DOCS = (
    "README.md",
    "docs/FINAL_REPORT.md",
    "docs/ALGORITHM_FLOWCHART.md",
    "docs/DELIVERABLES.md",
)


def test_delivery_files_are_present():
    results = "results/phase5_benchmark/"
    required = [
        *DOCS, "requirements.txt", "config/default.yaml", "config/benchmark.yaml",
        "docs/TASK_BRIEF.md", "docs/PHASE5_BENCHMARK.md",
        results + "benchmark_config_snapshot.yaml", results + "phase5_benchmark.png",
        *(results + f"phase5_benchmark_{kind}.csv"
          for kind in ("episodes", "summary", "paired", "failures")),
    ]
    for name in required:
        file = ROOT / name
        assert file.is_file() and file.stat().st_size > 0, name


def test_local_document_links_and_readme_entry_points():
    for name in DOCS:
        source = ROOT / name
        text = source.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)]+)\)", text):
            link = urlsplit(target)
            if not link.scheme and not link.netloc and link.path:
                assert (source.parent / unquote(link.path)).exists(), (name, target)

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for module in re.findall(r"^python -m ((?:experiments|scripts)\.[\w.]+)", readme, re.M):
        assert ROOT.joinpath(*module.split(".")).with_suffix(".py").is_file(), module
    for script in re.findall(r"^python (scripts/\w+\.py)", readme, re.M):
        assert (ROOT / script).is_file(), script
