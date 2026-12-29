"""Compatibility entry point for the Phase 5 benchmark runner.

Prefer python -m experiments.benchmark so package imports are resolved
consistently.
"""

from experiments.benchmark import main


if __name__ == "__main__":
    main()
