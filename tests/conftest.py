import os

import pytest

# Non-interactive backend so plt.show() never opens a window and blocks a
# test run (the macOS default backend waits for the window to be closed).
os.environ.setdefault("MPLBACKEND", "Agg")


def pytest_addoption(parser):
    parser.addoption(
        "--run-network",
        action="store_true",
        default=False,
        help="Run tests that download files from the Reactome / UniProt APIs.",
    )
