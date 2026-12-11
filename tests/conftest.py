# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared test options.

    --nightly          run the long tests (monkey seeds, soak, huge scenes)
    --update-goldens   rewrite tests/golden/*.json from the current code

Environment: INSIDEOUT_NIGHTLY=1 (same as --nightly), INSIDEOUT_STRESS_SEEDS (count or
comma list), INSIDEOUT_STRESS_STEPS, INSIDEOUT_SOAK_MINUTES, INSIDEOUT_BUDGET_SCALE,
INSIDEOUT_HYPOTHESIS_EXAMPLES. See docs/TESTING.md.
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def pytest_addoption(parser):
    parser.addoption("--nightly", action="store_true", help="run long nightly tests")
    parser.addoption("--update-goldens", action="store_true", help="rewrite golden files")


def pytest_configure(config):
    config.addinivalue_line("markers", "nightly: long test, runs with --nightly or INSIDEOUT_NIGHTLY=1")


def nightly(config) -> bool:
    return bool(config.getoption("--nightly") or os.environ.get("INSIDEOUT_NIGHTLY"))


def pytest_collection_modifyitems(config, items):
    if nightly(config):
        return
    skip = pytest.mark.skip(reason="nightly test (use --nightly)")
    for item in items:
        if "nightly" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def update_goldens(request):
    return bool(request.config.getoption("--update-goldens"))
