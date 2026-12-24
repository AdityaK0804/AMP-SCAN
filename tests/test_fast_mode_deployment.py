"""Guards for the fast-mode-only deployment image (see /Dockerfile).

The deployment image installs neither torch nor transformers, so `fast` mode must import
and serve without them. These tests fail if a top-level import of the deep-learning stack
creeps back into the serving path, which would silently add gigabytes to the image.
"""

from __future__ import annotations

import subprocess
import sys

from ampscan.constants import ROOT
from ampscan.models.fetch_weights import FAST_FILES, PROFILES


def _import_probe(statement: str) -> set[str]:
    """Run `statement` in a clean interpreter and return the heavy modules it loaded."""
    code = (
        "import sys\n"
        f"{statement}\n"
        "heavy = ('torch', 'transformers', 'lightgbm', 'shap', 'sklearn', 'pandas')\n"
        "print(','.join(sorted(m for m in heavy if m in sys.modules)))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    loaded = proc.stdout.strip()
    return set(loaded.split(",")) if loaded else set()


def test_service_imports_without_deep_learning_stack():
    assert _import_probe("import ampscan.models.service") == set()


def test_fastapi_app_imports_without_deep_learning_stack():
    assert _import_probe("import services.predict_api.main") == set()


def test_engine_imports_without_deep_learning_stack():
    assert _import_probe("import ampscan.models.cascade") == set()


def test_fast_profile_lists_exactly_the_two_required_artifacts():
    assert PROFILES["fast"] == FAST_FILES
    assert set(FAST_FILES) == {
        "v31/ampscan_fast_student.onnx",
        "v31/engine_config.json",
    }
    # Every profile must be able to serve fast mode.
    for name, files in PROFILES.items():
        assert set(FAST_FILES).issubset(files), name


def test_cascade_and_deep_are_refused_when_the_deep_stack_is_absent():
    from ampscan.models.service import AMPscanService, DeepStackUnavailable

    svc = AMPscanService.__new__(AMPscanService)  # no weights needed for this check
    svc.has_deep_stack = False
    assert svc.supported_modes == ["fast"]
    svc._check_mode("fast")
    for mode in ("cascade", "deep"):
        try:
            svc._check_mode(mode)
        except DeepStackUnavailable:
            continue
        raise AssertionError(f"mode {mode!r} should have been refused")

    svc.has_deep_stack = True
    assert svc.supported_modes == ["fast", "cascade", "deep"]
    for mode in ("fast", "cascade", "deep"):
        svc._check_mode(mode)
