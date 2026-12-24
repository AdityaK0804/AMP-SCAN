"""Guards for the fast-mode-only deployment image (see /Dockerfile).

The deployment image installs neither torch nor transformers, so `fast` mode must import
and serve without them. These tests fail if a top-level import of the deep-learning stack
creeps back into the serving path, which would silently add gigabytes to the image.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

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


def _bare_service(*, deep_stack: bool, teacher: bool, v31_dir=None):
    """A service object with the two Stage 2 flags set, without touching the filesystem.

    `v31_dir` must point somewhere with no teacher artifacts in it, because
    `teacher_artifacts_present()` deliberately re-stats the directory whenever the flag is
    False, so that a `--profile deep` fetch is picked up by a running process. Defaulting
    to the real `models/v31` made these tests pass only while the checkout had no weights:
    once a developer trained or fetched any, the re-stat found the real artifacts and the
    flag flipped under the test. Use a directory that is empty by construction.
    """
    from ampscan.models.service import AMPscanService

    svc = AMPscanService.__new__(AMPscanService)
    svc.has_deep_stack = deep_stack
    svc.has_teacher_artifacts = teacher
    svc.v31_dir = Path(v31_dir) if v31_dir is not None else Path(tempfile.mkdtemp()) / "v31"
    return svc


def test_cascade_and_deep_are_refused_when_the_deep_stack_is_absent():
    from ampscan.models.service import DeepStackUnavailable

    svc = _bare_service(deep_stack=False, teacher=False)
    assert svc.supported_modes == ["fast"]
    svc._check_mode("fast")
    for mode in ("cascade", "deep"):
        try:
            svc._check_mode(mode)
        except DeepStackUnavailable as exc:
            assert "torch" in str(exc)
            continue
        raise AssertionError(f"mode {mode!r} should have been refused")


def test_cascade_and_deep_are_refused_when_only_the_teacher_artifacts_are_missing():
    """A fast-profile weight download must not advertise modes that would then 500."""
    from ampscan.models.service import DeepStackUnavailable

    svc = _bare_service(deep_stack=True, teacher=False)
    assert svc.supported_modes == ["fast"]
    assert svc.stage2_available is False
    svc._check_mode("fast")
    for mode in ("cascade", "deep"):
        try:
            svc._check_mode(mode)
        except DeepStackUnavailable as exc:
            assert "teacher" in str(exc)
            continue
        raise AssertionError(f"mode {mode!r} should have been refused")


def test_all_three_modes_pass_once_libraries_and_teacher_weights_are_present():
    svc = _bare_service(deep_stack=True, teacher=True)
    assert svc.supported_modes == ["fast", "cascade", "deep"]
    for mode in ("fast", "cascade", "deep"):
        svc._check_mode(mode)


def test_weight_fetcher_and_service_share_one_models_root(tmp_path):
    """The downloader's destination and the service's load path must not diverge.

    Both read `AMPSCAN_MODELS_DIR`, so a container that points weights somewhere other
    than the repository tree still serves them instead of answering 503.
    """
    probe = (
        "import sys\n"
        "from ampscan.constants import MODELS_DIR\n"
        "from ampscan.models.service import AMPscanService\n"
        "from ampscan.models.fetch_weights import main as fetch_main\n"
        "print(MODELS_DIR)\n"
        "print(AMPscanService.__init__.__defaults__[0])\n"
        # The fetcher must also start cleanly with no repo configured.
        "import contextlib, io\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        "    rc = fetch_main(['--allow-missing'])\n"
        "print('ok' if rc == 0 else f'exit {rc}')\n"
    )
    env = dict(os.environ)
    env["AMPSCAN_MODELS_DIR"] = str(tmp_path / "weights")
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    models_dir, default_v31, status = proc.stdout.strip().splitlines()
    assert models_dir == str(tmp_path / "weights")
    assert default_v31 == str(tmp_path / "weights" / "v31")
    assert status == "ok"


def test_shap_drivers_degrade_instead_of_raising():
    """`include_shap` on a deployment without the teacher bundle must not 500."""
    import numpy as np

    from ampscan.models.service import AMPscanService

    svc = AMPscanService.__new__(AMPscanService)

    def _boom(_row, top_k=8):
        raise FileNotFoundError("teacher_bundle.joblib")

    svc.shap_drivers_one = _boom
    drivers, error = AMPscanService.try_shap_drivers(svc, np.zeros(497), top_k=8)
    assert drivers == []
    assert "unavailable" in error


def test_teacher_artifacts_appearing_after_startup_unblock_stage_two(tmp_path):
    """The 503 tells callers to fetch the deep profile; doing so must take effect."""
    from ampscan.models.service import AMPscanService, DeepStackUnavailable

    svc = _bare_service(deep_stack=True, teacher=False, v31_dir=tmp_path)
    try:
        svc._check_mode("deep")
    except DeepStackUnavailable:
        pass
    else:
        raise AssertionError("deep should be refused while the teacher weights are absent")

    (tmp_path / "teacher_bundle.joblib").write_bytes(b"x")
    (tmp_path / "v31_multiscale_cnn.onnx").write_bytes(b"x")

    # Same process, no restart.
    assert AMPscanService.teacher_artifacts_present(svc) is True
    assert svc.supported_modes == ["fast", "cascade", "deep"]
    svc._check_mode("deep")


def test_forced_refresh_drops_optional_weights_the_new_source_lacks(tmp_path):
    """Switching repos must not leave one repo's safety heads beside another's student."""
    pytest.importorskip("huggingface_hub")
    from huggingface_hub.errors import EntryNotFoundError

    from ampscan.models import fetch_weights as fw

    stale = tmp_path / "v3" / "safety_hemolysis.joblib"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old-repo-weights")

    src = tmp_path / "src"
    src.mkdir()

    def fake_download(repo_id, filename, revision, token, repo_type):
        if filename.startswith("v3/"):  # the new source is classifier-only
            raise EntryNotFoundError(f"{filename} not found")
        out = src / filename.replace("/", "_")
        out.write_bytes(b"new-repo-weights")
        return str(out)

    import huggingface_hub

    original = huggingface_hub.hf_hub_download
    huggingface_hub.hf_hub_download = fake_download
    try:
        fw.fetch_weights(repo_id="user/classifier-only", dest=tmp_path, profile="all", force=True)
    finally:
        huggingface_hub.hf_hub_download = original

    assert not stale.exists(), "optional weights absent from the new source must be removed"
    assert (tmp_path / "v31" / "ampscan_fast_student.onnx").read_bytes() == b"new-repo-weights"


def test_path_prefix_stripping_serves_both_prefixed_and_bare_paths():
    """Vercel forwards `/api/...` to the container instead of stripping it.

    The docs are explicit that the service receives the original path, so without this
    the deployed API would 404 on every route while working perfectly in local dev,
    where the Next.js rewrite strips the prefix first. Both shapes must work.
    """
    from fastapi.testclient import TestClient

    from services.predict_api.main import _StripPathPrefix, app

    client = TestClient(_StripPathPrefix(app, "/api"))

    prefixed = client.get("/api/health")
    assert prefixed.status_code == 200
    assert prefixed.json()["version"] == "3.1.0"

    # A proxy that already stripped the prefix must keep working through the same image.
    bare = client.get("/health")
    assert bare.status_code == 200

    # A path that merely starts with the same letters is not a prefix match.
    assert client.get("/apifoo").status_code == 404


def test_blob_weight_source_needs_a_token():
    """A misconfigured blob store must fail loudly, not boot a weightless container."""
    from ampscan.models.fetch_weights import fetch_weights_blob

    with pytest.raises(SystemExit, match="No Blob token"):
        fetch_weights_blob(
            base_url="https://store.private.blob.vercel-storage.com/ampscan/",
            dest=ROOT / "models",
            profile="fast",
            token=None,
        )
