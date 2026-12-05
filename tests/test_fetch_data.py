"""Offline tests for the license-aware dataset downloader (`experiments/fetch_data.py`)."""

import os
from pathlib import Path
import subprocess
import sys

from experiments.fetch_data import DATASETS, load_defi_manifest

ROOT = Path(__file__).resolve().parents[1]


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{existing}" if existing else str(ROOT)
    return subprocess.run(
        [sys.executable, "-m", "experiments.fetch_data", *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )


def test_registry_completeness_and_defi_manifest():
    expected_keys = {
        "sleep_edf",
        "bidsleep",
        "tanouchi",
        "stackoverflow",
        "mooc",
        "helpdesk",
        "hematopoiesis",
        "ying_sleep",
        "si_ecoli",
        "defi",
        "stem_cells",
        "influenza",
    }
    assert set(DATASETS.keys()) == expected_keys
    for spec in DATASETS.values():
        assert spec.dataset_license and spec.license_url and spec.citation
        assert spec.fetch_mode in ("auto", "manual", "builtin")
    # Non-commercial / unspecified-license datasets must NOT be flagged permissive
    for key in ("hematopoiesis", "si_ecoli", "mooc", "helpdesk", "defi"):
        assert not DATASETS[key].permissive
    # Permissive open-access datasets
    for key in ("sleep_edf", "bidsleep", "tanouchi", "stackoverflow", "ying_sleep", "stem_cells"):
        assert DATASETS[key].permissive
    manifest = load_defi_manifest()
    assert len(manifest) == 16
    assert all(len(v) == 64 for v in manifest.values())


def test_cli_list_licenses_env_and_license_gate():
    r_list = _run("--list")
    assert r_list.returncode == 0
    assert "sleep_edf" in r_list.stdout and "ODC-By 1.0" in r_list.stdout

    r_lic = _run("--licenses", "--dataset", "sleep_edf", "hematopoiesis")
    assert r_lic.returncode == 0
    assert "Open Access" in r_lic.stdout and "CC BY-NC-ND 4.0" in r_lic.stdout

    r_env = _run("--env")
    assert r_env.returncode == 0
    for var in ("DRN_MOOC_CSV", "DRN_SO_DIR", "DRN_DEFI_DIR", "DRN_HELPDESK_DIR", "DRN_HEMA_FILE", "DRN_SLEEP_DIR", "DRN_ECOLI_DIR"):
        assert f"export {var}=" in r_env.stdout

    # Must refuse to download without explicit --accept-licenses
    r_refuse = _run("--dataset", "helpdesk")
    assert r_refuse.returncode == 2
    assert "--accept-licenses" in r_refuse.stderr

    # Built-in datasets succeed with --verify-only and zero network calls
    r_builtin = _run("--dataset", "influenza", "stem_cells", "--verify-only")
    assert r_builtin.returncode == 0
    assert "built-in" in r_builtin.stdout
