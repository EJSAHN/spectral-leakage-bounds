import os
import sys
from pathlib import Path

_ENV_ROOT = Path(sys.executable).resolve().parent
for _sub in ("Library\\bin", "Library\\mingw-w64\\bin", "DLLs"):
    _p = _ENV_ROOT / _sub
    if _p.exists():
        os.environ["PATH"] = str(_p) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(_p))
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import importlib
import subprocess

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"


def run_step(script_name: str):
    cmd = [sys.executable, str(SCRIPTS / script_name)]
    print(f"Running {script_name} ...", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        sys.exit(res.returncode)


def run_unit_tests_only():
    sys.path.insert(0, str(SCRIPTS))
    ut_mod = importlib.import_module("unit_tests_and_pilot")
    rep = ut_mod.run_unit_tests()
    assert all(v["status"] == "PASS" for v in rep.values())
    print("Clean-room unit tests UT1-UT4: ALL PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Reproduce spectral validation leakage, blind auditing, and scan allocation analyses.")
    parser.add_argument(
        "--mode",
        choices=("unit-tests", "figures", "full"),
        default="unit-tests",
        help="unit-tests: verify UT1-UT4 without downloading raw data; figures: regenerate Figures 1-4 from archived results; full: fetch/verify all 20 datasets and re-run end-to-end.",
    )
    args = parser.parse_args()
    if args.mode == "unit-tests":
        run_unit_tests_only()
    elif args.mode == "figures":
        run_step("generate_figures.py")
    else:
        run_step("fetch_sources.py")
        run_step("unit_tests_and_pilot.py")
        run_step("locked_external_validation.py")
        run_step("expanded_diagnostics.py")
        run_step("sklearn18_sensitivity.py")
        run_step("generate_figures.py")


if __name__ == "__main__":
    main()
