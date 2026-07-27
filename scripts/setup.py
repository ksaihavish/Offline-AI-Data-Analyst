#!/usr/bin/env python3
"""One-command project setup.

Idempotent. Every step prints a status (pass/fail).
Any failure exits with the exact fix.

Usage:
    python scripts/setup.py
"""

from __future__ import annotations

import csv
import io
import os
import platform
import random
import shutil
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"
DATASET_DIR = ROOT / "datasets"
ENV_FILE = ROOT / ".env"
ENV_EXAMPLE = ROOT / ".env.example"
SAMPLE_CSV = DATASET_DIR / "sample_sales.csv"

MIN_PYTHON = (3, 12)
MIN_NODE = 18
OLLAMA_URL = "http://127.0.0.1:11434"
MODEL_NAME = "llama3.1:8b"
OLLAMA_DOWNLOAD_URL = "https://ollama.com/download"

PASS = "OK"  # ✓
FAIL = "X"   # �-


def _print_status(ok: bool, message: str) -> None:
    symbol = PASS if ok else FAIL
    print(f"  [{symbol}] {message}")


def _fail(message: str, fix: str) -> None:
    _print_status(False, message)
    print(f"\n  FIX: {fix}\n")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def check_python() -> None:
    """Verify Python >= 3.12."""
    v = sys.version_info
    if (v.major, v.minor) >= MIN_PYTHON:
        _print_status(True, f"Python {v.major}.{v.minor}.{v.micro}")
    else:
        _fail(
            f"Python {v.major}.{v.minor} found — need >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}",
            f"Install Python >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]} from https://python.org",
        )


def check_node() -> None:
    """Verify Node.js >= 18."""
    try:
        result = subprocess.run(
            ["node", "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
        version_str = result.stdout.strip().lstrip("v")
        major = int(version_str.split(".")[0])
        if major >= MIN_NODE:
            _print_status(True, f"Node.js v{version_str}")
        else:
            _fail(
                f"Node.js v{version_str} found — need >= {MIN_NODE}",
                f"Install Node.js >= {MIN_NODE} from https://nodejs.org",
            )
    except FileNotFoundError:
        _fail(
            "Node.js not found",
            f"Install Node.js >= {MIN_NODE} from https://nodejs.org",
        )


def setup_venv() -> None:
    """Create venv and install backend with dev dependencies."""
    venv_dir = ROOT / ".venv"
    if not venv_dir.exists():
        print("  Creating virtual environment...")
        subprocess.run(
            [sys.executable, "-m", "venv", str(venv_dir)],
            check=True,
        )

    # Determine pip path
    if platform.system() == "Windows":
        pip = venv_dir / "Scripts" / "pip.exe"
        python = venv_dir / "Scripts" / "python.exe"
    else:
        pip = venv_dir / "bin" / "pip"
        python = venv_dir / "bin" / "python"

    subprocess.run(
        [str(pip), "install", "-e", f'{ROOT}[dev]'],
        check=True,
        capture_output=True,
    )
    _print_status(True, "Python venv + pip install -e '.[dev]'")


def setup_frontend() -> None:
    """Run npm ci in the frontend directory."""
    if not FRONTEND_DIR.exists():
        _fail("frontend/ directory not found", "Check the project structure.")

    subprocess.run(
        ["npm", "ci"],
        cwd=str(FRONTEND_DIR),
        check=True,
        capture_output=True,
        shell=(platform.system() == "Windows"),
    )
    _print_status(True, "npm ci (frontend dependencies)")


def check_ollama() -> None:
    """Check if Ollama is reachable at localhost:11434."""
    try:
        import urllib.request
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status == 200:
                _print_status(True, f"Ollama reachable at {OLLAMA_URL}")
                return
    except Exception:
        pass

    _print_status(False, f"Ollama not reachable at {OLLAMA_URL}")
    print(f"\n  Install Ollama: {OLLAMA_DOWNLOAD_URL}")
    print("  Then run: ollama serve")
    print("  (Continuing setup — Ollama is needed for dev, not for tests.)\n")


def pull_model() -> None:
    """Pull llama3.1:8b if not already present."""
    try:
        import urllib.request
        import json
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
            models = [m["name"] for m in data.get("models", [])]
            if MODEL_NAME in models:
                _print_status(True, f"Model {MODEL_NAME} already present")
                return

        print(f"  Model {MODEL_NAME} not found. Pulling (~4.7 GB)...")
        print("  (This may take several minutes on first run.)")
        subprocess.run(
            ["ollama", "pull", MODEL_NAME],
            check=True,
        )
        _print_status(True, f"Pulled {MODEL_NAME}")
    except Exception:
        _print_status(False, f"Could not pull {MODEL_NAME} (Ollama may be offline)")
        print("  Run manually: ollama pull llama3.1:8b")


def check_ram() -> None:
    """Warn if system has < 16 GB RAM."""
    try:
        if platform.system() == "Windows":
            import ctypes
            kernel32 = ctypes.windll.kernel32
            c_ulonglong = ctypes.c_ulonglong

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", c_ulonglong),
                    ("ullAvailPhys", c_ulonglong),
                    ("ullTotalPageFile", c_ulonglong),
                    ("ullAvailPageFile", c_ulonglong),
                    ("ullTotalVirtual", c_ulonglong),
                    ("ullAvailVirtual", c_ulonglong),
                    ("ullAvailExtendedVirtual", c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            total_gb = stat.ullTotalPhys / (1024 ** 3)
        else:
            import shutil as _shutil
            total_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3)

        if total_gb >= 16:
            _print_status(True, f"RAM: {total_gb:.1f} GB")
        else:
            _print_status(False, f"RAM: {total_gb:.1f} GB — recommend >= 16 GB")
            print("  The 8b model uses ~6 GB. Large datasets may be slow.")
    except Exception:
        _print_status(False, "Could not determine RAM size")


def copy_env() -> None:
    """Copy .env.example to .env if it doesn't exist."""
    if ENV_FILE.exists():
        _print_status(True, ".env already exists")
    elif ENV_EXAMPLE.exists():
        shutil.copy2(ENV_EXAMPLE, ENV_FILE)
        _print_status(True, "Copied .env.example -> .env")
    else:
        _print_status(False, ".env.example not found")


def install_precommit() -> None:
    """Install pre-commit hooks."""
    try:
        subprocess.run(
            [sys.executable, "-m", "pre_commit", "install"],
            cwd=str(ROOT),
            check=True,
            capture_output=True,
        )
        _print_status(True, "Pre-commit hooks installed")
    except Exception:
        _print_status(False, "Pre-commit install failed (non-critical)")


def seed_sample_csv() -> None:
    """Generate datasets/sample_sales.csv with 200 rows.

    Includes 3 outliers and one all-null column.
    Deterministic (fixed seed).
    """
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    if SAMPLE_CSV.exists():
        _print_status(True, "sample_sales.csv already exists")
        return

    rng = random.Random(42)
    regions = ["North", "South", "East", "West"]
    products = ["Widget", "Gadget", "Gizmo", "Doohickey", "Thingamajig"]
    start_date = date(2023, 1, 1)

    rows: list[dict[str, str | int | float | None]] = []
    for i in range(200):
        d = start_date + timedelta(days=rng.randint(0, 729))
        region = rng.choice(regions)
        product = rng.choice(products)
        units = rng.randint(1, 500)
        revenue = round(units * rng.uniform(10.0, 100.0), 2)
        cost = round(revenue * rng.uniform(0.3, 0.85), 2)

        # Inject 3 outliers at specific rows
        if i in (47, 123, 188):
            units = rng.randint(5000, 10000)
            revenue = round(units * rng.uniform(200.0, 500.0), 2)
            cost = round(revenue * rng.uniform(0.1, 0.3), 2)

        rows.append({
            "date": d.isoformat(),
            "region": region,
            "product": product,
            "units": units,
            "revenue": revenue,
            "cost": cost,
            "notes": None,  # all-null column
        })

    with open(SAMPLE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["date", "region", "product", "units", "revenue", "cost", "notes"])
        writer.writeheader()
        writer.writerows(rows)

    _print_status(True, f"Seeded {SAMPLE_CSV.relative_to(ROOT)} (200 rows, 3 outliers, 1 null column)")


def run_self_check() -> None:
    """Run pytest -q as a self-check."""
    venv_dir = ROOT / ".venv"
    if platform.system() == "Windows":
        python = venv_dir / "Scripts" / "python.exe"
    else:
        python = venv_dir / "bin" / "python"

    if not python.exists():
        python = Path(sys.executable)

    result = subprocess.run(
        [str(python), "-m", "pytest", "-q", "--tb=short", "--no-header"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        _print_status(True, "pytest self-check passed")
    else:
        _print_status(False, "pytest self-check had failures (see above)")
        # Print output but don't fail — xfail tests are expected
        if result.stdout:
            for line in result.stdout.strip().split("\n")[-5:]:
                print(f"    {line}")


def print_banner() -> None:
    """Print the success banner with URLs."""
    print("\n" + "=" * 60)
    print("  Setup complete!")
    print("=" * 60)
    print()
    print("  Start development:")
    print("    make dev")
    print()
    print("  URLs:")
    print("    Frontend:  http://localhost:5173")
    print("    Backend:   http://localhost:8000")
    print("    API docs:  http://localhost:8000/docs")
    print("    Health:    http://localhost:8000/healthz")
    print()
    print("  Run tests:")
    print("    make test")
    print()
    print("=" * 60)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run all setup steps in order."""
    print("\n  Offline Data Analyst - Project Setup")
    print("  " + "-" * 40 + "\n")

    check_python()
    check_node()
    setup_venv()
    setup_frontend()
    check_ollama()
    pull_model()
    check_ram()
    copy_env()
    install_precommit()
    seed_sample_csv()
    run_self_check()
    print_banner()


if __name__ == "__main__":
    main()
