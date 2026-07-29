#!/usr/bin/env python3
"""
Build and publish the package to PyPI (or TestPyPI).

Single script that runs the official flow from the Python Packaging User Guide:
https://packaging.python.org/en/latest/guides/section-build-and-publish/

Usage (from repository root):
    python scripts/publish_to_pypi.py              # Build + upload to PyPI
    python scripts/publish_to_pypi.py --test        # Build + upload to TestPyPI
    python scripts/publish_to_pypi.py --dry-run     # Build + check only, no upload

Requirements:
    pip install build twine

Credentials (use one):
    - Put a .pypirc file in the project root (copy from scripts/pypirc.example,
      rename to .pypirc, replace YOUR_TOKEN with your PyPI API token). This script
      will use it automatically. .pypirc is in .gitignore and must not be committed.
    - Or set TWINE_USERNAME=__token__ and TWINE_PASSWORD=<token>.
    - Or twine will prompt when uploading.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path


def get_repo_root():
    root = Path(__file__).resolve().parent.parent
    if not (root / "pyproject.toml").exists():
        return None, None
    return root, root / "pyproject.toml"


def get_version(pyproject_path: Path) -> str:
    text = pyproject_path.read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
    return m.group(1) if m else "?"


def get_name(pyproject_path: Path) -> str:
    text = pyproject_path.read_text(encoding="utf-8")
    m = re.search(r'^name\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
    return m.group(1) if m else "?"


def run(cmd, cwd, check=True):
    r = subprocess.run(cmd, cwd=cwd, shell=False)
    if check and r.returncode != 0:
        sys.exit(r.returncode)
    return r.returncode


def main():
    parser = argparse.ArgumentParser(
        description="Build and publish the package to PyPI (or TestPyPI)."
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Upload to TestPyPI instead of PyPI (https://test.pypi.org/legacy/)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only build and run twine check; do not upload.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove dist/ before building (avoids stale artifacts).",
    )
    args = parser.parse_args()

    repo_root, pyproject = get_repo_root()
    if repo_root is None:
        print("Error: pyproject.toml not found. Run from repository root.")
        sys.exit(1)

    pkg_name = get_name(pyproject)
    version = get_version(pyproject)
    dist_dir = repo_root / "dist"

    print("--- Build and Publish (Python Packaging User Guide) ---")
    print(f"Package: {pkg_name}  Version: {version}")
    if args.test:
        print("Target: TestPyPI (https://test.pypi.org/legacy/)")
    elif not args.dry_run:
        print("Target: PyPI (https://pypi.org/)")
    if args.dry_run:
        print("Mode: dry-run (build + check only, no upload)")
    print()

    # 0. Ensure build and twine are installed
    r = subprocess.run(
        [sys.executable, "-m", "build", "--version"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        print("Installing build and twine...")
        run([sys.executable, "-m", "pip", "install", "build", "twine"], cwd=repo_root)
        print()

    # 1. Optional: clean dist/
    if args.clean and dist_dir.exists():
        for f in dist_dir.iterdir():
            f.unlink()
        print("Cleaned dist/")

    # 2. Build (python -m build) — generates sdist + wheel in dist/
    print("Step 1: Building package (python -m build)...")
    run([sys.executable, "-m", "build"], cwd=repo_root)
    if not dist_dir.exists():
        print("Error: dist/ was not created.")
        sys.exit(1)
    files = list(dist_dir.glob("*"))
    print(f"         Created: {[f.name for f in files]}")
    print()

    # 3. Check (twine check dist/*)
    print("Step 2: Checking distributions (twine check)...")
    run([sys.executable, "-m", "twine", "check"] + [str(f) for f in files], cwd=repo_root)
    print("         Check passed.")
    print()

    if args.dry_run:
        print("Dry-run done. To upload, run without --dry-run.")
        if args.test:
            print("  For TestPyPI: python scripts/publish_to_pypi.py --test")
        else:
            print("  For PyPI:     python scripts/publish_to_pypi.py")
        return 0

    # 4. Upload (twine upload); use .pypirc in project root if present
    print("Step 3: Uploading...")
    pypirc = repo_root / ".pypirc"
    upload_cmd = [sys.executable, "-m", "twine", "upload"]
    if pypirc.exists():
        upload_cmd.extend(["--config-file", str(pypirc)])
    upload_cmd.extend([str(f) for f in files])
    if args.test:
        upload_cmd.extend(["--repository", "testpypi"])
    run(upload_cmd, cwd=repo_root)

    print()
    if args.test:
        print("Published to TestPyPI.")
        print("Install with: pip install --index-url https://test.pypi.org/simple/ --no-deps", pkg_name)
    else:
        print("Published to PyPI.")
        print("Install with: pip install", pkg_name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
