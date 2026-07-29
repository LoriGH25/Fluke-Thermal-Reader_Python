#!/usr/bin/env python3
"""
Build the fluke-thermal-reader package for distribution (sdist + wheel).

Run from the repository root:
    python scripts/build.py

Requires: pip install build twine
"""

import subprocess
import sys
from pathlib import Path


def main():
    repo_root = Path(__file__).resolve().parent.parent
    if not (repo_root / "pyproject.toml").exists():
        print("Error: pyproject.toml not found. Run from repo root or ensure scripts/build.py is in scripts/.")
        sys.exit(1)

    # Build sdist and wheel
    print("Building package (sdist + wheel)...")
    r = subprocess.run(
        [sys.executable, "-m", "build"],
        cwd=repo_root,
        capture_output=False,
    )
    if r.returncode != 0:
        print("Build failed.")
        sys.exit(r.returncode)

    dist = repo_root / "dist"
    if not dist.exists():
        print("Error: dist/ was not created.")
        sys.exit(1)

    files = list(dist.glob("*"))
    print(f"Created: {[f.name for f in files]}")

    # Check with twine
    print("Running twine check...")
    dist_files = [str(f) for f in files]
    r2 = subprocess.run(
        [sys.executable, "-m", "twine", "check"] + dist_files,
        cwd=repo_root,
        capture_output=False,
    )
    if r2.returncode != 0:
        print("twine check reported issues (see above).")
        sys.exit(r2.returncode)

    print("Build OK. To upload to PyPI run:")
    print("  twine upload dist/*")
    print("(Use __token__ as username and your PyPI API token as password.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
