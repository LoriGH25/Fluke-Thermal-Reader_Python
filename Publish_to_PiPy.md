
## Publishing to PyPI

The build/check/upload flow is automated by `scripts/publish_to_pypi.py` (see also
`scripts/build.py` for a build-and-check-only variant). Prefer these scripts over running
`build`/`twine` by hand — they keep the two steps consistent.

### Pre-release checklist

1. **Run the full test suite** (see the "Development and testing" section of `README.md`) — all
   tests must pass.
2. **Bump the version** in **both**:
   - `pyproject.toml` (`version = "..."`)
   - `fluke_thermal_reader/__init__.py` (`__version__ = "..."`)
3. **Update the changelog** in `README.md`.

### Build and check only (no upload)

```bash
pip install build twine
python scripts/publish_to_pypi.py --dry-run
```

This builds the sdist + wheel into `dist/` and runs `twine check` on them, without uploading
anything. Pass `--clean` to remove stale files from `dist/` first.

### Publish to TestPyPI (recommended before a real release)

```bash
python scripts/publish_to_pypi.py --test
```

Then verify the install works:
```bash
pip install --index-url https://test.pypi.org/simple/ --no-deps fluke-thermal-reader
```

### Publish to PyPI

```bash
python scripts/publish_to_pypi.py
```

### Credentials

Use one of:
- Copy `scripts/pypirc.example` to `.pypirc` in the repository root and fill in your PyPI API
  token(s) (create one at [pypi.org/manage/account/token](https://pypi.org/manage/account/token/)
  — username `__token__`, password = the token). `.pypirc` is git-ignored; never commit it.
- Set `TWINE_USERNAME=__token__` and `TWINE_PASSWORD=<token>` as environment variables.
- Leave both unset and `twine` will prompt interactively.

After a successful publish, users can install with:
```bash
pip install fluke-thermal-reader
```
