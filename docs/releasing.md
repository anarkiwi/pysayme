# CI and releasing

## CI

`.github/workflows/ci.yml` runs on pushes to `main` and on pull requests:

- **lint**: `black --check` and `pylint` over `src`, `tests` and `tools`, on Python 3.13.
- **test**: `pytest` with xdist on Python 3.12–3.14; line and branch coverage of at
  least 85% is measured on 3.14 (and in **arrays**), the other two run `--no-cov`.
  pysayme's own `[tool.pysayme]` table makes the suite gate pysayme against its own
  dependencies.
- **macos** runs a Python 3.12 smoke suite for CLI checks, tracing, external roots,
  worker isolation, fresh probe replay and memory counters. It also checks
  NumPy 1.26 introspection.
- **arrays**: the same suite on Python 3.13 with the `arrays` dependency group (CPU-only
  torch, numba, array-api-strict), which the tests of tensors and numba kernels need;
  then `tools/coverage_floor.py` holds every module to the floor on its own.
- **build**: builds the sdist and wheel, runs `twine check --strict`, and runs the
  wheel's console script.

Dependabot updates `uv.lock` and the workflow actions weekly.

## Releasing to PyPI

Versions come from git tags (hatch-vcs).

`.github/workflows/release.yml` builds and publishes when a GitHub release is
published. It uses PyPI trusted publishing (OIDC), so no API token is stored.

One-time setup:

1. On PyPI, add a trusted publisher for the project `pysayme`. If the project does
   not exist yet, add it as a pending publisher. Use these values:
   - owner: `anarkiwi`
   - repository: `pysayme`
   - workflow: `release.yml`
   - environment: `pypi`
2. On GitHub, create the environment `pypi` under Settings → Environments.
   Optionally, restrict it to tags and require reviewers.

To release, tag and publish a release:

```
git tag v0.1.0 && git push origin v0.1.0
gh release create v0.1.0 --generate-notes
```
