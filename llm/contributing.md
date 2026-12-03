# Contributing rules

These rules apply to humans and AI agents alike.

## Writing (docstrings, documentation, notebooks)
- Write like a scientist: state what is computed, the inputs and outputs with units and
  conventions, and a reference when the method comes from a paper. Nothing more.
- No filler, no promotional tone, no restating what the code obviously does.
- Single source of truth: each fact is written in one place; elsewhere, link to it.

## Tests
- Location: `test/<Subpackage>/<module>_test.py`, mirroring `herculens/`. Test file names must be
  unique across `test/` (there are no `__init__.py` files), hence prefixes such as
  `test/LightModel/Profiles/light_pixelated_test.py`.
- Coverage target: at least 90% of lines in `herculens/`, excluding the deprecated
  `herculens/Inference/legacy/` (see `[coverage:run]` in `setup.cfg`). New code comes with tests.
- Use plain `pytest`, `numpy.testing` and basic JAX (`jit`, `grad`, `vmap`). Use more advanced
  tooling only if it brings a substantial gain in speed or clarity.
- Keep each test short and readable top to bottom. When the checked property is not obvious,
  add a one-line comment saying what it is (e.g. "deflection is the gradient of the potential").
- Reference values come from analytic results, from an independent implementation
  (e.g. lenstronomy, caustics, PyAutoLens), or from a consistency relation; say which in the test.
- Enable double precision only where numerical comparisons need it:
  `jax.config.update("jax_enable_x64", True)`.
- Tests needing an optional package start with `pytest.importorskip("<package>")`.
- The command used in CI is in [`.github/workflows/ci_tests.yml`](../.github/workflows/ci_tests.yml).

## Process for AI agents
- Do not push or open pull requests; a maintainer does it after review.
- Report suspected bugs in the source rather than silently changing behaviour.
- Ask when a physical convention, expected value or intended behaviour is unclear.
