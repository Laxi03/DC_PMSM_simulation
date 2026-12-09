# Contributing

Use Python 3.12, install with `python -m pip install -e '.[rl]'`, and run
`python -m unittest discover -s tests -v`. The classical baseline tests also
run without the learning extra.

When changing the simulator, state which equations, defaults, reference
profiles, or sampling assumptions change. When changing training, record the
seed, interaction budget, and task. Do not commit outputs, checkpoint binaries,
vendor datasheets, or machine-specific settings. Only load trusted checkpoints.

## Useful contributions

Contributions to installation instructions, units and equations, reproducibility,
controller interfaces and targeted regression coverage are welcome. See the
[research roadmap](docs/roadmap.md) for priorities. Start with a small issue
describing the problem and a proposed change; discussion is especially useful
before altering dynamics or the experiment protocol.

For a reproducible bug report, include the source commit, Python/dependency
versions, exact command, configuration and seed, expected behavior, observed
behavior and a minimal traceback or example. Remove machine-specific paths and
private information.

For experimental claims, follow the [benchmark protocol](docs/benchmarking.md).
Label smoke tests as smoke tests, retain failed cases, and avoid conclusions
based only on reward or a single selected run. Describe what you verified in
the pull request and identify any checks you could not run.
