# Motor Control Benchmark Suite

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25025523.svg)](https://doi.org/10.5281/zenodo.25025523)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)](pyproject.toml)
[![NumPy](https://img.shields.io/badge/NumPy-required-blue)](pyproject.toml)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-required-blue)](pyproject.toml)
[![Gymnasium RL](https://img.shields.io/badge/Gymnasium-RL-green)](pyproject.toml)
[![Stable-Baselines3 TD3](https://img.shields.io/badge/Stable--Baselines3-TD3-green)](docs/usage.md)
[![Research prototype](https://img.shields.io/badge/Status-research_prototype-orange)](#scope)
[![MIT](https://img.shields.io/badge/License-MIT-blue)](LICENSE)

Simulate brushed DC and permanent-magnet synchronous motor (PMSM) drives with
classical PI/FOC and **TD3** controllers. The project covers current and speed
tracking with continuous motor dynamics, actuator constraints, and seeded
reference profiles.

## Why this project exists

The goal is to make electric-drive control experiments easier to inspect and reproduce with free Python tools, without requiring MATLAB/Simulink. Students and researchers can run classical baselines, inspect the motor dynamics and experiment with learned controllers. This is an early-stage research codebase; it does not claim established community adoption.

## Evidence and next steps

The documented 128-transition TD3 run is a smoke test, not a quantitative research result. Historical PI/FOC and TD3 cases are not automatically matched comparisons. See the [benchmark protocol](docs/benchmarking.md) for the evidence needed before drawing performance conclusions and the [research roadmap](docs/roadmap.md) for planned work.

## Historical quantitative results

Selected values from Table 5.6, printed page 40 (PDF page 47), of the [BSc thesis](https://github.com/Laxi03/laxi03.github.io/blob/d52ac30dee3ffd8c8aba5ecb1e0a27c28e51989b/public/pdf/bsc-thesis.pdf):

| Metric (as reported) | PI | TD3 |
| --- | ---: | ---: |
| Rise time [s] | 0.00900 | 0.00760 |
| Peak overshoot [%] | 32.800 | 9.014 |
| RMS applied voltage [V] | 8.930 | 12.281 |

These are historical thesis values, transcribed from the published table, not fresh measurements of the current package. The current repository explicitly warns that historical baseline and TD3 assumptions differ. The table therefore does not establish a matched benchmark for the current source or a general TD3 advantage. See [provenance and limitations](docs/results.md).

## Cite the software

The [v0.1.0 source release](https://doi.org/10.5281/zenodo.25025523) is archived on Zenodo. Cite this version for experiments based on it, and record the source revision and configuration. The [all-version DOI](https://doi.org/10.5281/zenodo.25025522) identifies the software across releases. Citation metadata is in [CITATION.cff](CITATION.cff).

## Related research

- Kun László Ákos, [Simulation of Controlled Electric Drives in a Python-Based Environment](https://github.com/Laxi03/laxi03.github.io/blob/d52ac30dee3ffd8c8aba5ecb1e0a27c28e51989b/public/pdf/bsc-thesis.pdf), BSc thesis, January 2026.
- Author: [ORCID 0009-0005-7903-3810](https://orcid.org/0009-0005-7903-3810).
- [Release and DOI checklist](docs/releasing.md).

## Quick start

Use Python 3.12. From the repository directory:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .

td3-control baseline --motor dc --task speed
td3-control baseline --motor pmsm --task current
```

The baseline commands need no checkpoint or PyTorch. Each writes a tracking
figure, raw signals, metrics and settings under `outputs/`. Add `--show` to
display the figure as well.

## Train and evaluate TD3

```sh
python -m pip install '.[rl]'
td3-control train --motor dc --task current --run smoke --steps 128
td3-control eval --motor dc --task current --checkpoint models/dc/current/smoke/model.zip
```

The 128-transition run is a software smoke test, not a trained research result.
See the [usage guide](docs/usage.md) for all motor/task combinations, rotor modes,
PMSM disturbances, historical checkpoints, and the output format.

## Repository layout

```text
src/td3_drive_control/
  dc/           Brushed DC dynamics, PI and TD3 environments
  pmsm/         dq dynamics, FOC and TD3 environments
  cli.py        Single command-line entry point
  experiments.py, training.py, evaluation.py
tests/         Determinism, simulation and CLI checks
docs/          Usage and experiment scope
.github/       Wheel build and smoke-test workflow
```

## Scope

This is the original **TD3 study**, not the separate
[PPO and ICM project](https://github.com/Laxi03/ppo-electric-drive-control).
The simulators and controller assumptions differ across the historical cases;
the repository does not claim that independently generated PI/FOC and TD3
traces are matched trials. It is not a hardware controller or a safety proof.

Checkpoints, vendor PDFs and generated images are not in the current source
tree. The previous research snapshot remains in Git history at
[`da90b3e`](https://github.com/Laxi03/DC_PMSM_simulation/tree/da90b3e32a5f941826bf60c2b1a37aeb5739b3da).

See [contributing](CONTRIBUTING.md), [citation](CITATION.cff), and the [MIT license](LICENSE).
