# Benchmark protocol and evidence status

This document describes requirements for future publishable comparisons, not completed benchmark results.

## Current status

The repository provides PI/FOC baseline simulations, TD3 training/evaluation entry points and report generation. The README's 128-transition run exercises training and checkpoint loading only. No trained TD3 performance result is established by that example.

The historical baseline and TD3 environments differ in assumptions and configuration. Sharing a command-line interface does not make their traces matched trials. Before using them for performance rankings, audit and align the physical task, reference generation, controller interfaces and evaluation horizon; document any remaining differences.

## Historical evidence

The [historical results summary](results.md) links the related research document and transcribes selected values with explicit provenance and limitations. Those numbers were not regenerated from the current source. They must be kept separate from future benchmark runs.

## Existing outputs

The [usage guide](usage.md) describes the commands and output format. The reporting code in [evaluation.py](../src/td3_drive_control/evaluation.py) writes `timeseries.csv`, `metrics.json`, `manifest.json` and `tracking.png`. Metrics include tracking MAE/RMSE and peak error, RMS/peak current, RMS voltage, sample count and termination information. These are measurements of individual rollouts, not aggregate multi-seed results.

## Evidence required for a benchmark result

A successful installation or short training run verifies the software path; it does not establish controller quality. Before reporting a controller comparison:

1. Freeze the source commit, Python and dependency versions, motor equations and parameters, sampling periods, observation/action interfaces, actuator limits, reference profiles, disturbances, episode length and termination rules.
2. Choose training budgets, training seeds, validation seeds and held-out evaluation seeds before the final comparison. Use validation data for tuning; keep test seeds out of tuning and checkpoint selection.
3. Give each learned method the same interaction budget within a comparison and report actual sampled transitions, tuning effort, wall-clock time and hardware. Iteration counts alone need not represent equal budgets.
4. Evaluate each controller on the same physical task, initial conditions, reference traces and disturbances. Record baseline gains and tuning procedure. Check trace equality explicitly: matching numeric seeds across different generators does not guarantee matching references.
5. Report results across multiple independent training seeds and held-out evaluation cases. Publish individual runs, sample counts, aggregate statistics and clearly defined uncertainty estimates. Include failed, terminated and incomplete cases.
6. Retain raw signals, exact commands, effective configuration and manifests. Identify checkpoint provenance and checksums when distributing models, and provide instructions to reproduce from fresh training.

Choose the seed counts and interaction budgets before collecting the final evidence; this document does not prescribe or claim completed runs.

## Reporting

Report tracking error with physical units, current and voltage use, episode duration and termination reason. Add overshoot, settling or disturbance-recovery metrics only with explicit definitions and applicable reference segments. Separate nominal tracking from robustness tests. Reward alone is not a physical performance measure; intrinsic rewards must not be used to claim improved external task performance.

Publish a compact results table linked to per-run data and reproduction commands. Distinguish baseline-only demonstrations, smoke tests and trained-controller experiments. Describe simulation assumptions and the limits of generalization to real drives. Negative and inconclusive results are useful outcomes.

## Publication checklist

- [ ] Commit and dependency environment recorded.
- [ ] Task, controller interfaces and constraints documented.
- [ ] Baseline tuning and checkpoint selection frozen before held-out testing.
- [ ] Training and evaluation seeds, budgets and actual run counts reported.
- [ ] Matched cases verified; failures and exclusions explained.
- [ ] Per-run metrics, raw evidence and exact commands available.
- [ ] Summary statistics and uncertainty method explained.
- [ ] Conclusions limited to the tested configurations.
