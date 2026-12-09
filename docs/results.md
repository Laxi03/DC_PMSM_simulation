# Historical results and provenance

Selected values from Table 5.6, printed page 40 (PDF page 47), of the [BSc thesis](https://github.com/Laxi03/laxi03.github.io/blob/d52ac30dee3ffd8c8aba5ecb1e0a27c28e51989b/public/pdf/bsc-thesis.pdf):

| Metric (as reported) | PI | TD3 |
| --- | ---: | ---: |
| Rise time [s] | 0.00900 | 0.00760 |
| Peak overshoot [%] | 32.800 | 9.014 |
| RMS applied voltage [V] | 8.930 | 12.281 |

These are historical thesis values, transcribed from the published table, not fresh measurements of the current package. The current repository explicitly warns that historical baseline and TD3 assumptions differ. The table therefore does not establish a matched benchmark for the current source or a general TD3 advantage. See the limitations below.

## Source identity

Research document: [Simulation of Controlled Electric Drives in a Python-Based Environment](https://github.com/Laxi03/laxi03.github.io/blob/d52ac30dee3ffd8c8aba5ecb1e0a27c28e51989b/public/pdf/bsc-thesis.pdf).
Author metadata and document links are listed in the [public portfolio source](https://github.com/Laxi03/laxi03.github.io/blob/d52ac30dee3ffd8c8aba5ecb1e0a27c28e51989b/components/records.js).

PDF SHA-256: `b4d4df6355e33f33db83b82f6276f679679f6fe04a8e4df2340ffc1defda1232`.

The numbers above were checked against the rendered PDF table. No new training,
simulation or independent replication was performed to produce this summary.

## Limits of this evidence

The source table summarizes a historical DC speed-control scenario. It does not report a PMSM head-to-head benchmark, and these selected aggregate values do not provide confidence intervals or independently establish seed variability. The historical comparison must not be presented as validation of the current refactored environments. Before drawing current-package performance conclusions, audit the differences in the physical task, defaults, reference generation and evaluation windows.

The TD3 and PPO/ICM studies use different experimental setups. Do not rank TD3
against PPO by comparing numbers across these documents.

## Reproduction work still required

Archive the original configurations, raw measurements, source revision,
checkpoint provenance and dependency environment. Provide commands to regenerate
the tables. Run a fresh multi-seed study under the [benchmark protocol](benchmarking.md)
before describing new results as a reproducible benchmark of this release.
