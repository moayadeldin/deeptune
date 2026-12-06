# Video features: design notes and experiment records

- `reports/`: one report per feature branch, with its design decisions, tests, measured results and open problems.
- `experiments/`: the scripts and records behind the real-data results quoted in the main README (UCF101 accuracy,
  df-analyze check, "not sure" rule, text search).
- `benchmark.md`: the synthetic motion, untrimmed and scene-bias benchmarks.
- `ctxpl-port.md`: every place where the CtxPL port differs from the public code, and why.

Paths written `<data>/...` are in the folder outside the repository that held the datasets, weights and results
(`DEEPTUNE_DATA` in the experiment scripts). None of those files are in the repository.
