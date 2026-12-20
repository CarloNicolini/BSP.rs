# CUDA multi-GPU survey-propagation sweeps

**Status:** ready-for-decomposition

**Initiative:** cuda-multi-gpu

**Branch:** codex/cuda-multi-gpu

**Decisions:** [Decision record](decision-record.md)

**Tracker:** Linear in the bsp-rs workspace. EuroHPC (HPC) is the identified team, subject to live verification of access and destination before publication.

The experiment distributes the state of one formula across GPUs on one server. Its capacity milestone is a completed sweep run whose required resident device payload exceeds the usable memory of any single selected GPU. The reference campaign uses random 3-SAT at alpha 4.2 and targets eight 40 GB NVIDIA A100s when available. One billion variables is a sizing and exploration target. Report the largest tested size and the binding limit.

## Delivery order

1. [Generated explicit incidences](specs/generated-explicit.md) establishes the partition, reference implementation, CUDA sweeps and capacity experiment.
2. [DIMACS input](specs/dimacs.md) feeds parsed formulas into the same sweep contract. This delivery follows generated explicit incidences.
3. [Implicit Feistel topology](specs/feistel.md) reuses the sweep and transport contracts with generated-on-demand adjacency. This delivery follows DIMACS.

## Open items and impact

- **U001** — Obtain the actual device list, topology, free VRAM and host RAM before selecting the capacity run. Hardware availability gates device acceptance only.
- **U002** — Derive and record separate message and residual tolerances for f32 and f64 before running the acceptance comparison. Measure peak host RAM and per-device VRAM before setting a practical capacity limit. Set performance thresholds after the first real measurements.
- **U003** — Use deterministic contiguous variable and clause ranges as the initial baseline, chosen independently. Measure partition imbalance and communication before considering refinements. Practical capacity remains open.
- **D012** — Verify the connected Linear workspace and exact team or project before writing tickets. Link Linear tickets from GitHub PRs using their URLs.

## Tickets

- [HPC-1](https://linear.app/bsp-rs/issue/HPC-1/generate-explicit-formulas-with-size-aware-indices) — R001–R002.
- [HPC-2](https://linear.app/bsp-rs/issue/HPC-2/run-synchronous-partitioned-sweeps-on-the-cpu-reference) — R001, R003, R005–R006. Blocked by [HPC-1](https://linear.app/bsp-rs/issue/HPC-1/generate-explicit-formulas-with-size-aware-indices).
- [HPC-3](https://linear.app/bsp-rs/issue/HPC-3/execute-explicit-partitioned-sweeps-on-cuda) — R002–R006. Blocked by [HPC-2](https://linear.app/bsp-rs/issue/HPC-2/run-synchronous-partitioned-sweeps-on-the-cpu-reference).
- [HPC-4](https://linear.app/bsp-rs/issue/HPC-4/validate-correctness-and-capacity-on-multiple-gpus) — R004, R006–R007. Blocked by [HPC-3](https://linear.app/bsp-rs/issue/HPC-3/execute-explicit-partitioned-sweeps-on-cuda).
- [HPC-5](https://linear.app/bsp-rs/issue/HPC-5/load-buffered-dimacs-into-distributed-cuda-sweeps) — R008–R010. Blocked by [HPC-3](https://linear.app/bsp-rs/issue/HPC-3/execute-explicit-partitioned-sweeps-on-cuda).
- [HPC-6](https://linear.app/bsp-rs/issue/HPC-6/run-cuda-sweeps-over-implicit-feistel-topology) — R011–R013. Blocked by [HPC-5](https://linear.app/bsp-rs/issue/HPC-5/load-buffered-dimacs-into-distributed-cuda-sweeps).

## Revision history

- Initial specification after approval of the three deliveries and their validation plan.
