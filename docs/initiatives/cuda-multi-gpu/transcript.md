# CUDA multi-GPU — requirements transcript

Condensed from the conversation on 20 December 2026.

- Partition a single formula across GPUs to solve formulas larger than one GPU's memory.
- A future cloud server may provide eight A100 GPUs. Initially assume 40 GB per GPU.
- Support a configurable number of GPUs, both f32 and f64, and host-mediated transfer if peer access is unavailable.
- Aim toward random 3-SAT with one billion variables and alpha 4.2, while treating the largest practical size as the goal.
- Select index widths automatically and allow explicit precision selection.
- Support DIMACS, generated explicit incidence formulas and Feistel with implicit GPU topology.
- Preserve the recurrence with small numerical tolerances.
- Start with sweep kernels and a CPU partition reference. Use an internal experimental interface and a separate worktree.
- Validate correctness on at least two GPUs and an instance larger than one GPU's VRAM. Measure performance first and set thresholds later.
- Start with a simple partitioning strategy.
- Support arbitrary clause lengths, including uniform 3-SAT and 4-SAT.
- Deliver generated explicit incidences first, DIMACS input second, and implicit Feistel last.
- Generated explicit formulas are built in host RAM.
- Preserve the existing random generator and results for the same parameters and seed.
- The user confirmed the scope and selected Linear team BSP.rs for issue tracking.
