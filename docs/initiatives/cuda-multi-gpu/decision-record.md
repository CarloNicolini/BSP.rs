# CUDA multi-GPU partitioning — decision record

**Status:** ready-for-spec
**Initiative:** cuda-multi-gpu
**Work kind:** feature
**Parent transcript:** [transcript.md](transcript.md)

## Handoff summary

Partition one formula across GPUs on one server to increase the largest tractable problem. The first implementation covers distributed survey-propagation sweeps through an internal experimental interface. Full BSP remains the longer-term objective.

## Decision ledger

### D001 — Objective
Prioritize capacity beyond one GPU's VRAM. A billion variables is an aspirational scale, not a mandatory initial acceptance threshold.

### D002 — Reference workload and hardware
Use random 3-SAT at alpha 4.2 as a reference, with an initial target server of eight 40 GB NVIDIA A100 GPUs. Hardware access and actual topology remain unconfirmed.

### D003 — Devices and transport
Support a configurable number of GPUs within one server. Use host memory as a fallback where GPU peer transfers are unavailable.

### D004 — Precision and indices
Expose f32 and f64 as explicit choices. Select index widths automatically for the formula size, and address existing u32 limits.

### D005 — Formula sources
Support DIMACS and generated formulas with explicit incidence representation, plus Feistel formulas whose topology stays implicit on GPU.

### D006 — First delivery
Implement distributed sweep kernels, communication and global residual, with an internal experimental interface. Decimation, backtracking and observables follow later. Develop in a separate worktree.

### D007 — Correctness and validation
Preserve the SP recurrence and logical sweep ordering, with tight, justified f32/f64 tolerances. Provide a CPU partition reference. Validate on at least two GPUs and demonstrate an instance whose state exceeds one GPU's VRAM. Measure time, GPU memory and host memory.

### D008 — Performance and partitioning
Start with a simple partition strategy. Record balance and communication. Establish performance thresholds after measurements on real hardware.

### D009 — Clause lengths
Support arbitrary clause lengths. Uniform 3-SAT and 4-SAT are specific cases.

### D010 — Delivery sequence
Deliver progressively: explicit incidences generated in host RAM first, DIMACS input second, implicit Feistel last.

### D011 — Existing formula semantics
Preserve the current random generator and its formula for equal parameters and seed. Preserve existing DIMACS normalization and solver recurrence. Extend capacities without changing supported existing inputs.

### D012 — Issue tracking
Use Linear for implementation tickets. The user identified the bsp-rs workspace and EuroHPC team. The connected workspace is carlo (investment-context-protocol), which does not expose EuroHPC. Historical records identify team HPC and the BSP.rs EuroHPC project in bsp-rs. Verify current access and the exact ticket destination before decomposition.

## Codebase evidence

- `Formula::random` currently rejects edge counts at the u32 limit. Explicit incidence structures and `Solver::new` also use u32 global indices.
- CUDA currently selects device 0, builds one CUDA context and rejects Feistel inputs. Its sweep pipeline packs eta, computes cavities and clause updates, then reduces the residual.
- DIMACS parsing preserves empty clauses and follows the existing normalization rules. Existing scalar and CUDA tests provide comparison points.
- The 8 x 40 GB target has not been measured. Both peak host allocation and per-GPU peak allocation need measurement, including construction and communication buffers.

## Deliberately unresolved

- **U001** — Available host RAM and actual GPU topology are unknown. Measure or obtain machine specifications before sizing acceptance workloads.
- **U002** — Exact numerical tolerances and memory budget need evidence from implementation and experiments.
- **U003** — Choice of initial simple partition and practical capacity at the reference workload require design and measurement.

## Revision history

- Initial record from the requirements discussion.
- Perimeter confirmed by the user. Tracker set to Linear team BSP.rs.
