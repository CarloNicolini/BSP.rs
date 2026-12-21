# CUDA multi-GPU sweeps — Linear ticket drafts

**Destination:** EuroHPC (HPC), Linear workspace bsp-rs

**Source:** [Specification manifest](spec-manifest.md)

**Status:** published and verified. See the [manifest](spec-manifest.md#tickets) for the corresponding Linear issues and dependencies.

The numbers below refer to the original draft order, which matches the published issue order. This experiment uses an internal interface. Existing public Rust, Python and CLI contracts stay compatible.

| Draft | Delivery | Depends on | Readiness |
| --- | --- | --- | --- |
| 1 | Generated explicit | — | Ready for implementation after approval |
| 2 | Generated explicit | 1 | Blocked by draft 1 |
| 3 | Generated explicit | 2 | Blocked by draft 2 |
| 4 | Generated explicit | 3 | Blocked by draft 3 and access to at least two GPUs |
| 5 | DIMACS | 3 | Blocked by draft 3. Start after the generated CUDA path works. The capacity experiment in draft 4 may run independently. |
| 6 | Implicit Feistel | 5 | Blocked by draft 5. Device acceptance needs access to a multi-GPU host. |

## 1. Generate explicit formulas with size-aware indices

**Requirements:** [Generated explicit](specs/generated-explicit.md), R001–R002.

**Outcome.** The experimental host path generates ordered signed incidences with compact indices where they fit and wide global counts, offsets or IDs where needed.

**Acceptance and tests**

- Compare ordered clauses from the experimental path with the current generator across fixed seeds, including 3-SAT and 4-SAT.
- Exercise counts, offsets and identities on both sides of the u32 boundary without allocating a large formula. Check invalid sizes and arithmetic overflow.
- Provide the explicit incidence representation consumed by draft 2, including variable and clause adjacency. Keep the existing public paths compatible.

## 2. Run synchronous partitioned sweeps on the CPU reference

**Requirements:** [Generated explicit](specs/generated-explicit.md), R001, R003, R005–R006.

**Outcome.** A CPU simulator builds deterministic range partitions, exchanges boundary messages and produces a reproducible sweep result without CUDA.

**Acceptance and tests**

- Check unique node owners and both boundary mappings with empty and uneven partitions and cross-partition incidences. Report cut incidences and work per partition.
- Compare cavity messages, updated surveys and the maximum undamped residual against the independent scalar recurrence from identical initial state.
- Include mixed widths, zero messages, subnormals, unit and empty clauses where applicable, and high-degree variables. Verify stopping and error behavior.

## 3. Execute explicit partitioned sweeps on CUDA

**Requirements:** [Generated explicit](specs/generated-explicit.md), R002–R006.

**Outcome.** An internal entry point runs synchronous sweeps on a configurable set of CUDA devices in explicit f32 or f64 precision.

**Acceptance and tests**

- Check device selection, local index and launch bounds, and allocation budgets. Report invalid selections, conversion failures and unsupported sizes with context.
- Use directed peer transfers when available and bounded host staging otherwise. Provide a forced host path for the acceptance run.
- Verify completion of both boundary exchanges, global max residual before damping and global stop/error state. Compare messages after each completed sweep against the CPU reference using separate documented tolerances per precision.
- Use compile/link checks and device-independent tests during development. Record device results separately as part of draft 4.

## 4. Validate correctness and capacity on multiple GPUs

**Requirements:** [Generated explicit](specs/generated-explicit.md), R004, R006–R007.

**Outcome.** A reproducible report demonstrates the sweep behavior on real hardware and shows how much larger a formula the partitioned path can run.

**Acceptance and tests**

- On at least two GPUs, run f32 and f64 correctness comparisons using frozen tolerances and exercise peer and forced host staging. Record routes and any coverage unavailable on the host.
- Complete a bounded sweep run whose required resident device payload exceeds usable VRAM on any single selected GPU at the same precision. Document the single-device ceiling and distinguish memory from index or launch limits.
- For random 3-SAT at alpha 4.2, record hardware, topology, precision, seed, stopping policy, setup and sweep timings, transferred bytes, and per-device VRAM and host RAM peaks. Report the largest tested size and binding limit.

**Open items.** U001 gates access and workload sizing. U002 governs tolerances and memory evidence. U003 governs the measured maximum. Performance thresholds follow device measurements.

## 5. Load buffered DIMACS into distributed CUDA sweeps

**Requirements:** [DIMACS](specs/dimacs.md), R008–R010.

**Outcome.** File-backed formulas feed the same experimental partition and sweep path as generated formulas.

**Acceptance and tests**

- Preserve existing normalization and selected ordering behavior. Exercise duplicate and tautological clauses, empty clauses, counts and malformed input.
- Feed buffered input into the width-aware builder without materializing another clause list or complete input string. Test wide-count boundaries and distinguish parse errors from capacity errors.
- Compare DIMACS and equivalent explicit input at each sweep from the same initial state. Include mixed widths and uniform 3-SAT and 4-SAT. Report parse/setup separately from sweeps on a representative file.

## 6. Run CUDA sweeps over implicit Feistel topology

**Requirements:** [Implicit Feistel](specs/feistel.md), R011–R013.

**Outcome.** The experiment runs distributed sweeps over both existing implicit formula ensembles while reconstructing their adjacency on the device.

**Acceptance and tests**

- Compare signed incidence traversal from both endpoints against the existing CPU topology, including repaired clauses where applicable and tests of wide incidence identities.
- Preserve the sweep and routing contracts with implicit adjacency. Measure descriptor, message, routing and temporary memory separately, with allocation evidence for the representation used.
- Compare small implicit formulas in f32 and f64 with the CPU reference. Exercise partition boundary traffic over peer and host routes and record capacity and communication on representative cases.
