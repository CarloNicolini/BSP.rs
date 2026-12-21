# Distributed sweeps with generated explicit incidences

**Status:** ready-for-decomposition

**Target:** host formula and solver internals, bsp-cuda, tests and benchmarks

**Parents:** [Manifest](../spec-manifest.md) · [Decision record](../decision-record.md)

The sweep path builds one explicit formula in host RAM and splits its state across selected GPUs on one server.
The GPUs synchronize between phases of each survey-propagation sweep.

## Requirements and acceptance

| ID | Requirement and acceptance | Decisions |
| --- | --- | --- |
| R001 | Preserve the existing generator and traversal order for supported inputs. Equal n, k, alpha and seed produce the same ordered signed clauses as the current generator. Check fixed seeds against the current path. Accept general clause widths in the sweep interface and test mixed widths through explicit fixtures alongside uniform 3-SAT and 4-SAT. | D005, D009–D011 |
| R002 | Choose index widths automatically for global counts, offsets and identities. Keep compact local indices where all offsets and dispatch arithmetic fit. Validate launch sizes and either tile or reject an unrepresentable launch with a clear error. Test global IDs and offsets around the u32 boundary without allocating a full large formula. Audit the generator, explicit topology and experimental construction for truncation and overflow. | D001, D004 |
| R003 | Build a deterministic partition using contiguous variable and clause ranges as the first baseline. Give every node exactly one owner and every incidence one stable identity. Keep both directions of the boundary mapping and report work, resident bytes and cut incidences by device. Test ownership and mappings with empty partitions, uneven ranges and cross-device edges. | D003, D008 |
| R004 | Provide an internal entry point that selects a configurable set of distinct devices and an explicit f32 or f64 precision. Validate the selection and report invalid devices, budget failures and unsupported numeric conversions with context. Select peer transfer per directed route when supported, otherwise stage through host memory with bounded buffers. Test both paths on hardware, including a forced host path for comparison. | D003–D004, D006 |
| R005 | Compute variable-to-clause cavity messages from the same prior sweep's clause-to-variable surveys. Deliver boundary cavity messages before dependent clause updates. Deliver the updated boundary surveys before the next cavity sweep. Preserve the existing damping rule and reduce the maximum absolute difference between the undamped update and the previous survey across devices. Aggregate stop and error status at the sweep boundary. | D006–D007 |
| R006 | Compare a CPU partition simulator against the independent scalar recurrence from the same initial message state, then compare CUDA against both on small cases in f32 and f64. Compare per-incidence messages and global residual after each completed sweep. Include zero messages, subnormal products, unit and empty clauses as applicable to the scalar contract, high-degree variables, and mixed clause widths. Check error and stopping behavior explicitly. | D007, D009, D011 |
| R007 | Demonstrate correct sweeps on at least two real CUDA devices. Demonstrate a completed bounded sweep run whose required resident payload exceeds usable VRAM on any one selected device in the same precision. Document the single-device ceiling using a capacity estimate and, where feasible, a controlled single-device comparison. Separate memory limits from index or dispatch limits in the evidence. Report hardware, topology, precision, formula parameters, seed, stopping policy, setup time, sweep time, bytes transferred, peak host RAM and peak VRAM per GPU. | D001–D004, D007–D008 |

## Contracts and test seams

Keep the existing Rust, Python and CLI interfaces compatible. For controlled comparisons, the internal sweep interface must accept or reconstruct common initial surveys and expose completed sweep count, residual and error status. Small tests may gather messages by global identity. Capacity runs should avoid gathering full device state or requiring a second complete host solver state. Count persistent topology, messages, staging buffers, layout construction and temporary allocations when reporting memory.

Use the current scalar recurrence and single-device CUDA sweep behavior as independent comparison points. The partition simulator and index tests must run without a GPU. Compile and link CUDA through the repository's existing checks and report real device coverage separately. Select and document tolerances before the device comparison, with explicit handling near epsilon for tests of early stopping.

Start device validation with small random 3-SAT formulas at alpha 4 and fixed seeds.
Partition one formula across 1, 2, and 4 devices on one host where available.
Compare messages and the maximum undamped residual against the CPU after each of five sweeps in f32 and f64.
Record cut incidences and bytes exchanged; multiple independent solves do not satisfy this test.
The alpha 4.2 capacity campaign is a separate milestone.

The internal `bsp-cuda` sweep engine reuses the CUDA cavity and clause kernels.
Each device owns disjoint ranges of variables and clauses.
Only messages that cross these ranges travel between devices.
The first implementation synchronizes the two phases and does not overlap transfers with computation.
It uses the explicit input format with u32 offsets, so it does not lift the generator limits in HPC-1.
It does not replace the default solver backend or implement the full SAT search.
The CLI exposes this path for fixed sweeps with `--cuda-devices`.
See the [CLI example](../../../../README.md#quick-start-bsp-rust).

On a Linux host with four allocated GPUs and a CUDA toolkit, run:

```sh
BSP_TEST_CUDA_DEVICES=0,1,2,3 \
  cargo test --locked --features cuda --test cuda \
  partitioned_cuda_small_alpha_four_matches_cpu_after_every_sweep -- --ignored --nocapture
```

Set `BSP_CUDA_ARCH` for the devices before the build.
For two visible GPUs, use `BSP_TEST_CUDA_DEVICES=0,1`.
Use logical device IDs from the process, after any `CUDA_VISIBLE_DEVICES` filter.
With two visible GPUs, run the CLI comparison:

```sh
cargo test --locked --release --features cuda --test cli \
  cli_partitioned_cuda_matches_cpu_and_reports_host_exchange -- --exact --ignored
```

The CLI test compares generated and mixed-width DIMACS inputs with CPU results.
It uses both precisions and checks the payload through host memory.

Run the CPU reference test without a GPU:

```sh
cargo test --locked --test partitioned_reference
```

The reference computes cavities and updates by global edge identity.
It does not use the CUDA packing or prefix and suffix products.
The test compares it with the BSP.rs scalar backend after every sweep on 1, 2, 4, and 7 partitions.

On the GPU host, run the extended suite with the same device list:

```sh
BSP_TEST_CUDA_DEVICES=0,1,2,3 \
  cargo test --locked --features cuda --test cuda_partitioned_cases \
  -- --ignored --nocapture --test-threads=1
```

The suite covers recovery after an invalid GPU selection.
It also covers a numerical error on one shard, an empty-clause contradiction, and subnormal cavity products.
The fixed-work cases use 4,096 and 16,384 variables at alpha 4 and compare every sweep with the CPU partition reference.
They report setup time, sweep time, cut incidences, message payload, and allocated device buffers.
These cases do not test capacity beyond one GPU.

### Compare direct copies with copies through host memory

Use four or eight A100 GPUs on one node.
Use all eight GPUs on EC2 `p4d.24xlarge` to include the eight-GPU comparison.
Use an allocated Booster node on Leonardo for the final measurement.
The AWS node uses NVSwitch, and the Leonardo node uses NVLink 3.0.
The result from one system does not predict the result from the other.

Record the node, GPU model, driver, runtime, and build tools.
Make sure that the selected GPU pairs support NVLink.
On EC2, replace the `BSP_TEST_CUDA_DEVICES` list below with `0,1,2,3,4,5,6,7` for eight GPUs.
On Leonardo, keep the GPU filter from Slurm.

```sh
nvidia-smi
nvidia-smi topo -m
nvidia-smi topo -p2p n
nvcc --version
rustc --version
BSP_CUDA_ARCH=80 BSP_TEST_CUDA_DEVICES=0,1,2,3 BSP_TEST_CUDA_COMPARE_PEER=1 \
  cargo test --locked --release --features cuda --test cuda_partitioned_cases \
    partitioned_cuda_fixed_work_matches_cpu_reference -- --exact --ignored --nocapture
```

The test uses random 3-SAT at alpha 4 with seed 17 and 4,096, 16,384, and 65,536 variables.
It uses the same initial messages in single and double precision.
It compares one GPU, four GPUs with direct copies, and four GPUs with forced copies through host memory.
With eight GPUs, the test also compares both copy paths on eight GPUs.
The direct case fails if any partition sends data through host memory.
The forced case fails if any partition sends data directly.

Each case compares its first ten sweeps with the CPU reference.
After five more sweeps to warm up the GPU, it measures twenty consecutive sweeps.
The timer excludes setup, CPU comparisons, and message readback.
Compare the two copy paths at the same GPU count to measure the effect of the copy path.
Compare each direct median with the one-GPU median to measure the effect of partitioning.
The test measures sweep time and does not measure solver time or capacity.

## Dependencies and non-goals

The scope covers explicit generated and DIMACS sweeps and their diagnostics.
It excludes Feistel, decimation, fix/release orchestration, backtracking, complexity and bias observables, full SAT search, Python configuration, and multi-node execution.

## Open items

U001 gates the real-device capacity workload. U002 governs tolerances and memory evidence. U003 governs the measured maximum and potential partition refinements. Capacity may differ between precisions and across machines.

## Tickets and revisions

- [HPC-1](https://linear.app/bsp-rs/issue/HPC-1/generate-explicit-formulas-with-size-aware-indices) — R001–R002.
- [HPC-2](https://linear.app/bsp-rs/issue/HPC-2/run-synchronous-partitioned-sweeps-on-the-cpu-reference) — R001, R003, R005–R006. Blocked by [HPC-1](https://linear.app/bsp-rs/issue/HPC-1/generate-explicit-formulas-with-size-aware-indices).
- [HPC-3](https://linear.app/bsp-rs/issue/HPC-3/execute-explicit-partitioned-sweeps-on-cuda) — R002–R006. Blocked by [HPC-2](https://linear.app/bsp-rs/issue/HPC-2/run-synchronous-partitioned-sweeps-on-the-cpu-reference).
- [HPC-4](https://linear.app/bsp-rs/issue/HPC-4/validate-correctness-and-capacity-on-multiple-gpus) — R004, R006–R007. Blocked by [HPC-3](https://linear.app/bsp-rs/issue/HPC-3/execute-explicit-partitioned-sweeps-on-cuda).

- Initial version. Linear tickets published and dependencies verified.
