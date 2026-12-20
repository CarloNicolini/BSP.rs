# DIMACS input for distributed sweeps

**Status:** ready-for-decomposition

**Target:** DIMACS parser, explicit host topology and CUDA test harness

**Parents:** [Manifest](../spec-manifest.md) · [Decision record](../decision-record.md)

Read a DIMACS file from a buffered source and run the same distributed sweeps on the resulting explicit topology.

## Requirements and acceptance

| ID | Requirement and acceptance | Decisions |
| --- | --- | --- |
| R008 | Preserve present DIMACS handling of comments, headers, counts, terminators, signs, duplicate literals, tautologies and empty clauses. Preserve both existing ordering behaviors where selected by the input path. Compare normalized signed clauses and incidence order for existing fixtures and check malformed-input rejection. | D005, D009–D011 |
| R009 | Feed parsed input into the explicit partition layout with automatic widths. Keep parsing buffered and avoid holding a complete input string or a second clause list. Exercise wide counts and offsets through parser or builder boundary tests. Report format errors and capacity failures with distinct diagnostics. | D001, D004–D005 |
| R010 | Compare per-sweep messages and residual for file input and equivalent explicit input from identical initial state. Include mixed widths, 3-SAT and 4-SAT on CPU and CUDA. Measure parsing/setup and sweep execution separately for a representative large file. | D007–D011 |

## Contracts and test seams

The parser-to-topology boundary owns normalization and ordering. The topology-to-sweep boundary uses the same ownership, transport, precision and residual contracts as the generated explicit path. Use existing DIMACS reader tests and compare equivalent normalized inputs through the internal experiment.

## Dependencies and non-goals

Requires the [generated explicit delivery](generated-explicit.md). File loading for the experiment is internal. Public invocation changes and new input formats are outside this delivery.

## Open items

U001 and U002 affect the size of the file-backed device experiment. U003 applies through the shared partition strategy.

## Tickets and revisions

- [HPC-5](https://linear.app/bsp-rs/issue/HPC-5/load-buffered-dimacs-into-distributed-cuda-sweeps) — R008–R010. Blocked by [HPC-3](https://linear.app/bsp-rs/issue/HPC-3/execute-explicit-partitioned-sweeps-on-cuda).

- Initial version. Linear tickets published and dependencies verified.
