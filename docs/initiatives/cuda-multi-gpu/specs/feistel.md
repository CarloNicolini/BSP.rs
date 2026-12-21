# Implicit Feistel topology for distributed sweeps

**Status:** ready-for-decomposition

**Target:** existing Feistel formula topology, bsp-cuda and parity tests

**Parents:** [Manifest](../spec-manifest.md) · [Decision record](../decision-record.md)

Run distributed sweeps over the existing implicit Feistel formula representation, reconstructing topology as needed on the devices.

## Requirements and acceptance

| ID | Requirement and acceptance | Decisions |
| --- | --- | --- |
| R011 | Preserve graph identity and incidence semantics of the existing Feistel ensembles for the same configuration. Compare the signed incidences traversed from each endpoint with the current CPU topology on bounded fixtures for both ensembles, including repaired clauses where applicable. | D005, D010–D011 |
| R012 | Reconstruct connections on the GPU from the topology descriptor and retain the message and routing state needed for the sweep. Avoid expanding the complete adjacency on either GPU or host during the experimental run. Account separately for descriptor, messages, routing metadata and temporary memory. Exercise wide global incidence identities and boundary routing. | D001, D003–D005 |
| R013 | Apply the same sweep and residual contracts in f32 and f64. Compare with the CPU reference on small implicit formulas and measure capacity and communication on representative cases. Verify peer and host routes with partition boundaries. Attribute measured memory use to the representation actually used. | D003–D008 |

## Contracts and test seams

The topology provides incident edges and their stable identities from either endpoint. Message movement uses the same sweep boundary and ownership conventions as the explicit path. Validate topology parity independently of numeric parity. Uniform widths supported by the current implicit ensembles follow their existing contracts. Mixed clause widths are exercised through the explicit and DIMACS paths.

## Dependencies and non-goals

Follows [DIMACS](dimacs.md) and reuses the [distributed sweep contract](generated-explicit.md). New random ensembles, public APIs and the complete BSP search cycle are outside this delivery.

## Open items

U001 controls the real-device campaign. U002 applies to tolerance and memory accounting. U003 includes the actual memory footprint and achievable capacity of implicit topology and boundary routing.

## Tickets and revisions

- [HPC-6](https://linear.app/bsp-rs/issue/HPC-6/run-cuda-sweeps-over-implicit-feistel-topology) — R011–R013. Blocked by [HPC-5](https://linear.app/bsp-rs/issue/HPC-5/load-buffered-dimacs-into-distributed-cuda-sweeps).

- Initial version. Linear tickets published and dependencies verified.
