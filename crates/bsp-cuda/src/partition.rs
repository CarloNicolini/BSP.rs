use std::{collections::BTreeMap, ops::Range};

pub(crate) struct Shard {
    pub core: Range<usize>,
    pub ghosts: Vec<usize>,
    pub clause_offsets: Vec<u32>,
    pub var_offsets: Vec<u32>,
    pub var_edges: Vec<u32>,
    pub route_edges: Vec<u32>,
}

pub(crate) struct Route {
    pub variable: usize,
    pub clause: usize,
    pub var_start: usize,
    pub clause_start: usize,
    pub count: usize,
}

pub(crate) struct Partition {
    pub shards: Vec<Shard>,
    pub routes: Vec<Route>,
}

fn bounds(total: usize, parts: usize) -> Vec<usize> {
    (0..=parts)
        .map(|rank| rank * (total / parts) + rank.min(total % parts))
        .collect()
}

impl Partition {
    pub fn new(n: usize, offsets: &[u32], literals: &[u32], parts: usize) -> Result<Self, String> {
        if parts == 0
            || n > i32::MAX as usize
            || offsets.first() != Some(&0)
            || offsets.last().map(|&e| e as usize) != Some(literals.len())
            || offsets.windows(2).any(|w| w[0] > w[1])
            || literals.iter().any(|&lit| (lit >> 1) as usize >= n)
        {
            return Err("invalid CUDA partition topology".into());
        }
        let variables = bounds(n, parts);
        let clauses = bounds(offsets.len() - 1, parts);
        let edges: Vec<_> = clauses.iter().map(|&c| offsets[c] as usize).collect();
        let mut shards: Vec<_> = (0..parts)
            .map(|r| Shard {
                core: edges[r]..edges[r + 1],
                ghosts: Vec::new(),
                clause_offsets: offsets[clauses[r]..=clauses[r + 1]]
                    .iter()
                    .map(|&e| e - edges[r] as u32)
                    .collect(),
                var_offsets: vec![0; 2 * (variables[r + 1] - variables[r]) + 1],
                var_edges: Vec::new(),
                route_edges: Vec::new(),
            })
            .collect();
        let owner = |b: &[usize], index| b[1..].partition_point(|&end| end <= index);
        for &lit in literals {
            let r = owner(&variables, (lit >> 1) as usize);
            shards[r].var_offsets[lit as usize - 2 * variables[r] + 1] += 1;
        }
        for shard in &mut shards {
            for i in 1..shard.var_offsets.len() {
                shard.var_offsets[i] += shard.var_offsets[i - 1];
            }
            shard
                .var_edges
                .resize(*shard.var_offsets.last().unwrap() as usize, 0);
        }
        let mut cursor: Vec<_> = shards.iter().map(|s| s.var_offsets.clone()).collect();
        let mut pairs = BTreeMap::<_, (Vec<u32>, Vec<u32>)>::new();
        for (c, span) in edges.windows(2).enumerate() {
            for (i, &lit) in literals[span[0]..span[1]].iter().enumerate() {
                let v = owner(&variables, (lit >> 1) as usize);
                let shard = &mut shards[v];
                let edge = if v == c {
                    i
                } else {
                    let ghost = shard.core.len() + shard.ghosts.len();
                    shard.ghosts.push(span[0] + i);
                    let pair = pairs.entry((v, c)).or_default();
                    pair.0
                        .push(u32::try_from(ghost).map_err(|_| "CUDA shard edge index overflow")?);
                    pair.1.push(i as u32);
                    ghost
                };
                let at = &mut cursor[v][lit as usize - 2 * variables[v]];
                shard.var_edges[*at as usize] = edge as u32;
                *at += 1;
            }
        }
        let mut routes = Vec::new();
        for ((variable, clause), (var_edges, clause_edges)) in pairs {
            let var_start = shards[variable].route_edges.len();
            let clause_start = shards[clause].route_edges.len();
            routes.push(Route {
                variable,
                clause,
                var_start,
                clause_start,
                count: var_edges.len(),
            });
            shards[variable].route_edges.extend(var_edges);
            shards[clause].route_edges.extend(clause_edges);
        }
        // Grid rounding and the clause bucket header both reserve index space.
        if shards.iter().any(|s| {
            s.core.len() + s.ghosts.len() > (u32::MAX - 255) as usize
                || s.clause_offsets.len() > (1 << 31)
        }) {
            return Err("CUDA shard exceeds launch index limits".into());
        }
        Ok(Self { shards, routes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_maps_preserve_edge_identity_in_both_directions() {
        // Mixed widths, an empty clause, uneven ranges, and empty shards.
        let offsets = [0, 0, 3, 4, 6, 9];
        let literals = [0, 3, 6, 4, 5, 1, 2, 0, 7];
        for parts in [1, 2, 3, 7] {
            let plan = Partition::new(4, &offsets, &literals, parts).unwrap();
            let variables = bounds(4, parts);
            let mut covered = vec![false; literals.len()];
            let global = |rank: usize, e: u32| {
                let s = &plan.shards[rank];
                let e = e as usize;
                if e < s.core.len() {
                    s.core.start + e
                } else {
                    s.ghosts[e - s.core.len()]
                }
            };
            for (rank, shard) in plan.shards.iter().enumerate() {
                for (i, w) in shard.var_offsets.windows(2).enumerate() {
                    for &edge in &shard.var_edges[w[0] as usize..w[1] as usize] {
                        let e = global(rank, edge);
                        assert_eq!(literals[e] as usize, 2 * variables[rank] + i);
                        assert!(!std::mem::replace(&mut covered[e], true));
                    }
                }
            }
            assert!(covered.iter().all(|&x| x));
            let mut copied = 0usize;
            for r in &plan.routes {
                assert_ne!(r.variable, r.clause);
                let (v, c) = (&plan.shards[r.variable], &plan.shards[r.clause]);
                for i in 0..r.count {
                    let ve = v.route_edges[r.var_start + i];
                    let ce = c.route_edges[r.clause_start + i];
                    assert!(ve as usize >= v.core.len());
                    assert!((ce as usize) < c.core.len());
                    assert_eq!(global(r.variable, ve), global(r.clause, ce));
                    copied += 1;
                }
            }
            assert_eq!(copied, plan.shards.iter().map(|s| s.ghosts.len()).sum());
            assert_eq!(copied == 0, parts == 1);
        }
    }

    #[test]
    fn rejects_invalid_topology_before_device_access() {
        for (offsets, literals, parts) in [
            (&[0, 1][..], &[0][..], 0),
            (&[0, 1][..], &[2][..], 2),
            (&[0, 2, 1][..], &[0][..], 2),
            (&[][..], &[][..], 2),
        ] {
            assert!(Partition::new(1, offsets, literals, parts).is_err());
        }
    }
}
