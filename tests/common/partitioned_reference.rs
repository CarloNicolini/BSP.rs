use bsp_rust::Formula;

// Deliberately independent of the CUDA packing and its prefix/suffix products.
// The simulator exchanges by global edge identity. A worker only consumes
// messages for the variables or clauses that it owns.
pub fn sweep(formula: &Formula, eta: &[f64], parts: usize, damping: f64) -> (Vec<f64>, f64) {
    let clauses = formula.clauses();
    let owner = |id: usize, total: usize| {
        let short = total / parts;
        let extra = total % parts;
        if id < (short + 1) * extra {
            id / (short + 1)
        } else {
            extra + (id - (short + 1) * extra) / short
        }
    };
    let mut variables = vec![Vec::new(); parts];
    for v in 0..formula.n() {
        variables[owner(v, formula.n())].push(Vec::new());
    }
    let mut clause_shards = vec![Vec::new(); parts];
    let mut start = 0;
    for (c, clause) in clauses.iter().enumerate() {
        clause_shards[owner(c, clauses.len())].push(start..start + clause.len());
        for (i, &lit) in clause.iter().enumerate() {
            let var = lit.unsigned_abs() as usize - 1;
            let worker = owner(var, formula.n());
            let base = worker * (formula.n() / parts) + worker.min(formula.n() % parts);
            let edge = start + i;
            variables[worker][var - base].push((edge, lit < 0, eta[edge]));
        }
        start += clause.len();
    }
    let mut q = vec![0.0; eta.len()];
    for shard in variables {
        for incidences in shard {
            for &(edge, sign, _) in &incidences {
                let mut same = 1.0;
                let mut opposite = 1.0;
                for &(other, neg, old) in &incidences {
                    if neg != sign {
                        opposite *= 1.0 - old;
                    } else if other != edge {
                        same *= 1.0 - old;
                    }
                }
                let numerator = (1.0 - opposite) * same;
                q[edge] = numerator / (opposite + numerator);
            }
        }
    }
    let mut next = vec![0.0; eta.len()];
    let mut residual = 0.0f64;
    for shard in clause_shards {
        for clause in shard {
            for edge in clause.clone() {
                let raw: f64 = clause
                    .clone()
                    .filter(|&e| e != edge)
                    .map(|e| q[e])
                    .product();
                let raw = if raw < 1e-16 { 0.0 } else { raw };
                residual = residual.max((raw - eta[edge]).abs());
                next[edge] = raw + (eta[edge] - raw) * damping;
            }
        }
    }
    (next, residual)
}
