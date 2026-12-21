#[path = "common/partitioned_reference.rs"]
mod partitioned_reference;

use bsp_rust::{Formula, Options, Solver};

#[test]
fn partitioned_reference_matches_scalar_sweeps() {
    let fixtures = [
        Formula::random(3, 4.0, 33, 3).unwrap(),
        Formula::random(4, 4.0, 35, 17).unwrap(),
        Formula::new(
            5,
            vec![vec![1], vec![-1, -3], vec![2, -4, 5], vec![-1, 3, 4, -5]],
        )
        .unwrap(),
    ];
    for formula in fixtures {
        let initial: Vec<_> = (0..formula.edges())
            .map(|e| {
                if e % 17 == 0 {
                    0.0
                } else {
                    0.02 + (e % 161) as f64 * 0.001
                }
            })
            .collect();
        let mut scalar = Solver::new(
            formula.clone(),
            Options {
                damping: 0.2,
                ..Options::default()
            },
        )
        .unwrap();
        scalar.set_messages(&initial).unwrap();
        let mut cases = [1, 2, 4, 7].map(|count| (count, initial.clone()));
        for _ in 0..5 {
            let residual = scalar.sweep().unwrap();
            for (count, eta) in &mut cases {
                let (next, r) = partitioned_reference::sweep(&formula, eta, *count, 0.2);
                assert!((r - residual).abs() <= 3e-13, "{count}: {r} != {residual}");
                for (i, (&a, &b)) in next.iter().zip(scalar.messages()).enumerate() {
                    assert!((a - b).abs() <= 3e-13, "{count}, edge {i}: {a} != {b}");
                }
                *eta = next;
            }
        }
    }
}
