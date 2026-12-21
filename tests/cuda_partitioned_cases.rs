#![cfg(all(feature = "cuda", target_os = "linux"))]

#[path = "common/partitioned_reference.rs"]
mod partitioned_reference;

use bsp_cuda::PartitionedSweep;
use bsp_rust::Formula;

fn devices() -> Vec<i32> {
    let ids: Vec<_> = std::env::var("BSP_TEST_CUDA_DEVICES")
        .unwrap_or_else(|_| "0,1".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    assert!(ids.len() >= 2);
    ids
}

fn incidence(f: &Formula) -> (Vec<u32>, Vec<u32>) {
    let mut offsets = vec![0];
    let mut literals = Vec::new();
    for clause in f.clauses() {
        literals.extend(
            clause
                .into_iter()
                .map(|lit| (lit.unsigned_abs() - 1) * 2 + u32::from(lit < 0)),
        );
        offsets.push(literals.len() as u32);
    }
    (offsets, literals)
}

#[test]
#[ignore = "requires two NVIDIA GPUs on one host"]
fn partitioned_cuda_propagates_errors_across_shards() {
    let ids = devices();
    assert!(matches!(
        PartitionedSweep::new(1, &[0, 1], &[0], &[0.2], &[ids[0], i32::MAX], false, false),
        Err(e) if e.contains("CUDA device")
    ));
    for fp32 in [true, false] {
        // A contradictory cavity on the first shard and a disjoint clause
        // on the second shard with messages that could otherwise advance.
        let offsets = [0, 1, 2, 3, 5];
        let literals = [0, 0, 1, 2, 4];
        let eta = [1.0, 1.0, 1.0, 0.2, 0.2];
        let mut gpu =
            PartitionedSweep::new(3, &offsets, &literals, &eta, &ids[..2], fp32, false).unwrap();
        let report = gpu.sweep(0.2).unwrap();
        assert!(report.numerical_error && !report.completed && !report.contradiction);
        assert_eq!(report.peer_bytes + report.host_bytes, 0);
        assert!(gpu.sweep(0.2).is_err());
        assert!(gpu.snapshot(&mut [0.0; 5]).is_err());

        // The last clause is empty. Detect the contradiction in the clause
        // phase; do not exchange any new eta or publish a complete snapshot.
        let mut gpu = PartitionedSweep::new(
            3,
            &[0, 2, 4, 4],
            &[0, 4, 2, 4],
            &[0.2; 4],
            &ids[..2],
            fp32,
            true,
        )
        .unwrap();
        let report = gpu.sweep(0.2).unwrap();
        assert!(report.contradiction && !report.completed && !report.numerical_error);
        assert_eq!(
            report.host_bytes,
            gpu.cut_edges() * if fp32 { 4 } else { 8 }
        );
        assert!(gpu.snapshot(&mut [0.0; 4]).is_err());
    }
}

#[test]
#[ignore = "requires two or more NVIDIA GPUs on one host"]
fn partitioned_cuda_subnormal_cavities_match_cpu_reference() {
    let ids = devices();
    let clauses = (2..=21)
        .map(|v| vec![1, v])
        .chain((22..=41).map(|v| vec![-1, v]))
        .collect();
    let f = Formula::new(41, clauses).unwrap();
    let (offsets, literals) = incidence(&f);
    for fp32 in [true, false] {
        let delta = if fp32 { 2f64.powi(-7) } else { f64::EPSILON };
        let initial: Vec<_> = literals
            .iter()
            .map(|&lit| if lit >> 1 == 0 { 1.0 - delta } else { 0.0 })
            .collect();
        // The cavity must divide positive subnormal products, not discard them.
        let (expected, residual) = partitioned_reference::sweep(&f, &initial, ids.len(), 0.2);
        assert!(expected.iter().any(|&value| value > 0.75));
        let mut gpu =
            PartitionedSweep::new(f.n(), &offsets, &literals, &initial, &ids, fp32, true).unwrap();
        let report = gpu.sweep(0.2).unwrap();
        assert!(report.completed, "fp32={fp32} {report:?}");
        let tolerance = if fp32 { 3e-6 } else { 3e-13 };
        assert!((report.residual - residual).abs() <= tolerance);
        let mut got = initial;
        gpu.snapshot(&mut got).unwrap();
        for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (a - b).abs() <= tolerance,
                "fp32={fp32}, edge {i}: {a} != {b}"
            );
        }
    }
}

#[test]
#[ignore = "requires two or more NVIDIA GPUs on one host"]
fn partitioned_cuda_fixed_work_matches_cpu_reference() {
    let ids = devices();
    let compare_peer = std::env::var("BSP_TEST_CUDA_COMPARE_PEER").as_deref() == Ok("1");
    if compare_peer {
        assert!(matches!(ids.len(), 4 | 8), "select four or eight GPUs");
    }
    let sizes: &[_] = if compare_peer {
        &[4_096, 16_384, 65_536]
    } else {
        &[4_096, 16_384]
    };
    let modes: Vec<_> = if compare_peer {
        [(1, false), (4, false), (4, true), (8, false), (8, true)]
            .into_iter()
            .filter(|&(count, _)| count <= ids.len())
            .collect()
    } else {
        let mut counts = vec![1, 2, ids.len()];
        counts.dedup();
        counts.into_iter().map(|count| (count, false)).collect()
    };
    const VERIFY: usize = 10;
    const WARMUP: usize = 5;
    const SAMPLES: usize = 20;
    for &n in sizes {
        let f = Formula::random(3, 4.0, n, 17).unwrap();
        let (offsets, literals) = incidence(&f);
        let initial: Vec<_> = (0..f.edges())
            .map(|e| f64::from(0.015625 + ((e % 31) as f32) / 256.0))
            .collect();
        for fp32 in [true, false] {
            let tolerance = if fp32 { 3e-6 } else { 3e-13 };
            for &(count, force_host) in &modes {
                let start = std::time::Instant::now();
                let mut gpu = PartitionedSweep::new(
                    n,
                    &offsets,
                    &literals,
                    &initial,
                    &ids[..count],
                    fp32,
                    force_host,
                )
                .unwrap();
                let setup_ms = start.elapsed().as_secs_f64() * 1e3;
                let mut eta = initial.clone();
                let mut timings = [0.0; SAMPLES];
                let cut = gpu.cut_edges();
                let payload = 2 * cut * if fp32 { 4 } else { 8 };
                for step in 0..VERIFY + WARMUP + SAMPLES {
                    let report = gpu.sweep(0.2).unwrap();
                    assert!(report.completed, "{report:?}");
                    assert_eq!(report.host_bytes + report.peer_bytes, payload);
                    if compare_peer && count > 1 {
                        assert!(cut > 0);
                        let host = if force_host { payload } else { 0 };
                        assert_eq!(report.host_bytes, host, "unexpected copy path: {report:?}");
                    }
                    if step < VERIFY {
                        let (expected, residual) =
                            partitioned_reference::sweep(&f, &eta, count, 0.2);
                        assert!((residual - report.residual).abs() <= tolerance);
                        gpu.snapshot(&mut eta).unwrap();
                        for (i, (&a, &b)) in eta.iter().zip(&expected).enumerate() {
                            assert!((a - b).abs() <= tolerance, "n={n} edge={i}: {a} != {b}");
                        }
                    } else if step >= VERIFY + WARMUP {
                        timings[step - VERIFY - WARMUP] = report.wall_seconds * 1e3;
                    }
                    if step + 1 == VERIFY + WARMUP + SAMPLES {
                        timings.sort_by(f64::total_cmp);
                        let median = (timings[SAMPLES / 2 - 1] + timings[SAMPLES / 2]) / 2.0;
                        eprintln!(
                            "n={n} E={} alpha=4 seed=17 fp32={fp32} gpus={count} force_host={force_host} setup_ms={setup_ms:.3} sweep_ms={median:.3} min_ms={:.3} max_ms={:.3} cut={cut} host_bytes={} peer_bytes={} device_bytes={:?}",
                            f.edges(), timings[0], timings[SAMPLES - 1],
                            report.host_bytes, report.peer_bytes, gpu.allocated_bytes(),
                        );
                    }
                }
            }
        }
    }
}
