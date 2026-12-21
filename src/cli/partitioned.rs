use super::args::CudaTransfer;
use bsp_rust::{Backend, Formula, Options};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use serde_json::{json, Value};
use std::{fs, path::Path, time::Instant};

pub struct Settings<'a> {
    pub devices: &'a [i32],
    pub transfer: CudaTransfer,
    pub backend: Backend,
    pub sweeps: usize,
}

pub fn run(
    formula: &Formula,
    options: &Options,
    settings: Settings<'_>,
    messages: Option<&Path>,
    started: Instant,
) -> Result<(Value, Vec<f64>), Box<dyn std::error::Error>> {
    let check_timeout = || {
        if options
            .timeout_seconds
            .is_some_and(|limit| started.elapsed().as_secs_f64() >= limit)
        {
            Err("partitioned CUDA sweep timed out")
        } else {
            Ok(())
        }
    };
    check_timeout()?;
    let Settings {
        devices,
        transfer,
        backend,
        sweeps,
    } = settings;
    let fp32 = backend == Backend::CudaF32;
    let mut eta: Vec<f64> = if let Some(path) = messages {
        serde_json::from_reader(std::io::BufReader::new(fs::File::open(path)?))?
    } else {
        let mut rng = SmallRng::seed_from_u64(options.seed);
        (0..formula.edges())
            .map(|_| {
                let value = rng.random::<f64>();
                // Preserve positive complement factors when rounding a draw near one.
                if fp32 && value as f32 == 1.0 {
                    f64::from(f32::from_bits(1.0f32.to_bits() - 1))
                } else {
                    value
                }
            })
            .collect()
    };
    let setup_start = Instant::now();
    let mut gpu =
        formula.cuda_partitioned_sweep(&eta, devices, fp32, transfer == CudaTransfer::Host)?;
    let setup_seconds = setup_start.elapsed().as_secs_f64();
    let mut seconds = 0.0;
    let mut residual = 0.0;
    let mut host_bytes = 0u128;
    let mut peer_bytes = 0u128;
    for step in 1..=sweeps {
        check_timeout()?;
        let report = gpu.sweep(options.damping)?;
        if !report.completed {
            let reason = if report.contradiction {
                "contradiction"
            } else {
                "numerical failure"
            };
            return Err(format!("partitioned CUDA sweep {step} stopped: {reason}").into());
        }
        seconds += report.wall_seconds;
        residual = report.residual;
        host_bytes += report.host_bytes as u128;
        peer_bytes += report.peer_bytes as u128;
    }
    check_timeout()?;
    let snapshot_start = Instant::now();
    gpu.snapshot(&mut eta)?;
    let snapshot_seconds = snapshot_start.elapsed().as_secs_f64();
    check_timeout()?;
    let host_bytes = u64::try_from(host_bytes)?;
    let peer_bytes = u64::try_from(peer_bytes)?;
    let report = json!({
        "n": formula.n(),
        "m": formula.m(),
        "edges": formula.edges(),
        "sweeps": sweeps,
        "seconds": seconds,
        "ns_per_edge_sweep": seconds * 1e9 / (sweeps as f64 * formula.edges().max(1) as f64),
        "residual": residual,
        "checksum": eta.iter().sum::<f64>(),
        "execution": {
            "requested_backend": backend,
            "backend": backend,
            "precision": if fp32 { "f32" } else { "f64" },
            "allocated_bytes": gpu.allocated_bytes().iter().sum::<usize>(),
            "cuda_sweeps": sweeps,
            "partitioned_cuda": {
                "devices": devices,
                "transfer": if transfer == CudaTransfer::Host { "host" } else { "auto" },
                "device_bytes": gpu.allocated_bytes(),
                "cut_edges": gpu.cut_edges(),
                "peer_bytes": peer_bytes,
                "host_bytes": host_bytes,
                "setup_seconds": setup_seconds,
                "snapshot_seconds": snapshot_seconds
            }
        }
    });
    Ok((report, eta))
}
