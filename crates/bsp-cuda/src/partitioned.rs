use crate::{
    checked,
    partition::{Partition, Route},
    safe_conversion, valid_messages, Control,
};
use std::{
    ffi::{c_char, c_void},
    mem::{size_of, size_of_val},
    ops::Range,
    ptr::NonNull,
    time::Instant,
};

const SEND: u32 = 37;
const RECEIVE: u32 = 38;

extern "C" {
    fn bsp_cuda_new_on(device: i32, fp32: bool, error: *mut c_char, size: usize) -> *mut c_void;
    fn bsp_cuda_sync(context: *mut c_void, error: *mut c_char, size: usize) -> bool;
    fn bsp_cuda_route(
        src: *mut c_void,
        dst: *mut c_void,
        src_offset: usize,
        dst_offset: usize,
        bytes: usize,
        force_host: bool,
        peer: *mut bool,
        error: *mut c_char,
        size: usize,
    ) -> bool;
}

struct Device(NonNull<c_void>);

impl Drop for Device {
    fn drop(&mut self) {
        unsafe { crate::bsp_cuda_drop(self.0.as_ptr()) }
    }
}

impl Device {
    fn new(device: i32, fp32: bool) -> Result<Self, String> {
        let mut ptr = None;
        checked(|e, z| {
            ptr = NonNull::new(unsafe { bsp_cuda_new_on(device, fp32, e, z) });
            ptr.is_some()
        })
        .map_err(|why| format!("CUDA device {device}: {why}"))?;
        Ok(Self(ptr.unwrap()))
    }

    fn write<T>(&self, slot: u32, values: &[T]) -> Result<(), String> {
        if values.is_empty() {
            return Ok(());
        }
        checked(|e, z| unsafe {
            crate::bsp_cuda_write(
                self.0.as_ptr(),
                slot,
                values.as_ptr().cast(),
                size_of_val(values),
                e,
                z,
            )
        })
    }

    fn read<T>(&self, slot: u32, values: &mut [T]) -> Result<(), String> {
        if values.is_empty() {
            return Ok(());
        }
        let bytes = size_of_val(values);
        checked(|e, z| unsafe {
            crate::bsp_cuda_read(
                self.0.as_ptr(),
                slot,
                values.as_mut_ptr().cast(),
                bytes,
                e,
                z,
            )
        })
    }

    fn dispatch(&self, op: u32, count: usize, base: usize, damping: f64) -> Result<(), String> {
        checked(|e, z| unsafe {
            crate::bsp_cuda_dispatch(
                self.0.as_ptr(),
                op,
                count as u32,
                0,
                0,
                base as u32,
                0,
                -1.0,
                damping,
                e,
                z,
            )
        })
    }

    fn sync(&self) -> Result<(), String> {
        checked(|e, z| unsafe { bsp_cuda_sync(self.0.as_ptr(), e, z) })
    }
}

/// Diagnostics for one synchronous survey-propagation sweep.
#[derive(Debug, Default)]
pub struct SweepReport {
    pub completed: bool,
    pub numerical_error: bool,
    pub contradiction: bool,
    /// Maximum absolute undamped message change across the clause owners.
    pub residual: f64,
    /// Message payload bytes that traveled directly between GPUs.
    pub peer_bytes: usize,
    /// Message payload bytes staged through host RAM, counted once.
    pub host_bytes: usize,
    pub wall_seconds: f64,
}

/// Sweep-only backend. Each GPU owns disjoint variable and clause ranges.
///
/// The caller supplies explicit incidences in clause order. This path does not
/// perform decimation, backtracking or SAT search.
pub struct PartitionedSweep {
    shards: Vec<Shard>,
    routes: Vec<Route>,
    devices: Vec<Device>,
    real_bytes: usize,
    force_host: bool,
    failed: bool,
    allocated_bytes: Vec<usize>,
}

struct Shard {
    core: Range<usize>,
    n: usize,
    m: usize,
    variables: usize,
}

impl PartitionedSweep {
    pub fn new(
        n: usize,
        offsets: &[u32],
        literals: &[u32],
        eta: &[f64],
        devices: &[i32],
        fp32: bool,
        force_host: bool,
    ) -> Result<Self, String> {
        if devices.is_empty()
            || devices
                .iter()
                .enumerate()
                .any(|(i, &id)| id < 0 || devices[..i].contains(&id))
        {
            return Err("select distinct nonnegative CUDA devices".into());
        }
        if eta.len() != literals.len() || !valid_messages(eta) || fp32 && !safe_conversion(eta) {
            return Err("invalid CUDA partition messages or unsafe precision conversion".into());
        }
        let partition = Partition::new(n, offsets, literals, devices.len())?;
        let real_bytes = if fp32 { 4 } else { 8 };
        // Validate every device before allocating solver state on any device.
        let devices = devices
            .iter()
            .map(|&id| Device::new(id, fp32))
            .collect::<Result<Vec<_>, _>>()?;
        let mut allocated_bytes = Vec::with_capacity(devices.len());
        for (s, d) in partition.shards.iter().zip(&devices) {
            let n = (s.var_offsets.len() - 1) / 2;
            let m = s.clause_offsets.len() - 1;
            let v_edges = s.var_edges.len();
            let local = s.core.len() + s.ghosts.len();
            let routes = s.route_edges.len();
            let lengths = [
                (0, size_of_val(s.var_offsets.as_slice())),
                (1, local * real_bytes),
                (2, size_of_val(s.clause_offsets.as_slice())),
                (5, n),
                (6, m * 4),
                (8, local * real_bytes),
                (10, v_edges * real_bytes),
                (12, s.core.len() * real_bytes),
                (19, size_of::<Control>()),
                (20, real_bytes),
                (21, (n + 1) * 4),
                (25, (m + 1) * 4),
                (28, v_edges * 4),
                (29, v_edges * 4),
                (30, v_edges * 4),
                (31, s.core.len() * 4),
                (32, v_edges * real_bytes),
                (36, routes * 4),
                (SEND, routes * real_bytes),
                (RECEIVE, routes * real_bytes),
            ];
            let bytes: usize = lengths.iter().map(|&(_, len)| len.max(1)).sum();
            let mut free = 0;
            checked(|e, z| unsafe { crate::bsp_cuda_budget(d.0.as_ptr(), &mut free, e, z) })?;
            if bytes > free - free / 4 {
                return Err("CUDA shard exceeds 75% of available device memory".into());
            }
            for (slot, len) in lengths {
                checked(|e, z| unsafe {
                    crate::bsp_cuda_buffer(d.0.as_ptr(), slot, len.max(1), e, z)
                })?;
            }
            allocated_bytes.push(bytes);
            d.write(0, &s.var_offsets)?;
            d.write(2, &s.clause_offsets)?;
            d.write(5, &vec![-1i8; n])?;
            d.write(6, &vec![1u32; m])?;
            d.write(
                21,
                &std::iter::once(n as u32)
                    .chain(0..n as u32)
                    .collect::<Vec<_>>(),
            )?;
            d.write(
                25,
                &std::iter::once(m as u32)
                    .chain(0..m as u32)
                    .collect::<Vec<_>>(),
            )?;
            d.write(28, &s.var_edges)?;
            d.write(29, &(0..v_edges as u32).collect::<Vec<_>>())?;
            d.write(30, &s.var_edges)?;
            d.write(31, &(0..s.core.len() as u32).collect::<Vec<_>>())?;
            d.write(36, &s.route_edges)?;
            let initial = eta[s.core.clone()]
                .iter()
                .copied()
                .chain(s.ghosts.iter().map(|&e| eta[e]));
            if fp32 {
                d.write(8, &initial.map(|x| x as f32).collect::<Vec<_>>())?;
            } else {
                d.write(8, &initial.collect::<Vec<_>>())?;
            }
        }
        let shards = partition
            .shards
            .into_iter()
            .map(|s| Shard {
                core: s.core,
                n: (s.var_offsets.len() - 1) / 2,
                m: s.clause_offsets.len() - 1,
                variables: s.var_edges.len(),
            })
            .collect();
        Ok(Self {
            shards,
            routes: partition.routes,
            devices,
            real_bytes,
            force_host,
            failed: false,
            allocated_bytes,
        })
    }

    pub fn allocated_bytes(&self) -> &[usize] {
        &self.allocated_bytes
    }

    pub fn cut_edges(&self) -> usize {
        self.routes.iter().map(|r| r.count).sum()
    }

    pub fn snapshot(&self, eta: &mut [f64]) -> Result<(), String> {
        if self.failed || eta.len() != self.shards.last().unwrap().core.end {
            return Err(
                "CUDA partition has no complete snapshot or the output length is wrong".into(),
            );
        }
        for (s, d) in self.shards.iter().zip(&self.devices) {
            let out = &mut eta[s.core.clone()];
            if self.real_bytes == 4 {
                let mut values = vec![0f32; out.len()];
                d.read(8, &mut values)?;
                for (a, b) in out.iter_mut().zip(values) {
                    *a = f64::from(b);
                }
            } else {
                d.read(8, out)?;
            }
        }
        Ok(())
    }

    pub fn sweep(&mut self, damping: f64) -> Result<SweepReport, String> {
        if self.failed || !(0.0..=1.0).contains(&damping) {
            return Err("invalid damping or CUDA partition stopped after a failed sweep".into());
        }
        let result = self.sweep_inner(damping);
        self.failed = !matches!(&result, Ok(r) if r.completed);
        result
    }

    fn sweep_inner(&self, damping: f64) -> Result<SweepReport, String> {
        let start = Instant::now();
        let mut report = SweepReport::default();
        for d in &self.devices {
            d.write(19, &[Control::default()])?;
        }
        for (s, d) in self.shards.iter().zip(&self.devices) {
            d.dispatch(15, s.variables, 0, 0.0)?;
            d.dispatch(0, s.n, 0, 0.0)?;
        }
        self.read_control(&mut report)?;
        if !report.numerical_error {
            self.exchange(true, &mut report)?;
            for (s, d) in self.shards.iter().zip(&self.devices) {
                d.dispatch(7, s.m, 0, damping)?;
                d.dispatch(9, 1, 0, 0.0)?;
            }
            self.read_control(&mut report)?;
            if !report.numerical_error && !report.contradiction {
                self.exchange(false, &mut report)?;
                report.completed = true;
            }
        }
        report.wall_seconds = start.elapsed().as_secs_f64();
        Ok(report)
    }

    fn read_control(&self, report: &mut SweepReport) -> Result<(), String> {
        for d in &self.devices {
            let mut control = [Control::default()];
            d.read(19, &mut control)?;
            report.residual = report.residual.max(control[0].residual);
            report.contradiction |= control[0].error & 2 != 0;
            report.numerical_error |= control[0].error & 5 != 0;
        }
        Ok(())
    }

    fn exchange(&self, q: bool, report: &mut SweepReport) -> Result<(), String> {
        let routes = self.routes.iter().map(|r| {
            let v = (&self.devices[r.variable], r.var_start);
            let c = (&self.devices[r.clause], r.clause_start);
            let (src, dst) = if q { (v, c) } else { (c, v) };
            (src, dst, r.count)
        });
        for ((src, offset), _, count) in routes.clone() {
            src.dispatch(if q { 16 } else { 18 }, count, offset, 0.0)?;
        }
        for d in &self.devices {
            d.sync()?;
        }
        for ((src, so), (dst, to), count) in routes {
            let rb = self.real_bytes;
            let bytes = count * rb;
            let mut peer = false;
            checked(|e, z| unsafe {
                bsp_cuda_route(
                    src.0.as_ptr(),
                    dst.0.as_ptr(),
                    so * rb,
                    to * rb,
                    bytes,
                    self.force_host,
                    &mut peer,
                    e,
                    z,
                )
            })?;
            if peer {
                report.peer_bytes += bytes;
            } else {
                report.host_bytes += bytes;
            }
            dst.dispatch(if q { 17 } else { 19 }, count, to, 0.0)?;
        }
        for d in &self.devices {
            d.sync()?;
        }
        Ok(())
    }
}
