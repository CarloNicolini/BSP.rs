use super::args::Cli;
use super::config::{FileConfig, Resolved};
use bsp_rust::Backend;
use std::fs;
use std::path::PathBuf;

fn parse_generate(values: &[String]) -> Result<(usize, f64, usize), Box<dyn std::error::Error>> {
    if values.len() != 3 {
        return Err("formula generation needs K ALPHA N".into());
    }
    Ok((values[0].parse()?, values[1].parse()?, values[2].parse()?))
}

pub fn resolve(cli: Cli) -> Result<(Resolved, Vec<PathBuf>), Box<dyn std::error::Error>> {
    let mut resolved = Resolved::default();
    if let Some(path) = &cli.config {
        FileConfig::load(path)?.apply(&mut resolved);
    }
    if let Some(path) = &cli.options {
        let patch: serde_json::Value = serde_json::from_str(&fs::read_to_string(path)?)?;
        let patch = patch.as_object().ok_or("options must be a JSON object")?;
        let mut merged = serde_json::to_value(&resolved.options)?;
        merged
            .as_object_mut()
            .expect("Options serializes as an object")
            .extend(patch.clone());
        resolved.options = serde_json::from_value(merged)?;
    }
    FileConfig::from(&cli).apply(&mut resolved);
    let inputs = cli.formula;
    if !inputs.is_empty() {
        resolved.formula = None;
    }
    if let Some(values) = &cli.generate {
        resolved.generate = Some(parse_generate(values)?);
    }
    if let Some(values) = &cli.feistel {
        resolved.feistel = Some(parse_generate(values)?);
    }
    if let Some(ensemble) = cli.feistel_ensemble {
        resolved.feistel_ensemble = Some(ensemble);
    }
    if let Some(ids) = &resolved.cuda_devices {
        if ids.is_empty()
            || ids
                .iter()
                .enumerate()
                .any(|(i, id)| *id < 0 || ids[..i].contains(id))
        {
            return Err("--cuda-devices requires distinct nonnegative device IDs".into());
        }
        if !matches!(resolved.execution.backend, Backend::Cuda | Backend::CudaF32)
            || !resolved.sweeps.is_some_and(|count| count > 0)
        {
            return Err(
                "--cuda-devices requires --backend cuda or cuda-f32 and positive --sweeps".into(),
            );
        }
        if resolved.feistel.is_some() || resolved.write_formula.is_some() {
            return Err(
                "--cuda-devices requires explicit sweeps, not Feistel or formula export".into(),
            );
        }
        if !cfg!(all(feature = "cuda", target_os = "linux")) {
            return Err("--cuda-devices requires Linux and a build with --features cuda".into());
        }
    } else if resolved.cuda_transfer.is_some() {
        return Err("--cuda-transfer requires --cuda-devices".into());
    }
    Ok((resolved, inputs))
}
