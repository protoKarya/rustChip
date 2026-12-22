// SPDX-License-Identifier: AGPL-3.0-or-later

//! Kernel backend for NPU
//!
//! Programs a mapped `.fbz` onto the AKD1000 through `/dev/akida0` and returns
//! the model class vector. Raw 4096-byte device reads are not inference.

use super::read_hwmon_power;
use crate::akida_host;
use crate::backend::{BackendType, ModelHandle, NpuBackend};
use crate::capabilities::Capabilities;
use crate::discovery::{DeviceInfo, DeviceManager};
use crate::error::{AkidaError, Result};

/// Kernel driver backend
///
/// Uses `/dev/akida*` via the kernel module. `load_model` maps the December
/// FlatBuffer onto the mesh; `infer` returns the class vector.
#[derive(Debug)]
pub struct KernelBackend {
    device_info: DeviceInfo,
    in_elems: u32,
    out_elems: u32,
    mapped: bool,
    inference_clk: u32,
}

fn read_varint(data: &[u8]) -> Option<(usize, usize)> {
    let mut result: u64 = 0;
    let mut shift = 0;
    for (i, &byte) in data.iter().take(10).enumerate() {
        result |= u64::from(byte & 0x7f) << shift;
        shift += 7;
        if byte & 0x80 == 0 {
            return Some((result as usize, i + 1));
        }
    }
    None
}

fn decompress_padded_snappy(data: &[u8], uncompressed_len: usize, varint_bytes: usize) -> Option<Vec<u8>> {
    let payload = &data[varint_bytes..];
    let last_nonzero = payload.iter().rposition(|&b| b != 0)?;
    // BrainChip pads .fbz with trailing zeros. Probe from the last payload byte
    // forward until the Snappy stream length matches the declared size.
    for end in last_nonzero + 1..=(last_nonzero + 64).min(payload.len()) {
        let mut buf = Vec::with_capacity(varint_bytes + end);
        buf.extend_from_slice(&data[..varint_bytes]);
        buf.extend_from_slice(&payload[..end]);
        if let Ok(decompressed) = snap::raw::Decoder::new().decompress_vec(&buf)
            && decompressed.len() == uncompressed_len
        {
            return Some(decompressed);
        }
    }
    None
}

fn flatbuffer_from_fbz(model: &[u8]) -> Result<Vec<u8>> {
    if model.is_empty() {
        return Err(AkidaError::invalid_state("empty model buffer"));
    }
    if let Some((uncompressed_len, varint_bytes)) = read_varint(model)
        && uncompressed_len > 0
        && uncompressed_len <= 256 * 1024 * 1024
    {
        if let Ok(decompressed) = snap::raw::Decoder::new().decompress_vec(model)
            && decompressed.len() == uncompressed_len
        {
            return Ok(decompressed);
        }
        if let Some(decompressed) = decompress_padded_snappy(model, uncompressed_len, varint_bytes)
        {
            return Ok(decompressed);
        }
        return Err(AkidaError::hardware_error(
            "KernelBackend could not decompress the .fbz FlatBuffer",
        ));
    }
    Ok(model.to_vec())
}

fn f32_to_u8(input: &[f32]) -> Vec<u8> {
    input
        .iter()
        .map(|&v| v.round().clamp(0.0, 255.0) as u8)
        .collect()
}

impl NpuBackend for KernelBackend {
    fn init(device_path: &str) -> Result<Self> {
        tracing::info!("Initializing kernel backend for {device_path}");

        let manager = DeviceManager::discover()?;

        let device_info = if device_path.starts_with("/dev/akida") {
            manager
                .devices()
                .iter()
                .find(|d| d.path().to_str() == Some(device_path))
                .ok_or_else(|| {
                    crate::error::AkidaError::capability_query_failed(format!(
                        "Device not found: {device_path}"
                    ))
                })?
                .clone()
        } else if let Ok(index) = device_path.parse::<usize>() {
            manager.device(index)?.clone()
        } else {
            manager
                .devices()
                .iter()
                .find(|d| d.pcie_address() == device_path)
                .ok_or_else(|| {
                    crate::error::AkidaError::capability_query_failed(format!(
                        "Device not found: {device_path}"
                    ))
                })?
                .clone()
        };

        akida_host::ensure_device()?;

        tracing::info!(
            "Kernel backend initialized: {} ({} NPUs, {} MB)",
            device_info.pcie_address(),
            device_info.capabilities().npu_count,
            device_info.capabilities().memory_mb
        );

        Ok(Self {
            device_info,
            in_elems: 0,
            out_elems: 0,
            mapped: false,
            inference_clk: 0,
        })
    }

    fn capabilities(&self) -> &Capabilities {
        self.device_info.capabilities()
    }

    fn load_model(&mut self, model: &[u8]) -> Result<ModelHandle> {
        let flatbuffer = match flatbuffer_from_fbz(model) {
            Ok(buf) => buf,
            Err(_) => model.to_vec(),
        };
        let (in_elems, out_elems) = akida_host::load_flatbuffer(&flatbuffer)?;
        if out_elems == 1024 {
            akida_host::unload();
            return Err(AkidaError::hardware_error(
                "mapped output is 1024 values; refusing a raw 4096-byte read",
            ));
        }
        self.in_elems = in_elems;
        self.out_elems = out_elems;
        self.mapped = true;
        tracing::info!(
            "KernelBackend mapped model: in_elems={in_elems} out_elems={out_elems}"
        );
        Ok(ModelHandle::new(0))
    }

    fn load_reservoir(&mut self, _w_in: &[f32], _w_res: &[f32]) -> Result<()> {
        Err(AkidaError::invalid_state(
            "KernelBackend reservoir load is not the December FBZ map path",
        ))
    }

    fn infer(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        if !self.mapped || self.in_elems == 0 || self.out_elems == 0 {
            return Err(AkidaError::invalid_state("no December model mapped"));
        }
        if input.len() % self.in_elems as usize != 0 {
            return Err(AkidaError::invalid_state(format!(
                "input elems {} not a multiple of frame {}",
                input.len(),
                self.in_elems
            )));
        }
        let batch = input.len() / self.in_elems as usize;
        let bytes = f32_to_u8(input);
        let (output, clk) = akida_host::infer_u8(&bytes, batch * self.out_elems as usize)?;
        self.inference_clk = clk;
        if output.len() != batch * self.out_elems as usize {
            return Err(AkidaError::hardware_error(format!(
                "class vector len {} != {}",
                output.len(),
                batch * self.out_elems as usize
            )));
        }
        if output.len() == 1024 && self.out_elems != 1024 {
            return Err(AkidaError::hardware_error(
                "infer returned 1024 floats; refusing a raw device read",
            ));
        }
        Ok(output)
    }

    fn last_inference_clk(&self) -> Option<u64> {
        self.mapped.then_some(u64::from(self.inference_clk))
    }

    fn measure_power(&self) -> Result<f32> {
        if let Some(watts) = read_hwmon_power(self.device_info.pcie_address()) {
            return Ok(watts);
        }

        tracing::warn!(
            "NPU power unavailable for {}, using typical AKD1000 value",
            self.device_info.pcie_address()
        );
        Ok(1.5)
    }

    fn backend_type(&self) -> BackendType {
        BackendType::Kernel
    }

    fn is_ready(&self) -> bool {
        true
    }
}

impl Drop for KernelBackend {
    fn drop(&mut self) {
        akida_host::unload();
    }
}
