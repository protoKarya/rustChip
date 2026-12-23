// SPDX-License-Identifier: AGPL-3.0-or-later

//! Software NPU: run a BrainChip `.fbz` graph on the CPU.
//!
//! This is the software seat beside the Akida hardware seat, the same split
//! bearDog uses for a software HSM beside a hardware HSM. The existing
//! echo-state `SoftwareBackend` stays a separate reservoir twin and does not
//! execute `.fbz` graphs.
//!
//! Tensor layout follows `Model.input_shape`: axis 0 is the stored
//! `input_width`, axis 1 is the stored `input_height`, axis 2 is channels.
//! `InputConvolutional` is cross-correlation. `Convolutional` and the
//! depthwise half of `SeparableConvolutional` flip the kernel on the two
//! spatial axes. Fully-connected layers flatten the previous activation in
//! Fortran order. Quantized activation is
//! `clip(ceil((pot - threshold) / act_step), 0, 2^act_bits - 1)` when
//! `pot > threshold`, otherwise 0. Global average pooling sums the spatial
//! potentials; the stored threshold and `act_step` already carry the `H*W`
//! factor.

use crate::error::{AkidaModelError, Result};

/// How the NPU seat is chosen, matching bearDog `BEARDOG_HSM_MODE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpuMode {
    /// Prefer Akida hardware when `/dev/akida0` can be opened; otherwise CPU.
    Auto,
    /// Pure-Rust `.fbz` executor. Never opens the Akida device.
    Software,
    /// Kernel hardware path only.
    Hardware,
}

impl NpuMode {
    /// Parse `software`, `hardware`, or `auto`.
    ///
    /// # Errors
    ///
    /// Returns a parse error when the mode string is not one of those three.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "software" | "sw" => Ok(Self::Software),
            "hardware" | "hw" | "kernel" => Ok(Self::Hardware),
            other => Err(AkidaModelError::parse_error(format!(
                "unknown NPU mode '{other}'; use auto, software, or hardware"
            ))),
        }
    }

    /// Mode from `RUSTCHIP_NPU_MODE`, defaulting to hardware so existing
    /// `akida infer` measurements stay on the AKD1000 unless asked otherwise.
    #[must_use]
    pub fn from_env_or(default: Self) -> Self {
        std::env::var("RUSTCHIP_NPU_MODE")
            .ok()
            .and_then(|v| Self::parse(&v).ok())
            .unwrap_or(default)
    }
}

/// A loaded `.fbz` graph ready to run on the CPU.
#[derive(Debug, Clone)]
pub struct SoftwareNpu {
    layers: Vec<SwLayer>,
    input_dims: [usize; 3],
}

#[derive(Debug, Clone)]
struct SwLayer {
    name: String,
    kind: LayerKind,
    weights: Vec<i8>,
    weights_pw: Vec<i8>,
    threshold: Vec<i32>,
    act_step: Vec<f32>,
    filters: usize,
    units: usize,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: i32,
    padding_value: i32,
    pool_type: i32,
    pool_size: [i32; 2],
    pool_stride: [i32; 2],
    act_bits: u32,
    activation: i32,
    input_channels: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerKind {
    InputConvolutional,
    Convolutional,
    SeparableConvolutional,
    FullyConnected,
}

#[derive(Debug, Clone)]
struct Tensor {
    d0: usize,
    d1: usize,
    c: usize,
    data: Vec<i32>,
}

impl Tensor {
    fn zeros(d0: usize, d1: usize, c: usize) -> Self {
        Self {
            d0,
            d1,
            c,
            data: vec![0; d0.saturating_mul(d1).saturating_mul(c)],
        }
    }

    fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.d1 + j) * self.c + k
    }

    fn get(&self, i: usize, j: usize, k: usize) -> i32 {
        self.data[self.idx(i, j, k)]
    }

    fn set(&mut self, i: usize, j: usize, k: usize, v: i32) {
        let idx = self.idx(i, j, k);
        self.data[idx] = v;
    }
}

impl SoftwareNpu {
    /// Decompress and load a BrainChip `.fbz` (or a raw FlatBuffer) for CPU inference.
    ///
    /// # Errors
    ///
    /// Returns a parse error when the buffer is not a supported Akida graph.
    pub fn from_fbz(bytes: &[u8]) -> Result<Self> {
        let (payload, _) = crate::parser::decompress_fbz(bytes)?;
        Self::from_flatbuffer(&payload)
    }

    /// Load a decompressed BrainChip FlatBuffer.
    ///
    /// # Errors
    ///
    /// Returns a parse error when layers, tensors, or required properties are missing.
    pub fn from_flatbuffer(buf: &[u8]) -> Result<Self> {
        let root = read_u32(buf, 0)? as usize;
        let root_fields = table_fields(buf, root)?;
        let layers_field = field_offset(&root_fields, 0)
            .ok_or_else(|| AkidaModelError::parse_error("root table has no layers field"))?;
        let layers_vec = indir(buf, root + layers_field)?;
        let layer_count = read_u32(buf, layers_vec)? as usize;
        if layer_count == 0 || layer_count > 256 {
            return Err(AkidaModelError::parse_error(format!(
                "implausible layer count {layer_count}"
            )));
        }

        let mut table_offs = Vec::with_capacity(layer_count);
        for i in 0..layer_count {
            let slot = layers_vec + 4 + i * 4;
            table_offs.push(indir(buf, slot)?);
        }
        let mut ordered = table_offs.clone();
        ordered.sort_unstable();

        let mut layers = Vec::with_capacity(layer_count);
        for (i, &table) in table_offs.iter().enumerate() {
            let range_end = ordered
                .iter()
                .copied()
                .find(|&off| off > table)
                .unwrap_or(buf.len());
            layers.push(parse_layer(buf, table, table, range_end, i)?);
        }

        let first = layers
            .first()
            .ok_or_else(|| AkidaModelError::parse_error("model has no layers"))?;
        let d0 = prop_usize_from_first(buf, table_offs[0], &ordered, "input_width")?;
        let d1 = prop_usize_from_first(buf, table_offs[0], &ordered, "input_height")?;
        let c = if first.input_channels > 0 {
            first.input_channels
        } else {
            prop_usize_from_first(buf, table_offs[0], &ordered, "input_channels")?
        };
        if d0 == 0 || d1 == 0 || c == 0 {
            return Err(AkidaModelError::parse_error(
                "first layer is missing input dimensions",
            ));
        }

        Ok(Self {
            layers,
            input_dims: [d0, d1, c],
        })
    }

    /// Input tensor shape `(width, height, channels)` matching `Model.input_shape`.
    #[must_use]
    pub fn input_dims(&self) -> [usize; 3] {
        self.input_dims
    }

    /// Number of `uint8` bytes the executor expects.
    #[must_use]
    pub fn input_len(&self) -> usize {
        self.input_dims[0] * self.input_dims[1] * self.input_dims[2]
    }

    /// Layer names in execution order.
    #[must_use]
    pub fn layer_names(&self) -> Vec<&str> {
        self.layers.iter().map(|l| l.name.as_str()).collect()
    }

    /// Run the graph on a raw `uint8` frame and return dequantized logits.
    ///
    /// Logits are `(potential - threshold) / act_step` on the last layer,
    /// matching Akida `predict`.
    ///
    /// # Errors
    ///
    /// Returns a parse error when the input length does not match the model
    /// or a layer cannot run.
    pub fn infer_u8(&self, input: &[u8]) -> Result<Vec<f32>> {
        if input.len() != self.input_len() {
            return Err(AkidaModelError::parse_error(format!(
                "input length {} does not match model input {}",
                input.len(),
                self.input_len()
            )));
        }
        let [d0, d1, c] = self.input_dims;
        let mut tensor = Tensor::zeros(d0, d1, c);
        for i in 0..d0 {
            for j in 0..d1 {
                for k in 0..c {
                    let idx = (i * d1 + j) * c + k;
                    tensor.set(i, j, k, i32::from(input[idx]));
                }
            }
        }

        let mut last_pot: Option<(Vec<i32>, Vec<i32>, Vec<f32>)> = None;
        for layer in &self.layers {
            let pot = run_neural(layer, &tensor)?;
            let pooled = apply_pool(layer, &pot)?;
            if layer.activation == 0 {
                last_pot = Some((
                    flatten_units(&pooled),
                    layer.threshold.clone(),
                    layer.act_step.clone(),
                ));
                tensor = pooled;
            } else {
                tensor = activate(layer, &pooled)?;
                last_pot = None;
            }
        }

        if let Some((pots, thresholds, steps)) = last_pot {
            let mut logits = Vec::with_capacity(pots.len());
            for (i, pot) in pots.iter().enumerate() {
                let step = steps.get(i).copied().unwrap_or(1.0);
                let thr = thresholds.get(i).copied().unwrap_or(0);
                if step == 0.0 {
                    logits.push(*pot as f32);
                } else {
                    logits.push((*pot - thr) as f32 / step);
                }
            }
            return Ok(logits);
        }

        Ok(tensor.data.iter().map(|&v| v as f32).collect())
    }
}

fn parse_layer(
    buf: &[u8],
    table: usize,
    range_start: usize,
    range_end: usize,
    index: usize,
) -> Result<SwLayer> {
    let fields = table_fields(buf, table)?;
    let name = if let Some(off) = field_offset(&fields, 1) {
        read_string(buf, table + off)?
    } else {
        format!("layer{index}")
    };
    let vars_field = field_offset(&fields, 2)
        .ok_or_else(|| AkidaModelError::parse_error(format!("layer {name} has no variables")))?;
    let vars = read_variables(buf, indir(buf, table + vars_field)?)?;

    let kind_id = scan_prop(buf, range_start, range_end, "layer_type")?
        .ok_or_else(|| AkidaModelError::parse_error(format!("layer {name} has no layer_type")))?;
    let kind = match kind_id {
        2 | 15 => LayerKind::InputConvolutional,
        4 | 14 => LayerKind::Convolutional,
        5 => LayerKind::SeparableConvolutional,
        3 => LayerKind::FullyConnected,
        other => {
            return Err(AkidaModelError::parse_error(format!(
                "layer {name} has unsupported layer_type {other}"
            )));
        }
    };

    let weights = vars
        .iter()
        .find(|(n, _)| n == "weights")
        .map(|(_, b)| bytes_i8(b))
        .ok_or_else(|| AkidaModelError::parse_error(format!("layer {name} has no weights")))?;
    let weights_pw = vars
        .iter()
        .find(|(n, _)| n == "weights_pw")
        .map(|(_, b)| bytes_i8(b))
        .unwrap_or_default();
    let threshold = vars
        .iter()
        .find(|(n, _)| n == "threshold")
        .map(|(_, b)| bytes_i32(b))
        .transpose()?
        .ok_or_else(|| AkidaModelError::parse_error(format!("layer {name} has no threshold")))?;
    let act_step = vars
        .iter()
        .find(|(n, _)| n == "act_step")
        .map(|(_, b)| bytes_f32(b))
        .transpose()?
        .ok_or_else(|| AkidaModelError::parse_error(format!("layer {name} has no act_step")))?;

    let filters = scan_prop(buf, range_start, range_end, "filters")?
        .unwrap_or(0)
        .max(0) as usize;
    let units = scan_prop(buf, range_start, range_end, "units")?
        .unwrap_or(0)
        .max(0) as usize;
    let kernel_h = scan_prop(buf, range_start, range_end, "kernel_height")?
        .unwrap_or(1)
        .max(1) as usize;
    let kernel_w = scan_prop(buf, range_start, range_end, "kernel_width")?
        .unwrap_or(1)
        .max(1) as usize;
    let stride_x = scan_prop(buf, range_start, range_end, "stride_x")?
        .unwrap_or(1)
        .max(1) as usize;
    let stride_y = scan_prop(buf, range_start, range_end, "stride_y")?
        .unwrap_or(1)
        .max(1) as usize;
    let padding = scan_prop(buf, range_start, range_end, "padding")?.unwrap_or(0);
    let padding_value = scan_prop(buf, range_start, range_end, "padding_value")?.unwrap_or(0);
    let pool_type = scan_prop(buf, range_start, range_end, "pool_type")?.unwrap_or(0);
    let pool_h = scan_prop(buf, range_start, range_end, "pooling_height")?.unwrap_or(-1);
    let pool_w = scan_prop(buf, range_start, range_end, "pooling_width")?.unwrap_or(-1);
    let pool_sx = scan_prop(buf, range_start, range_end, "pooling_stride_x")?.unwrap_or(-1);
    let pool_sy = scan_prop(buf, range_start, range_end, "pooling_stride_y")?.unwrap_or(-1);
    let act_bits = scan_prop(buf, range_start, range_end, "act_bits")?
        .unwrap_or(1)
        .max(1) as u32;
    let activation = scan_prop(buf, range_start, range_end, "activation")?.unwrap_or(1);
    let input_channels = scan_prop(buf, range_start, range_end, "input_channels")?
        .unwrap_or(0)
        .max(0) as usize;

    Ok(SwLayer {
        name,
        kind,
        weights,
        weights_pw,
        threshold,
        act_step,
        filters,
        units,
        kernel: [kernel_h, kernel_w],
        stride: [stride_x, stride_y],
        padding,
        padding_value,
        pool_type,
        pool_size: [pool_h, pool_w],
        pool_stride: [pool_sy, pool_sx],
        act_bits,
        activation,
        input_channels,
    })
}

fn prop_usize_from_first(buf: &[u8], table: usize, ordered: &[usize], key: &str) -> Result<usize> {
    let range_end = ordered
        .iter()
        .copied()
        .find(|&off| off > table)
        .unwrap_or(buf.len());
    let value = scan_prop(buf, table, range_end, key)?
        .ok_or_else(|| AkidaModelError::parse_error(format!("first layer missing {key}")))?;
    if value <= 0 {
        return Err(AkidaModelError::parse_error(format!(
            "first layer {key} is {value}"
        )));
    }
    Ok(value as usize)
}

fn run_neural(layer: &SwLayer, input: &Tensor) -> Result<Tensor> {
    match layer.kind {
        LayerKind::InputConvolutional => conv2d(layer, input, false),
        LayerKind::Convolutional => conv2d(layer, input, true),
        LayerKind::SeparableConvolutional => separable(layer, input),
        LayerKind::FullyConnected => fully_connected(layer, input),
    }
}

fn conv2d(layer: &SwLayer, input: &Tensor, flip: bool) -> Result<Tensor> {
    let [k0, k1] = layer.kernel;
    let [s0, s1] = layer.stride;
    let cin = input.c;
    let cout = if layer.filters > 0 {
        layer.filters
    } else {
        layer.threshold.len()
    };
    let expect = k0 * k1 * cin * cout;
    if layer.weights.len() != expect {
        return Err(AkidaModelError::parse_error(format!(
            "layer {} weights {} != {k0}x{k1}x{cin}x{cout}",
            layer.name,
            layer.weights.len()
        )));
    }
    let (out0, pad0_b, _) = output_and_pad(input.d0, k0, s0, layer.padding);
    let (out1, pad1_b, _) = output_and_pad(input.d1, k1, s1, layer.padding);
    let mut out = Tensor::zeros(out0, out1, cout);
    for i in 0..out0 {
        for j in 0..out1 {
            for oc in 0..cout {
                let mut acc: i32 = 0;
                for ki in 0..k0 {
                    for kj in 0..k1 {
                        let src_i = i as i32 * s0 as i32 + ki as i32 - pad0_b;
                        let src_j = j as i32 * s1 as i32 + kj as i32 - pad1_b;
                        let (wk_i, wk_j) = if flip {
                            (k0 - 1 - ki, k1 - 1 - kj)
                        } else {
                            (ki, kj)
                        };
                        for ic in 0..cin {
                            let sample = sample_pad(input, src_i, src_j, ic, layer.padding_value);
                            let w_idx = ((wk_i * k1 + wk_j) * cin + ic) * cout + oc;
                            acc += sample * i32::from(layer.weights[w_idx]);
                        }
                    }
                }
                out.set(i, j, oc, acc);
            }
        }
    }
    Ok(out)
}

fn separable(layer: &SwLayer, input: &Tensor) -> Result<Tensor> {
    let [k0, k1] = layer.kernel;
    let [s0, s1] = layer.stride;
    let cin = input.c;
    let dw_expect = k0 * k1 * cin;
    if layer.weights.len() != dw_expect {
        return Err(AkidaModelError::parse_error(format!(
            "layer {} depthwise weights {} != {k0}x{k1}x{cin}",
            layer.name,
            layer.weights.len()
        )));
    }
    let cout = if layer.filters > 0 {
        layer.filters
    } else {
        layer.threshold.len()
    };
    if layer.weights_pw.len() != cin * cout {
        return Err(AkidaModelError::parse_error(format!(
            "layer {} pointwise weights {} != {cin}x{cout}",
            layer.name,
            layer.weights_pw.len()
        )));
    }
    let (out0, pad0_b, _) = output_and_pad(input.d0, k0, s0, layer.padding);
    let (out1, pad1_b, _) = output_and_pad(input.d1, k1, s1, layer.padding);
    let mut depth = Tensor::zeros(out0, out1, cin);
    for i in 0..out0 {
        for j in 0..out1 {
            for ic in 0..cin {
                let mut acc: i32 = 0;
                for ki in 0..k0 {
                    for kj in 0..k1 {
                        let src_i = i as i32 * s0 as i32 + ki as i32 - pad0_b;
                        let src_j = j as i32 * s1 as i32 + kj as i32 - pad1_b;
                        let sample = sample_pad(input, src_i, src_j, ic, layer.padding_value);
                        let wk_i = k0 - 1 - ki;
                        let wk_j = k1 - 1 - kj;
                        let w_idx = (wk_i * k1 + wk_j) * cin + ic;
                        acc += sample * i32::from(layer.weights[w_idx]);
                    }
                }
                depth.set(i, j, ic, acc);
            }
        }
    }
    let mut out = Tensor::zeros(out0, out1, cout);
    for i in 0..out0 {
        for j in 0..out1 {
            for oc in 0..cout {
                let mut acc: i32 = 0;
                for ic in 0..cin {
                    let w_idx = ic * cout + oc;
                    acc += depth.get(i, j, ic) * i32::from(layer.weights_pw[w_idx]);
                }
                out.set(i, j, oc, acc);
            }
        }
    }
    Ok(out)
}

fn fully_connected(layer: &SwLayer, input: &Tensor) -> Result<Tensor> {
    let flat = flatten_fortran(input);
    let units = if layer.units > 0 {
        layer.units
    } else {
        layer.threshold.len()
    };
    if layer.weights.len() != flat.len() * units {
        return Err(AkidaModelError::parse_error(format!(
            "layer {} fc weights {} != {}x{units}",
            layer.name,
            layer.weights.len(),
            flat.len()
        )));
    }
    let mut out = Tensor::zeros(1, 1, units);
    for oc in 0..units {
        let mut acc: i32 = 0;
        for (ic, &sample) in flat.iter().enumerate() {
            let w_idx = ic * units + oc;
            acc += sample * i32::from(layer.weights[w_idx]);
        }
        out.set(0, 0, oc, acc);
    }
    Ok(out)
}

fn apply_pool(layer: &SwLayer, pot: &Tensor) -> Result<Tensor> {
    match layer.pool_type {
        0 => Ok(pot.clone()),
        1 => max_pool(layer, pot),
        2 => global_sum(pot),
        other => Err(AkidaModelError::parse_error(format!(
            "layer {} has unsupported pool_type {other}",
            layer.name
        ))),
    }
}

fn max_pool(layer: &SwLayer, pot: &Tensor) -> Result<Tensor> {
    let p0 = if layer.pool_size[0] > 0 {
        layer.pool_size[0] as usize
    } else {
        2
    };
    let p1 = if layer.pool_size[1] > 0 {
        layer.pool_size[1] as usize
    } else {
        2
    };
    let s0 = if layer.pool_stride[0] > 0 {
        layer.pool_stride[0] as usize
    } else {
        p0
    };
    let s1 = if layer.pool_stride[1] > 0 {
        layer.pool_stride[1] as usize
    } else {
        p1
    };
    if pot.d0 < p0 || pot.d1 < p1 {
        return Err(AkidaModelError::parse_error(format!(
            "layer {} max pool {p0}x{p1} exceeds {}x{}",
            layer.name, pot.d0, pot.d1
        )));
    }
    let out0 = (pot.d0 - p0) / s0 + 1;
    let out1 = (pot.d1 - p1) / s1 + 1;
    let mut out = Tensor::zeros(out0, out1, pot.c);
    for i in 0..out0 {
        for j in 0..out1 {
            for k in 0..pot.c {
                let mut best = i32::MIN;
                for pi in 0..p0 {
                    for pj in 0..p1 {
                        best = best.max(pot.get(i * s0 + pi, j * s1 + pj, k));
                    }
                }
                out.set(i, j, k, best);
            }
        }
    }
    Ok(out)
}

fn global_sum(pot: &Tensor) -> Result<Tensor> {
    let mut out = Tensor::zeros(1, 1, pot.c);
    for k in 0..pot.c {
        let mut acc: i32 = 0;
        for i in 0..pot.d0 {
            for j in 0..pot.d1 {
                acc = acc.saturating_add(pot.get(i, j, k));
            }
        }
        out.set(0, 0, k, acc);
    }
    Ok(out)
}

fn activate(layer: &SwLayer, pot: &Tensor) -> Result<Tensor> {
    let channels = pot.c;
    if layer.threshold.len() != channels || layer.act_step.len() != channels {
        return Err(AkidaModelError::parse_error(format!(
            "layer {} threshold/act_step length does not match {channels} channels",
            layer.name
        )));
    }
    let levels = if layer.act_bits >= 31 {
        i32::MAX
    } else {
        (1i32 << layer.act_bits) - 1
    };
    let mut out = Tensor::zeros(pot.d0, pot.d1, pot.c);
    for i in 0..pot.d0 {
        for j in 0..pot.d1 {
            for k in 0..channels {
                let x = pot.get(i, j, k);
                let thr = layer.threshold[k];
                let step = layer.act_step[k];
                let q = if x <= thr || step == 0.0 {
                    0
                } else {
                    let raw = ((x - thr) as f32 / step).ceil() as i32;
                    raw.clamp(0, levels)
                };
                out.set(i, j, k, q);
            }
        }
    }
    Ok(out)
}

fn flatten_fortran(t: &Tensor) -> Vec<i32> {
    let mut flat = Vec::with_capacity(t.data.len());
    for k in 0..t.c {
        for j in 0..t.d1 {
            for i in 0..t.d0 {
                flat.push(t.get(i, j, k));
            }
        }
    }
    flat
}

fn flatten_units(t: &Tensor) -> Vec<i32> {
    if t.d0 == 1 && t.d1 == 1 {
        t.data.clone()
    } else {
        flatten_fortran(t)
    }
}

fn output_and_pad(in_len: usize, kernel: usize, stride: usize, padding: i32) -> (usize, i32, i32) {
    if padding == 0 {
        let out = if in_len + 0 < kernel {
            1
        } else {
            (in_len - kernel) / stride + 1
        };
        (out.max(1), 0, 0)
    } else {
        let out = in_len.div_ceil(stride);
        let pad_total = ((out.saturating_sub(1)) * stride + kernel).saturating_sub(in_len);
        let pad_before = (pad_total / 2) as i32;
        let pad_after = (pad_total - pad_total / 2) as i32;
        (out.max(1), pad_before, pad_after)
    }
}

fn sample_pad(input: &Tensor, i: i32, j: i32, k: usize, pad_value: i32) -> i32 {
    if i < 0 || j < 0 || i >= input.d0 as i32 || j >= input.d1 as i32 {
        pad_value
    } else {
        input.get(i as usize, j as usize, k)
    }
}

fn read_variables(buf: &[u8], vec: usize) -> Result<Vec<(String, Vec<u8>)>> {
    let count = read_u32(buf, vec)? as usize;
    if count > 16 {
        return Err(AkidaModelError::parse_error(format!(
            "implausible variable count {count}"
        )));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let slot = vec + 4 + i * 4;
        let table = indir(buf, slot)?;
        let fields = table_fields(buf, table)?;
        let name_off = field_offset(&fields, 0)
            .ok_or_else(|| AkidaModelError::parse_error("variable has no name"))?;
        let data_off = field_offset(&fields, 2)
            .ok_or_else(|| AkidaModelError::parse_error("variable has no data"))?;
        let name = read_string(buf, table + name_off)?;
        let data_vec = indir(buf, table + data_off)?;
        let len = read_u32(buf, data_vec)? as usize;
        let start = data_vec + 4;
        let end = start
            .checked_add(len)
            .ok_or_else(|| AkidaModelError::parse_error("variable data overflow"))?;
        if end > buf.len() {
            return Err(AkidaModelError::parse_error("variable data out of bounds"));
        }
        out.push((name, buf[start..end].to_vec()));
    }
    Ok(out)
}

fn scan_prop(buf: &[u8], start: usize, end: usize, key: &str) -> Result<Option<i32>> {
    let key_bytes = key.as_bytes();
    let key_len = key_bytes.len();
    if end > buf.len() || start >= end || key_len == 0 {
        return Ok(None);
    }
    let mut i = start.saturating_add(4);
    while i + key_len <= end {
        if &buf[i..i + key_len] == key_bytes {
            let namelen = read_u32(buf, i - 4)? as usize;
            if namelen == key_len {
                // Tag 8 records carry an explicit value. Check that first:
                // a tag-8 value of 4 (weights_bits, act_bits) must not be
                // mistaken for a tag-4 default-zero record.
                if i >= 12 {
                    let tag8 = read_u32(buf, i - 12)?;
                    if tag8 == 8 {
                        return Ok(Some(read_i32(buf, i - 8)?));
                    }
                }
                if i >= 8 {
                    let tag4 = read_u32(buf, i - 8)?;
                    if tag4 == 4 {
                        return Ok(Some(0));
                    }
                }
            }
        }
        i += 1;
    }
    Ok(None)
}

fn bytes_i8(bytes: &[u8]) -> Vec<i8> {
    bytes.iter().map(|&b| b as i8).collect()
}

fn bytes_i32(bytes: &[u8]) -> Result<Vec<i32>> {
    if bytes.len() % 4 != 0 {
        return Err(AkidaModelError::parse_error(
            "threshold vector is not a multiple of 4 bytes",
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn bytes_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        return Err(AkidaModelError::parse_error(
            "act_step vector is not a multiple of 4 bytes",
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn table_fields(buf: &[u8], table: usize) -> Result<Vec<u16>> {
    let soff = read_i32(buf, table)?;
    let vt = (table as i64 - i64::from(soff)) as usize;
    if vt + 4 > buf.len() {
        return Err(AkidaModelError::parse_error("vtable out of bounds"));
    }
    let vsize = read_u16(buf, vt)? as usize;
    if vsize < 4 || vt + vsize > buf.len() {
        return Err(AkidaModelError::parse_error("vtable size out of bounds"));
    }
    let n = (vsize - 4) / 2;
    let mut fields = Vec::with_capacity(n);
    for i in 0..n {
        fields.push(read_u16(buf, vt + 4 + i * 2)?);
    }
    Ok(fields)
}

fn field_offset(fields: &[u16], index: usize) -> Option<usize> {
    fields
        .get(index)
        .copied()
        .filter(|&off| off != 0)
        .map(usize::from)
}

fn indir(buf: &[u8], abs: usize) -> Result<usize> {
    let rel = read_i32(buf, abs)?;
    let dest = abs as i64 + i64::from(rel);
    if dest < 0 || dest as usize >= buf.len() {
        return Err(AkidaModelError::parse_error(
            "indirect offset out of bounds",
        ));
    }
    Ok(dest as usize)
}

fn read_string(buf: &[u8], abs: usize) -> Result<String> {
    let dest = indir(buf, abs)?;
    let len = read_u32(buf, dest)? as usize;
    let start = dest + 4;
    let end = start
        .checked_add(len)
        .ok_or_else(|| AkidaModelError::parse_error("string overflow"))?;
    if end > buf.len() {
        return Err(AkidaModelError::parse_error("string out of bounds"));
    }
    String::from_utf8(buf[start..end].to_vec())
        .map_err(|_| AkidaModelError::parse_error("string is not utf-8"))
}

fn read_u16(buf: &[u8], off: usize) -> Result<u16> {
    if off + 2 > buf.len() {
        return Err(AkidaModelError::parse_error("u16 out of bounds"));
    }
    Ok(u16::from_le_bytes([buf[off], buf[off + 1]]))
}

fn read_u32(buf: &[u8], off: usize) -> Result<u32> {
    if off + 4 > buf.len() {
        return Err(AkidaModelError::parse_error("u32 out of bounds"));
    }
    Ok(u32::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
    ]))
}

fn read_i32(buf: &[u8], off: usize) -> Result<i32> {
    Ok(read_u32(buf, off)? as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npu_mode_parses_bear_dog_names() {
        assert_eq!(NpuMode::parse("software").unwrap(), NpuMode::Software);
        assert_eq!(NpuMode::parse("hardware").unwrap(), NpuMode::Hardware);
        assert_eq!(NpuMode::parse("auto").unwrap(), NpuMode::Auto);
        assert!(NpuMode::parse("vfio").is_err());
    }
}
