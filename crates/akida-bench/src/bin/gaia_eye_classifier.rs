// SPDX-License-Identifier: AGPL-3.0-or-later

//! Gaia Eye Classifier — NPU vision from sporeGate's Brio 100 webcam
//!
//! Classifies: EMPTY | KEVIN_PRESENT | MOVEMENT | OBJECT_CHANGE | UNKNOWN
//! Writes to /opt/Gaia/data/gut/npu-eye.json

use akida_driver::{NpuBackend, SoftwareBackend, pack_software_model};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const RS: usize = 24;
const IS: usize = 8;
const OS: usize = 5;
const LEAK: f32 = 0.9;

const LABELS: &[&str] = &[
    "EMPTY",
    "KEVIN_PRESENT",
    "MOVEMENT",
    "OBJECT_CHANGE",
    "UNKNOWN",
];

fn capture_spore_frame() -> Option<Vec<u8>> {
    let out = Command::new("ssh")
        .args([
            "-o",
            "ConnectTimeout=3",
            "-o",
            "BatchMode=yes",
            "sporegate@192.168.4.3",
            "ffmpeg",
            "-f",
            "v4l2",
            "-i",
            "/dev/video0",
            "-vframes",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            "32x32",
            "-loglevel",
            "quiet",
            "pipe:1",
        ])
        .output();
    match out {
        Ok(o) if !o.stdout.is_empty() => Some(o.stdout),
        _ => None,
    }
}

fn frame_features(raw: &[u8]) -> Vec<f32> {
    let mut features = vec![0.0f32; IS];
    if raw.is_empty() {
        return features;
    }
    let n = raw.len() as f32;

    let mean: f32 = raw.iter().map(|&b| b as f32).sum::<f32>() / n;
    features[0] = mean / 255.0;

    let var: f32 = raw.iter().map(|&b| (b as f32 - mean).powi(2)).sum::<f32>() / n;
    features[1] = (var.sqrt() / 128.0).min(1.0);

    let half = (n.sqrt() as usize) / 2;
    let size = n.sqrt() as usize;
    for qy in 0..2usize {
        for qx in 0..2usize {
            let mut sum = 0.0f32;
            let mut count = 0u32;
            for y in (qy * half)..((qy + 1) * half).min(size) {
                for x in (qx * half)..((qx + 1) * half).min(size) {
                    let idx = y * size + x;
                    if idx < raw.len() {
                        sum += raw[idx] as f32;
                        count += 1;
                    }
                }
            }
            features[2 + qy * 2 + qx] = if count > 0 {
                sum / (count as f32 * 255.0)
            } else {
                0.0
            };
        }
    }

    let mut edge_sum = 0.0f32;
    for i in 1..raw.len() {
        edge_sum += (raw[i] as f32 - raw[i - 1] as f32).abs();
    }
    features[6] = (edge_sum / (n * 128.0)).min(1.0);

    let mut hist = [0u32; 16];
    for &b in raw {
        hist[(b >> 4) as usize] += 1;
    }
    let mut entropy = 0.0f32;
    for &h in &hist {
        if h > 0 {
            let p = h as f32 / n;
            entropy -= p * p.log2();
        }
    }
    features[7] = (entropy / 4.0).min(1.0);

    features
}

fn build_weights() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut w_in = vec![0.0f32; RS * IS];
    for j in 0..IS.min(RS) {
        w_in[j * IS + j] = 1.5;
    }
    let w_res = vec![0.0f32; RS * RS];
    let mut w_out = vec![0.0f32; OS * RS];

    // EMPTY: low brightness, low edge, low entropy
    w_out[0 * RS + 0] = -1.0; // dark
    w_out[0 * RS + 6] = -1.0; // low edge
    w_out[0 * RS + 7] = -0.5; // low entropy

    // KEVIN_PRESENT: moderate brightness, high edge (person shape), high entropy
    w_out[1 * RS + 0] = 0.5;
    w_out[1 * RS + 6] = 1.5;
    w_out[1 * RS + 7] = 1.2;
    w_out[1 * RS + 1] = 0.8; // high contrast

    // MOVEMENT: quadrant changes (will be boosted by temporal delta)
    w_out[2 * RS + 2] = 0.8;
    w_out[2 * RS + 3] = 0.8;
    w_out[2 * RS + 4] = 0.8;
    w_out[2 * RS + 5] = 0.8;
    w_out[2 * RS + 6] = 1.0; // edge change

    // OBJECT_CHANGE: entropy shift
    w_out[3 * RS + 7] = 1.5;
    w_out[3 * RS + 1] = 1.0; // contrast change

    // UNKNOWN: baseline
    w_out[4 * RS + 0] = 0.1;

    (w_in, w_res, w_out)
}

fn write_state(
    label: &str,
    confidence: f32,
    features: &[f32],
    latency_us: u64,
    source: &str,
    cycle: u64,
) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let names = [
        "brightness",
        "contrast",
        "q_tl",
        "q_tr",
        "q_bl",
        "q_br",
        "edge_energy",
        "entropy",
    ];
    let feat_json: String = features
        .iter()
        .enumerate()
        .map(|(i, v)| format!("    \"{}\": {v:.4}", names[i]))
        .collect::<Vec<_>>()
        .join(",\n");

    let json = format!(
        r#"{{
  "ts": {ts},
  "cycle": {cycle},
  "source": "{source}",
  "classification": "{label}",
  "confidence": {confidence:.4},
  "latency_us": {latency_us},
  "features": {{
{feat_json}
  }},
  "backend": "Software",
  "model": "ESN({IS}→{RS}→{OS})"
}}"#
    );

    let _ = std::fs::write("/opt/Gaia/data/gut/npu-eye.json", &json);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("═══════════════════════════════════════════════════════════════");
    println!("  Gaia Eye Classifier — NPU Vision Pipeline");
    println!("  Sources  : sporeGate Brio 100 + Pixel eye images");
    println!("  Model    : ESN({IS}→{RS}→{OS}) leak={LEAK}");
    println!("  Outputs  : EMPTY / KEVIN_PRESENT / MOVEMENT / OBJECT_CHANGE / UNKNOWN");
    println!("  Cycle    : 30 seconds");
    println!("═══════════════════════════════════════════════════════════════");

    let (w_in, w_res, w_out) = build_weights();
    let model_blob = pack_software_model(RS, IS, OS, LEAK, &w_in, &w_res, &w_out);
    let mut npu = SoftwareBackend::init("0")?;
    npu.load_model(&model_blob)?;

    let mut prev_features: Option<Vec<f32>> = None;
    let mut cycle: u64 = 0;

    loop {
        let t0 = Instant::now();

        let (features, source) = if let Some(raw) = capture_spore_frame() {
            (frame_features(&raw), "sporeGate-brio100")
        } else {
            (vec![0.0f32; IS], "no-camera")
        };

        let mut input = features.clone();
        if let Some(ref prev) = prev_features {
            let delta: f32 = input
                .iter()
                .zip(prev.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / IS as f32;
            if delta > 0.1 {
                input[6] = (input[6] + delta).min(1.0);
            }
        }

        let output = npu.infer(&input)?;
        let latency = t0.elapsed();

        let (best_idx, best_val) = output
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap_or((0, &0.0));
        let total: f32 = output.iter().map(|v| v.exp()).sum();
        let confidence = best_val.exp() / total;
        let label = LABELS[best_idx];

        println!(
            "  [{cycle:4}] {label} (conf={confidence:.2}) src={source} bright={:.2} edge={:.2} ent={:.2} lat={}µs",
            input[0],
            input[6],
            input[7],
            latency.as_micros()
        );

        write_state(
            label,
            confidence,
            &input,
            latency.as_micros() as u64,
            source,
            cycle,
        );
        prev_features = Some(features);
        cycle += 1;
        std::thread::sleep(Duration::from_secs(30));
    }
}
