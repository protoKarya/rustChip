// SPDX-License-Identifier: AGPL-3.0-or-later

//! Gaia Mesh Sentinel — Live NPU watchdog for the organism
//!
//! Runs continuously, consuming real sensor feeds from the LAN/WAN mesh.
//! Classifies: HEALTHY | DEGRADED | GATE_DOWN | ANOMALY | INTRUSION
//! Outputs JSON to /opt/Gaia/data/gut/npu-sentinel.json

use akida_driver::{NpuBackend, SoftwareBackend, pack_software_model};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const RS: usize = 32;
const IS: usize = 12;
const OS: usize = 5;
const LEAK: f32 = 0.85;

const LABELS: &[&str] = &["HEALTHY", "DEGRADED", "GATE_DOWN", "ANOMALY", "INTRUSION"];

const GATES: &[(&str, &str)] = &[
    ("eastGate", "192.168.4.244"),
    ("northGate", "192.168.4.147"),
    ("sporeGate", "192.168.4.3"),
    ("ironGate", "192.168.4.237"),
    ("router", "192.168.4.1"),
    ("mikrotik", "192.168.4.2"),
];

fn ping_ms(ip: &str) -> f32 {
    let out = Command::new("ping").args(["-c1", "-W1", ip]).output();
    match out {
        Ok(o) => {
            let s = String::from_utf8_lossy(&o.stdout);
            s.lines()
                .find(|l| l.contains("time="))
                .and_then(|l| l.split("time=").nth(1))
                .and_then(|t| t.split(' ').next())
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(-1.0)
        }
        Err(_) => -1.0,
    }
}

fn mem_used_pct() -> f32 {
    let out = Command::new("free").arg("-m").output();
    match out {
        Ok(o) => {
            let s = String::from_utf8_lossy(&o.stdout);
            if let Some(line) = s.lines().find(|l| l.starts_with("Mem:")) {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 3 {
                    let total: f32 = parts[1].parse().unwrap_or(1.0);
                    let used: f32 = parts[2].parse().unwrap_or(0.0);
                    return used / total;
                }
            }
            0.0
        }
        Err(_) => 0.0,
    }
}

fn cpu_load() -> f32 {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|v| v.parse().ok()))
        .unwrap_or(0.0)
}

fn socket_count() -> f32 {
    std::fs::read_dir("/run/membrane/")
        .map(|entries| {
            entries
                .flatten()
                .filter(|e| e.path().extension().map_or(false, |ext| ext == "sock"))
                .count() as f32
        })
        .unwrap_or(0.0)
}

fn ollama_model_count(port: u16) -> f32 {
    let out = Command::new("curl")
        .args([
            "-s",
            "-m",
            "2",
            &format!("http://localhost:{port}/api/tags"),
        ])
        .output();
    match out {
        Ok(o) => {
            let s = String::from_utf8_lossy(&o.stdout);
            s.matches("\"name\"").count() as f32
        }
        Err(_) => 0.0,
    }
}

fn collect_features() -> Vec<f32> {
    let mut features = vec![0.0f32; IS];

    for (i, (_name, ip)) in GATES.iter().enumerate().take(6) {
        let ms = ping_ms(ip);
        // Reserve exactly 1.0 for an unreachable gate. Live latency is
        // normalized over 100 ms and capped below the down sentinel.
        features[i] = if ms < 0.0 {
            1.0
        } else {
            (ms / 100.0).min(0.99)
        };
    }
    features[6] = mem_used_pct();
    features[7] = (cpu_load() / 24.0).min(1.0);
    features[8] = (socket_count() / 48.0).min(1.0);
    features[9] = (ollama_model_count(11436) / 40.0).min(1.0);

    let alive = (0..6).filter(|&i| features[i] < 1.0).count();
    features[10] = alive as f32 / 6.0;

    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let hour = ((secs % 86400) as f32) / 86400.0;
    features[11] = (hour * std::f32::consts::TAU).sin() * 0.5 + 0.5;

    features
}

fn build_weights() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut w_in = vec![0.0f32; RS * IS];
    for j in 0..IS.min(RS) {
        w_in[j * IS + j] = 1.5;
    }
    let w_res = vec![0.0f32; RS * RS];
    let mut w_out = vec![0.0f32; OS * RS];

    // HEALTHY: all gates alive, normal mem/cpu, good socket ratio
    w_out[0 * RS + 10] = 2.0; // gates_alive_ratio high
    w_out[0 * RS + 6] = -0.5; // mem not maxed
    w_out[0 * RS + 7] = -0.3; // cpu not maxed

    // DEGRADED: some gates slow
    w_out[1 * RS + 0] = 0.5; // eastGate slow
    w_out[1 * RS + 1] = 0.5; // northGate slow
    w_out[1 * RS + 6] = 0.8; // high memory

    // GATE_DOWN: gate ping = 1.0 (down)
    for g in 0..6 {
        w_out[2 * RS + g] = 1.2;
    }
    w_out[2 * RS + 10] = -2.0; // gates_alive ratio low

    // ANOMALY: unexpected patterns
    w_out[3 * RS + 8] = -1.5; // sockets disappeared
    w_out[3 * RS + 9] = -1.0; // ollama models gone
    w_out[3 * RS + 7] = 1.5; // cpu spike

    // INTRUSION: abnormal at night, high cpu, gates acting weird
    w_out[4 * RS + 7] = 1.2; // cpu spike
    w_out[4 * RS + 11] = -1.0; // night time
    w_out[4 * RS + 8] = -1.5; // sockets changed

    (w_in, w_res, w_out)
}

fn write_state(label: &str, confidence: f32, features: &[f32], latency_us: u64, cycle: u64) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let gates_json: String = GATES
        .iter()
        .enumerate()
        .map(|(i, (name, _))| {
            let status = if features[i] >= 1.0 { "DOWN" } else { "ALIVE" };
            format!(
                "    \"{name}\": {{\"ping_norm\": {:.3}, \"status\": \"{status}\"}}",
                features[i]
            )
        })
        .collect::<Vec<_>>()
        .join(",\n");

    let json = format!(
        r#"{{
  "ts": {ts},
  "cycle": {cycle},
  "classification": "{label}",
  "confidence": {confidence:.4},
  "latency_us": {latency_us},
  "features": {{
    "gates": {{
{gates_json}
    }},
    "memory_pct": {:.3},
    "cpu_load_norm": {:.3},
    "socket_ratio": {:.3},
    "ollama_models_norm": {:.3},
    "gates_alive_ratio": {:.3},
    "circadian": {:.3}
  }},
  "backend": "Software",
  "model": "ESN({IS}→{RS}→{OS})"
}}"#,
        features[6], features[7], features[8], features[9], features[10], features[11]
    );

    let _ = std::fs::write("/opt/Gaia/data/gut/npu-sentinel.json", &json);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("═══════════════════════════════════════════════════════════════");
    println!("  Gaia Mesh Sentinel — Live NPU Watchdog");
    println!("  Sensors  : 6 gate pings + memory + CPU + sockets + ollama");
    println!("  Model    : ESN({IS}→{RS}→{OS}) with leak={LEAK}");
    println!("  Outputs  : HEALTHY / DEGRADED / GATE_DOWN / ANOMALY / INTRUSION");
    println!("  Target   : /opt/Gaia/data/gut/npu-sentinel.json");
    println!("  Cycle    : 10 seconds");
    println!("═══════════════════════════════════════════════════════════════");
    println!();

    let (w_in, w_res, w_out) = build_weights();
    let model_blob = pack_software_model(RS, IS, OS, LEAK, &w_in, &w_res, &w_out);

    let mut npu = SoftwareBackend::init("0")?;
    npu.load_model(&model_blob)?;

    let mut cycle: u64 = 0;
    loop {
        let t0 = Instant::now();
        let features = collect_features();
        let output = npu.infer(&features)?;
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
            "  [{cycle:6}] {label} (conf={confidence:.2}) lat={}µs  alive={:.0}%  mem={:.0}%  cpu={:.1}",
            latency.as_micros(),
            features[10] * 100.0,
            features[6] * 100.0,
            features[7] * 24.0
        );

        write_state(
            label,
            confidence,
            &features,
            latency.as_micros() as u64,
            cycle,
        );
        cycle += 1;
        std::thread::sleep(Duration::from_secs(10));
    }
}
