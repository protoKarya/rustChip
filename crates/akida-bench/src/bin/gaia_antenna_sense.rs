// SPDX-License-Identifier: AGPL-3.0-or-later

//! Gaia Antenna Sense — NPU spatial awareness from WiFi + LAN probes
//!
//! Classifies: HOUSE1_ONLY | HOUSE2_ONLY | TRANSITIONING | BOTH_ACTIVE | QUIET
//! Writes to /opt/Gaia/data/gut/npu-antenna.json

use akida_driver::{NpuBackend, SoftwareBackend, pack_software_model};
use std::env;
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const RS: usize = 16;
const IS: usize = 8;
const OS: usize = 5;
const LEAK: f32 = 0.8;

const LABELS: &[&str] = &[
    "HOUSE1_ONLY",
    "HOUSE2_ONLY",
    "TRANSITIONING",
    "BOTH_ACTIVE",
    "QUIET",
];

fn router_wifi_count(iface: &str) -> f32 {
    let cmd = format!("iwinfo {iface} assoclist 2>/dev/null | grep -c 'dBm' || echo 0");
    let router = env::var("GAIA_ROUTER_SSH").unwrap_or_else(|_| "root@192.168.4.1".to_owned());
    let out = Command::new("ssh")
        .args([
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=3",
            "-o",
            "StrictHostKeyChecking=yes",
            &router,
            &cmd,
        ])
        .output();
    out.ok()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .trim()
                .parse()
                .unwrap_or(0.0)
        })
        .unwrap_or(0.0)
}

fn ping_alive(ip: &str) -> f32 {
    let out = Command::new("ping").args(["-c1", "-W1", ip]).output();
    match out {
        Ok(o) if o.status.success() => 1.0,
        _ => 0.0,
    }
}

fn collect_features() -> Vec<f32> {
    let mut f = vec![0.0f32; IS];

    let c1 = router_wifi_count("wlan1"); // 5GHz "Black Mesa"
    let c2 = router_wifi_count("wlan0"); // 2.4GHz "Aperture Science"
    f[0] = (c1 / 10.0).min(1.0);
    f[1] = (c2 / 10.0).min(1.0);
    f[2] = if c1 + c2 > 0.0 { c1 / (c1 + c2) } else { 0.5 };

    // LAN traffic
    if let Ok(s) = std::fs::read_to_string("/proc/net/dev") {
        for line in s.lines() {
            if line.contains("enp") || line.contains("eth0") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 10 {
                    f[3] = (parts[1].parse::<f64>().unwrap_or(0.0) / 1e11).min(1.0) as f32;
                    f[4] = (parts[9].parse::<f64>().unwrap_or(0.0) / 1e11).min(1.0) as f32;
                }
            }
        }
    }

    let pixel_ip = env::var("GAIA_PIXEL_IP").unwrap_or_else(|_| "192.168.4.202".to_owned());
    let bridge_ip = env::var("GAIA_BRIDGE_IP").unwrap_or_else(|_| "192.168.4.111".to_owned());
    f[5] = ping_alive(&pixel_ip);
    f[6] = ping_alive(&bridge_ip);

    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    f[7] = (((secs % 86400) as f32 / 86400.0) * std::f32::consts::TAU).sin() * 0.5 + 0.5;

    f
}

fn build_weights() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut w_in = vec![0.0f32; RS * IS];
    for j in 0..IS.min(RS) {
        w_in[j * IS + j] = 1.5;
    }
    let w_res = vec![0.0f32; RS * RS];
    let mut w_out = vec![0.0f32; OS * RS];

    // HOUSE1_ONLY: LAN1 active, LAN2 quiet
    w_out[0 * RS + 0] = 1.5; // 5GHz clients
    w_out[0 * RS + 5] = -1.5; // no pixel
    w_out[0 * RS + 6] = -1.0; // no bridge

    // HOUSE2_ONLY: pixel alive, low LAN1
    w_out[1 * RS + 5] = 2.0; // pixel alive
    w_out[1 * RS + 0] = -1.0; // low 5GHz

    // TRANSITIONING: both partially active
    w_out[2 * RS + 2] = -1.5; // ratio shifting (not 0 or 1)
    w_out[2 * RS + 5] = 0.5;
    w_out[2 * RS + 0] = 0.5;

    // BOTH_ACTIVE: everything alive
    w_out[3 * RS + 0] = 1.0;
    w_out[3 * RS + 1] = 1.0;
    w_out[3 * RS + 5] = 1.0;
    w_out[3 * RS + 6] = 1.0;

    // QUIET: nobody, low everything
    w_out[4 * RS + 0] = -1.0;
    w_out[4 * RS + 1] = -1.0;
    w_out[4 * RS + 5] = -1.0;
    w_out[4 * RS + 7] = -0.5; // nighttime bias

    (w_in, w_res, w_out)
}

fn write_state(label: &str, confidence: f32, features: &[f32], latency_us: u64, cycle: u64) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let json = format!(
        r#"{{
  "ts": {ts},
  "cycle": {cycle},
  "spatial_state": "{label}",
  "confidence": {confidence:.4},
  "latency_us": {latency_us},
  "features": {{
    "lan1_5ghz_norm": {:.3},
    "lan1_24ghz_norm": {:.3},
    "house_ratio": {:.3},
    "rx_norm": {:.3},
    "tx_norm": {:.3},
    "pixel_alive": {:.0},
    "bridge_alive": {:.0},
    "circadian": {:.3}
  }},
  "backend": "Software",
  "model": "ESN({IS}→{RS}→{OS})"
}}"#,
        features[0],
        features[1],
        features[2],
        features[3],
        features[4],
        features[5],
        features[6],
        features[7]
    );

    let _ = std::fs::write("/opt/Gaia/data/gut/npu-antenna.json", &json);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("═══════════════════════════════════════════════════════════════");
    println!("  Gaia Antenna Sense — NPU Spatial Awareness");
    println!("  Sources  : Router WiFi RSSI + LAN traffic + bridge probe");
    println!("  Model    : ESN({IS}→{RS}→{OS}) leak={LEAK}");
    println!("  Outputs  : HOUSE1_ONLY / HOUSE2_ONLY / TRANSITIONING / BOTH_ACTIVE / QUIET");
    println!("  Cycle    : 60 seconds");
    println!("═══════════════════════════════════════════════════════════════");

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
            "  [{cycle:4}] {label} (conf={confidence:.2}) 5g={:.0} 2.4g={:.0} pixel={} bridge={} lat={}µs",
            features[0] * 10.0,
            features[1] * 10.0,
            if features[5] > 0.5 { "UP" } else { "DOWN" },
            if features[6] > 0.5 { "UP" } else { "DOWN" },
            latency.as_micros()
        );

        write_state(
            label,
            confidence,
            &features,
            latency.as_micros() as u64,
            cycle,
        );
        cycle += 1;
        std::thread::sleep(Duration::from_secs(60));
    }
}
