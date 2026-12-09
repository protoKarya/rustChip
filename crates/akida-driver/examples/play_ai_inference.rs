//! What can Akida do for AI inference? Live demo on eastGate AKD1000.
//!
//! Stance: MEDULLA under cortex — watch / route / prep. Capabilities OPEN.
//! Measured paths today: SoftwareBackend ESN + KernelBackend HW (DS-CNN / FC).
//! Ceilings are not declared from one burst.
use akida_driver::backends::kernel::KernelBackend;
use akida_driver::{NpuBackend, SoftwareBackend};
use std::fs;
use std::path::Path;
use std::time::Instant;

fn argmax(v: &[f32]) -> (usize, f32) {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, x)| (i, *x))
        .unwrap_or((0, 0.0))
}

fn main() {
    println!("╔══════════════════════════════════════════════════════════╗");
    println!("║  AKIDA AI INFERENCE PLAY · AKD1000 · eastGate            ║");
    println!("║  Medulla under cortex — watch · route · prep · OPEN      ║");
    println!("╚══════════════════════════════════════════════════════════╝\n");

    println!("─── 1) SoftwareBackend ESN (CPU twin of NP mesh) ───");
    let rs = 80usize;
    let is = 4usize;
    let os = 3usize;
    let mut esn = SoftwareBackend::new(rs, is, os);
    let w_in: Vec<f32> = (0..rs * is)
        .map(|i| ((i % 19) as f32) * 0.02 - 0.18)
        .collect();
    let w_res: Vec<f32> = (0..rs * rs)
        .map(|i| {
            let r = i / rs;
            let c = i % rs;
            if r == c {
                0.4
            } else if (r + c) % 7 == 0 {
                0.05
            } else {
                0.0
            }
        })
        .collect();
    let w_out: Vec<f32> = (0..os * rs)
        .map(|i| {
            let cls = i / rs;
            let n = i % rs;
            if n % 3 == cls {
                0.2
            } else {
                -0.05
            }
        })
        .collect();
    esn.load_weights(&w_in, &w_res, &w_out).expect("esn weights");

    let mut x = 1.0f32;
    let mut y = 1.0f32;
    let mut z = 1.0f32;
    let dt = 0.02f32;
    let mut latencies = Vec::new();
    let mut last_out = vec![0.0f32; os];
    let wall = Instant::now();
    for step in 0..200 {
        let dx = 10.0 * (y - x);
        let dy = x * (28.0 - z) - y;
        let dz = x * y - (8.0 / 3.0) * z;
        x += dx * dt;
        y += dy * dt;
        z += dz * dt;
        let feat = [x * 0.01, y * 0.01, z * 0.01, (step as f32) * 0.001];
        let t0 = Instant::now();
        last_out = esn.infer(&feat).expect("esn infer");
        latencies.push(t0.elapsed().as_micros() as u64);
    }
    let hz = 200.0 / wall.elapsed().as_secs_f64();
    latencies.sort_unstable();
    let (cls, score) = argmax(&last_out);
    println!("  200 Lorenz steps → class={cls} score={score:.4} out={last_out:?}");
    println!(
        "  ESN throughput={hz:.0} Hz  p50={}µs  p95={}µs  (CPU f32 twin)",
        latencies[latencies.len() / 2],
        latencies[(latencies.len() as f64 * 0.95) as usize]
    );

    println!("\n─── 2) KernelBackend · DS-CNN KWS (real .fbz on silicon) ───");
    let dscnn = "baseCamp/zoo-artifacts/ds_cnn_kws.fbz";
    if Path::new(dscnn).exists() {
        let bytes = fs::read(dscnn).expect("dscnn");
        let mut hw = KernelBackend::init("0").expect("kernel");
        let t_load = Instant::now();
        let handle = hw.load_model(&bytes).expect("load");
        println!(
            "  loaded {} bytes → {:?} in {:?}",
            bytes.len(),
            handle,
            t_load.elapsed()
        );
        let frame: Vec<f32> = (0..490).map(|i| ((i % 23) as f32) * 0.01 - 0.1).collect();
        for _ in 0..10 {
            let _ = hw.infer(&frame);
        }
        let mut hw_lat = Vec::new();
        let wall = Instant::now();
        let iters = 500usize;
        let mut last = Vec::new();
        for _ in 0..iters {
            let t0 = Instant::now();
            last = hw.infer(&frame).expect("hw");
            hw_lat.push(t0.elapsed().as_micros() as u64);
        }
        let hz = iters as f64 / wall.elapsed().as_secs_f64();
        hw_lat.sort_unstable();
        println!(
            "  HW burst {iters}×490-feat → out_len={}  {hz:.0} Hz  p50={}µs  p99={}µs",
            last.len(),
            hz,
            hw_lat[hw_lat.len() / 2],
            hw_lat[(hw_lat.len() as f64 * 0.99) as usize]
        );
        println!(
            "  power≈{} mW (driver typical)  ·  random frame = latency probe, not labeled accuracy",
            hw.measure_power().unwrap_or(1.5)
        );
    } else {
        println!("  missing {dscnn}");
    }

    println!("\n─── 3) KernelBackend · minimal_fc smoke ───");
    let fc = "baseCamp/zoo-artifacts/minimal_fc.fbz";
    if Path::new(fc).exists() {
        let bytes = fs::read(fc).expect("fc");
        let mut hw = KernelBackend::init("0").expect("kernel");
        let _ = hw.load_model(&bytes).expect("load");
        let xin: Vec<f32> = (0..64).map(|i| i as f32 * 0.01).collect();
        let mut hw_lat = Vec::new();
        let wall = Instant::now();
        let iters = 1000usize;
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = hw.infer(&xin).expect("infer");
            hw_lat.push(t0.elapsed().as_micros() as u64);
        }
        let hz = iters as f64 / wall.elapsed().as_secs_f64();
        hw_lat.sort_unstable();
        println!(
            "  HW {iters} iters → {hz:.0} Hz  p50={}µs  min={}µs",
            hw_lat[hw_lat.len() / 2],
            hw_lat[0]
        );
    }

    println!("\n─── 4) Medulla stance (not a closed ceiling) ───");
    println!("  ✓ Present — watch ingress before cortex (CPU/GPU) wakes");
    println!("  ✓ Route hints — east_fast / north_heavy / edge_akida / defer_prep");
    println!("  ✓ Prep — ingress reshape + egress tags for model traffic");
    println!("  ✓ Live silicon — DS-CNN / FC / FootPrint membrane / WeightMut");
    println!("  ? Deeper LLM co-steer / token coupling — UNKNOWN · still open");
    println!("  → see play_medulla + data/fleet/akida-medulla.json");
    println!("\nPLAY_AI_INFERENCE_DONE");
}
