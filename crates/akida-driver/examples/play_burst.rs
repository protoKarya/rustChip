//! Timed inference burst on live AKD1000 (kernel backend).
use akida_driver::backends::kernel::KernelBackend;
use akida_driver::NpuBackend;
use std::fs;
use std::time::Instant;

fn main() {
    println!("=== play_burst ===");
    let model = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "baseCamp/zoo-artifacts/minimal_fc.fbz".into());
    let iters: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let bytes = fs::read(&model).expect("model");
    println!("model={model} bytes={} iters={iters}", bytes.len());

    let mut hw = KernelBackend::init("0").expect("kernel");
    let handle = hw.load_model(&bytes).expect("load");
    println!("loaded handle={handle:?} backend={:?}", hw.backend_type());

    let xin: Vec<f32> = (0..256).map(|i| ((i % 17) as f32) * 0.01).collect();
    // warmup
    for _ in 0..5 {
        let _ = hw.infer(&xin);
    }

    let mut lat_us: Vec<u64> = Vec::with_capacity(iters);
    let wall = Instant::now();
    for _ in 0..iters {
        let t = Instant::now();
        let out = hw.infer(&xin).expect("infer");
        lat_us.push(t.elapsed().as_micros() as u64);
        std::hint::black_box(out);
    }
    let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
    lat_us.sort_unstable();
    let sum: u64 = lat_us.iter().sum();
    let mean = sum as f64 / lat_us.len() as f64;
    let p50 = lat_us[lat_us.len() / 2];
    let p95 = lat_us[(lat_us.len() as f64 * 0.95) as usize];
    let p99 = lat_us[(lat_us.len() as f64 * 0.99) as usize];
    let hz = iters as f64 / (wall.elapsed().as_secs_f64());
    println!(
        "burst done wall={wall_ms:.2}ms throughput={hz:.0} Hz"
    );
    println!(
        "latency_us mean={mean:.1} p50={p50} p95={p95} p99={p99} min={} max={}",
        lat_us[0],
        lat_us[lat_us.len() - 1]
    );
    if let Ok(mw) = hw.measure_power() {
        println!("power_mw={mw}");
    }
    println!("PLAY_BURST_DONE");
}
