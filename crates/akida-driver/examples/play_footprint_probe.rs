//! FootPrint × Akida: classify membrane-probe feature vectors.
//! SW ESN scores locality; HW kernel microbursts the footprint classifier.
use akida_driver::backends::kernel::KernelBackend;
use akida_driver::{NpuBackend, SoftwareBackend};
use std::fs;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn main() {
    println!("=== play_footprint_probe ===");
    // Feature vector shaped like FootPrint membrane probes:
    // [rtt_self, rtt_state, rtt_manifest, ok_self, ok_state, ok_manifest, depth, tier_code]
    let probes: Vec<([f32; 8], &str)> = vec![
        ([2.0, 5.0, 8.0, 1.0, 1.0, 1.0, 0.05, 0.0], "hyper-local"),
        ([40.0, 55.0, 70.0, 1.0, 1.0, 1.0, 0.25, 1.0], "sub-local"),
        ([120.0, 180.0, 220.0, 1.0, 1.0, 0.0, 0.55, 2.0], "local"),
        ([400.0, 500.0, 800.0, 0.0, 0.0, 0.0, 0.95, 3.0], "remote/null"),
    ];

    let rs = 64usize;
    let is = 8usize;
    let os = 4usize;
    let mut sw = SoftwareBackend::new(rs, is, os);
    let w_in: Vec<f32> = (0..rs * is)
        .map(|i| ((i % 17) as f32) * 0.01 - 0.08)
        .collect();
    let w_res: Vec<f32> = (0..rs * rs)
        .map(|i| ((i % 13) as f32) * 0.001 - 0.006)
        .collect();
    let w_out: Vec<f32> = (0..os * rs)
        .map(|i| {
            let cls = i / rs;
            let n = i % rs;
            if n % 4 == cls {
                0.15
            } else {
                -0.02
            }
        })
        .collect();
    sw.load_weights(&w_in, &w_res, &w_out).expect("weights");

    let mut row_json = String::from("[\n");
    for (i, (feat, label)) in probes.iter().enumerate() {
        let t0 = Instant::now();
        let out = sw.infer(feat).expect("sw");
        let dt = t0.elapsed().as_micros();
        let (best_i, best_v) = out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        println!("SW {label:14} -> class={best_i} score={best_v:.4} dt={dt}us");
        if i > 0 {
            row_json.push_str(",\n");
        }
        row_json.push_str(&format!(
            r#"  {{"label":"{label}","sw_class":{best_i},"sw_score":{best_v},"sw_us":{dt},"features":{:?}}}"#,
            feat.as_slice()
        ));
    }
    row_json.push_str("\n]");

    let mut hw_hz = 0.0_f64;
    let mut hw_p50 = 0_u64;
    let mut model_used = String::from("none");
    for c in [
        "/tmp/akida-play/footprint_classifier.fbz",
        "baseCamp/zoo-artifacts/minimal_fc.fbz",
    ] {
        if !Path::new(c).exists() {
            continue;
        }
        model_used = c.to_string();
        let bytes = fs::read(c).expect("model");
        let mut hw = KernelBackend::init("0").expect("kernel");
        let _ = hw.load_model(&bytes).expect("load");
        let xin: Vec<f32> = probes[0].0.to_vec();
        for _ in 0..5 {
            let _ = hw.infer(&xin);
        }
        let iters = 400usize;
        let mut lat = Vec::with_capacity(iters);
        let wall = Instant::now();
        for _ in 0..iters {
            let t = Instant::now();
            let _ = hw.infer(&xin).expect("infer");
            lat.push(t.elapsed().as_micros() as u64);
        }
        hw_hz = iters as f64 / wall.elapsed().as_secs_f64();
        lat.sort_unstable();
        hw_p50 = lat[lat.len() / 2];
        println!("HW model={c} burst={iters} hz={hw_hz:.0} p50_us={hw_p50}");
        break;
    }

    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let body = format!(
        r#"{{
  "organ": "footprint-akida",
  "role": "membrane-probe-classifier",
  "stamped_at_unix": "{secs}",
  "law": "FootPrint probes → Akida score → globe locality/ZK anchors; NPU stays eastGate, FootPrint absorbs",
  "sw_esn": {{ "reservoir": {rs}, "inputs": {is}, "classes": {os} }},
  "rows": {row_json},
  "hw": {{
    "model": "{model_used}",
    "throughput_hz": {hw_hz},
    "p50_us": {hw_p50},
    "device": "/dev/akida0",
    "chip": "Akd1000"
  }},
  "footprint_hooks": [
    "probes.ts membrane RTT vectors → feature[8]",
    "paint-glass / paint-reach absorb scored anchors",
    "public/data/akida-footprint-pulse.json plate",
    "optional toadStool AkidaNpuDispatch /api later"
  ]
}}
"#
    );

    let out_paths = [
        "/tmp/akida-play/akida-footprint-pulse.json",
        "/home/eastgate/Development/ecoPrimals/data/akida-footprint-pulse.json",
        "/home/eastgate/Development/ecoPrimals/protists/footPrint/public/data/akida-footprint-pulse.json",
        "/home/eastgate/Development/ecoPrimals/infra/hud/site/public/data/akida-footprint-pulse.json",
    ];
    for p in out_paths {
        if let Some(parent) = Path::new(p).parent() {
            let _ = fs::create_dir_all(parent);
        }
        match fs::write(p, &body) {
            Ok(()) => println!("wrote {p}"),
            Err(e) => println!("skip {p}: {e}"),
        }
    }
    println!("PLAY_FOOTPRINT_PROBE_DONE");
}
