//! Live play: SoftwareBackend + VFIO open + load .fbz bytes.
use akida_driver::{DeviceManager, NpuBackend, SoftwareBackend, VfioBackend};
use std::fs;
use std::time::Instant;

fn main() {
    println!("=== play_infer ===");
    let mgr = DeviceManager::discover().expect("discover");
    println!("devices={}", mgr.devices().len());
    for (i, d) in mgr.devices().iter().enumerate() {
        println!(
            "[{i}] path={:?} pcie={} chip={:?} nps={} mem_mb={}",
            d.path,
            d.pcie_address,
            d.capabilities.chip_version,
            d.capabilities.npu_count,
            d.capabilities.memory_mb
        );
    }

    // SW path: 64-res, 8-in, 4-out — load flat weights then infer
    let rs = 64usize;
    let is = 8usize;
    let os = 4usize;
    let mut sw = SoftwareBackend::new(rs, is, os);
    let w_in: Vec<f32> = (0..rs * is).map(|i| ((i % 17) as f32) * 0.01).collect();
    let w_res: Vec<f32> = (0..rs * rs).map(|i| ((i % 13) as f32) * 0.001).collect();
    let w_out: Vec<f32> = (0..os * rs).map(|i| ((i % 11) as f32) * 0.01).collect();
    sw.load_weights(&w_in, &w_res, &w_out).expect("load_weights");
    let xin: Vec<f32> = (0..is).map(|i| i as f32 * 0.05).collect();
    let t0 = Instant::now();
    let out = sw.infer(&xin).expect("sw infer");
    println!(
        "SW infer ok len={} dt={:?} first={:?}",
        out.len(),
        t0.elapsed(),
        out.first()
    );

    let bdf = mgr
        .devices()
        .first()
        .map(|d| d.pcie_address.clone())
        .unwrap_or_else(|| "0000:07:00.0".into());

    match VfioBackend::init(&bdf) {
        Ok(mut hw) => {
            println!("VFIO open OK backend={:?}", hw.backend_type());
            let candidates = [
                "/tmp/akida-play/smoke.fbz",
                "baseCamp/zoo-artifacts/minimal_fc_smoke.fbz",
                "baseCamp/zoo-artifacts/ds_cnn_kws.fbz",
            ];
            for c in candidates {
                if let Ok(bytes) = fs::read(c) {
                    println!("try load_model {} ({} bytes)", c, bytes.len());
                    match hw.load_model(&bytes) {
                        Ok(h) => {
                            println!("  load_model OK handle={h:?}");
                            let t1 = Instant::now();
                            match hw.infer(&xin) {
                                Ok(o) => println!(
                                    "  HW infer ok len={} dt={:?} first={:?}",
                                    o.len(),
                                    t1.elapsed(),
                                    o.first()
                                ),
                                Err(e) => println!("  HW infer err: {e}"),
                            }
                        }
                        Err(e) => println!("  load_model err: {e}"),
                    }
                    break;
                } else {
                    println!("skip missing {c}");
                }
            }
        }
        Err(e) => println!("VFIO init err: {e}"),
    }
    println!("PLAY_INFER_DONE");
}
