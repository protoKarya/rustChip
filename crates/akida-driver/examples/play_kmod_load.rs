//! Play via kernel /dev/akida*: ModelLoader + KernelBackend.
use akida_driver::backends::kernel::KernelBackend;
use akida_driver::{DeviceManager, LoadConfig, ModelLoader, ModelProgram, NpuBackend};
use std::fs;
use std::time::Instant;

fn main() {
    println!("=== play_kmod_load ===");
    let mgr = DeviceManager::discover().expect("discover");
    println!("devices={}", mgr.devices().len());
    for (i, d) in mgr.devices().iter().enumerate() {
        println!(
            "[{i}] path={:?} pcie={} chip={:?} nps={}",
            d.path, d.pcie_address, d.capabilities.chip_version, d.capabilities.npu_count
        );
    }

    let mut dev = mgr.open_first().expect("open");
    println!("opened {:?}", dev.path());

    let path = [
        "/tmp/akida-play/smoke.fbz",
        "baseCamp/zoo-artifacts/minimal_fc.fbz",
        "baseCamp/zoo-artifacts/ds_cnn_kws.fbz",
    ]
    .into_iter()
    .find(|p| fs::metadata(p).is_ok())
    .expect("need an fbz");
    let bytes = fs::read(path).expect("read fbz");
    println!("candidate {path} ({} bytes)", bytes.len());

    let program = ModelProgram::new(bytes.clone());
    let loader = ModelLoader::new(LoadConfig {
        device_index: 0,
        chunk_size: 4096,
        validate: true,
        timeout_ms: 30_000,
    });
    let t0 = Instant::now();
    match loader.load(&program, &mut dev) {
        Ok(m) => println!(
            "ModelLoader OK bytes={} chunks={} dt={:?} thr={:.2} MB/s",
            m.bytes_transferred, m.chunks_transferred, t0.elapsed(), m.throughput_mbps
        ),
        Err(e) => println!("ModelLoader err: {e}"),
    }
    drop(dev);

    // KernelBackend path
    match KernelBackend::init("0") {
        Ok(mut hw) => {
            println!("KernelBackend OK {:?}", hw.backend_type());
            let t1 = Instant::now();
            match hw.load_model(&bytes) {
                Ok(h) => {
                    println!("load_model OK handle={h:?} dt={:?}", t1.elapsed());
                    let xin: Vec<f32> = (0..8).map(|i| i as f32 * 0.05).collect();
                    let t2 = Instant::now();
                    match hw.infer(&xin) {
                        Ok(o) => println!(
                            "infer OK len={} dt={:?} first={:?}",
                            o.len(),
                            t2.elapsed(),
                            o.first()
                        ),
                        Err(e) => println!("infer err: {e}"),
                    }
                }
                Err(e) => println!("load_model err: {e}"),
            }
        }
        Err(e) => println!("KernelBackend init err: {e}"),
    }
    println!("PLAY_KMOD_LOAD_DONE");
}
