//! Load real DS-CNN KWS .fbz via KernelBackend and run infer.
use akida_driver::backends::kernel::KernelBackend;
use akida_driver::NpuBackend;
use std::fs;
use std::time::Instant;

fn main() {
    println!("=== play_dscnn ===");
    let path = "baseCamp/zoo-artifacts/ds_cnn_kws.fbz";
    let bytes = fs::read(path).expect("ds_cnn");
    println!("model {path} bytes={}", bytes.len());

    let mut hw = KernelBackend::init("0").expect("kernel");
    println!("backend={:?}", hw.backend_type());
    let t0 = Instant::now();
    let handle = hw.load_model(&bytes).expect("load");
    println!("load OK handle={handle:?} dt={:?}", t0.elapsed());

    // KWS-ish input: try several lengths
    for n in [8usize, 64, 256, 490, 1024, 4096] {
        let xin: Vec<f32> = (0..n).map(|i| ((i % 17) as f32) * 0.01).collect();
        let t1 = Instant::now();
        match hw.infer(&xin) {
            Ok(o) => println!(
                "infer in={n} -> out={} dt={:?} first={:?} last={:?}",
                o.len(),
                t1.elapsed(),
                o.first(),
                o.last()
            ),
            Err(e) => println!("infer in={n} err: {e}"),
        }
    }
    println!("PLAY_DSCNN_DONE");
}
