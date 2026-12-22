//! One DS-CNN KWS frame through the rebuilt kernel host.
//! The mesh clock is read from outside, by the forward_loop hook.

use akida_driver::backends::kernel::KernelBackend;
use akida_driver::NpuBackend;
use std::fs;

fn main() {
    let path = "/opt/Gaia/data/akida/ds-cnn-kws-v1.fbz";
    let bytes = fs::read(path).expect("read kws");
    let mut hw = KernelBackend::init("0").expect("kernel device");
    hw.load_model(&bytes).expect("map kws");
    let frame = vec![0.0f32; 49 * 10];
    let out = hw.infer(&frame).expect("infer");
    let clk = hw.last_inference_clk().unwrap_or(0);
    println!(
        "PROVE out={} bytes={} inference_clk={} silicon_ms={:.6}",
        out.len(),
        bytes.len(),
        clk,
        clk as f64 / 300_000.0
    );
}
