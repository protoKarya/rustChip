//! KernelBackend timing for eastGate December graphs after FBZ map.
use akida_driver::{select_backend, BackendSelection, BackendType, NpuBackend};
use std::fs;
use std::time::Instant;

const MODELS: &[(&str, &str, usize, usize, usize)] = &[
    ("kws", "/opt/Gaia/data/akida/ds-cnn-kws-v1.fbz", 49 * 10, 50, 33),
    ("mnist", "/opt/Gaia/data/akida/gxnor-mnist-v1.fbz", 28 * 28, 50, 10),
    (
        "mobilenet",
        "/opt/Gaia/data/akida/mobilenet-imagenet-a025-v1.fbz",
        224 * 224 * 3,
        16,
        1000,
    ),
    (
        "plant",
        "/opt/Gaia/data/akida/akidanet-plantvillage-v1.fbz",
        224 * 224 * 3,
        16,
        38,
    ),
];

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs[xs.len() / 2]
}

fn sample(
    hw: &mut dyn NpuBackend,
    input: &[f32],
    n: usize,
    warmup: usize,
    batch: usize,
) -> (f64, f64, f64, usize, u64) {
    for _ in 0..warmup {
        hw.infer(input).expect("warmup infer");
    }
    let mut walls = Vec::with_capacity(n);
    let t0 = Instant::now();
    let mut last_len = 0usize;
    for _ in 0..n {
        let t1 = Instant::now();
        let out = hw.infer(input).expect("infer");
        last_len = out.len();
        walls.push(t1.elapsed().as_secs_f64() * 1000.0);
    }
    let dt = t0.elapsed().as_secs_f64();
    let wall_batch = dt / n as f64 * 1000.0;
    let clk = hw.last_inference_clk().unwrap_or(0);
    (
        wall_batch,
        wall_batch / batch as f64,
        median(walls),
        last_len,
        clk,
    )
}

fn ones_differ(hw: &mut dyn NpuBackend, elems: usize, ones_value: f32) -> bool {
    let zeros = vec![0.0f32; elems];
    let ones = vec![ones_value; elems];
    let z = hw.infer(&zeros).expect("zeros infer");
    let o = hw.infer(&ones).expect("ones infer");
    z != o
}

fn main() {
    let mut hw = select_backend(BackendSelection::Kernel, "/dev/akida0")
        .unwrap_or_else(|e| panic!("Kernel backend failed: {e}"));
    let bt = hw.backend_type();
    if bt != BackendType::Kernel || !bt.is_hardware() {
        panic!("backend is not Kernel hardware: {bt:?}");
    }
    println!("backend={bt}");

    let mut json = String::from("{\n");
    json.push_str("  \"backend_selection\": \"Kernel\",\n");
    json.push_str(&format!("  \"backend_type\": \"{bt}\",\n"));
    json.push_str("  \"device\": \"/dev/akida0\",\n");
    json.push_str("  \"silicon_available\": true,\n");
    json.push_str("  \"mapped\": true,\n");
    json.push_str("  \"rows\": [\n");

    let mut first = true;
    for (name, path, elems, n, classes) in MODELS {
        let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let t_load = Instant::now();
        let handle = hw
            .load_model(&bytes)
            .unwrap_or_else(|e| panic!("load {name}: {e}"));
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        println!(
            "loaded {name} handle={handle:?} bytes={} load_ms={load_ms:.3}",
            bytes.len()
        );

        // uint8 ones-frame. Value 1 matches zeros on MNIST/MobileNet/plant; 255 does not.
        let ones_val = 255.0;
        if !ones_differ(hw.as_mut(), *elems, ones_val) {
            panic!("{name}: ones-frame {ones_val} did not differ from zeros-frame");
        }
        println!("{name} ones_frame={ones_val} differs_from_zeros=yes");

        for batch in [1usize, 8] {
            let input = vec![0.0f32; elems * batch];
            let n_run = if batch == 1 { *n } else { (*n / 2).max(8) };
            let warm = if batch == 1 {
                if *elems > 10000 { 4 } else { 10 }
            } else {
                3
            };
            let (wall_batch, wall_cls, p50, out_len, clk) =
                sample(hw.as_mut(), &input, n_run, warm, batch);
            let silicon_batch = clk as f64 / 300_000.0;
            let silicon_cls = silicon_batch / batch as f64;
            let lag_cls = wall_cls - silicon_cls;
            let expect = classes * batch;
            if out_len != expect {
                panic!("{name} batch={batch} out_len={out_len} expected {expect}");
            }
            println!(
                "{name} batch={batch} wall_ms_cls={wall_cls:.4} inference_clk={clk} silicon_ms_batch={silicon_batch:.4} backend=Kernel out_len={out_len}"
            );
            if !first {
                json.push_str(",\n");
            }
            first = false;
            json.push_str(&format!(
                "    {{\"name\":\"{name}\",\"path\":\"rustchip-kernel\",\"backend\":\"Kernel\",\"backend_type\":\"{bt}\",\"hardware\":true,\"n\":{n_run},\"batch\":{batch},\"wall_ms_batch\":{wall_batch:.4},\"wall_ms_cls\":{wall_cls:.4},\"p50_ms_batch\":{p50:.4},\"silicon_available\":true,\"silicon_ms_batch\":{silicon_batch:.4},\"silicon_ms_cls\":{silicon_cls:.4},\"lag_ms_cls\":{lag_cls:.4},\"ondie_ms_cls\":{silicon_cls:.4},\"inference_clk\":{clk},\"silicon_note\":\"inference_clk is the AKD1000 buffer timer around one predict. Batch 1 matches one forward_loop. Larger batches are that outer sample\",\"input_encoding\":\"uint8 frames as f32 0..255, same shapes as December\",\"input_elems\":{},\"out_len\":{out_len},\"class_elems\":{classes},\"ones_frame\":{ones_val},\"ones_differ_from_zeros\":true,\"load_ms\":{load_ms:.3}}}",
                input.len()
            ));
        }
    }
    json.push_str("\n  ]\n}\n");
    fs::write("/tmp/eastgate-rustchip-path-2026-12-21.json", json).unwrap();
    println!("WROTE /tmp/eastgate-rustchip-path-2026-12-21.json");
}
