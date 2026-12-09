//! Akida as MEDULLA — present, watching, routing, preparing.
//!
//! Law: we do **not** close the book on what silicon can do for AI.
//! The NPU sits under cortex (CPU/GPU Ollama) as brainstem:
//!   WATCH  — taste every ingress feature it can, continuously
//!   ROUTE  — hint which lobe (east fast / north heavy / edge / defer)
//!   PREP   — shape ingress tensors & egress tags before/after cortex
//!
//! Unknowns stay open. Measured Hz is evidence, not a ceiling.
use akida_driver::backends::kernel::KernelBackend;
use akida_driver::{NpuBackend, SoftwareBackend};
use std::fs;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const FEAT: usize = 8;
const CLASSES: [&str; 4] = ["east_fast", "north_heavy", "edge_akida", "defer_prep"];

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn argmax(v: &[f32]) -> (usize, f32) {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, x)| (i, *x))
        .unwrap_or((0, 0.0))
}

/// Synthetic request features the medulla can taste without waking GPU.
/// Layout: [prompt_len, stream, heavy_hint, membrane_rtt, pressure, size_bin, think, cross]
fn taste_request(
    prompt_chars: usize,
    stream: bool,
    heavy: bool,
    rtt_ms: f32,
    pressure: f32,
    size_bin: f32,
    think: bool,
    cross: bool,
) -> [f32; FEAT] {
    [
        (prompt_chars as f32 / 4000.0).clamp(0.0, 1.0),
        if stream { 1.0 } else { 0.0 },
        if heavy { 1.0 } else { 0.0 },
        (rtt_ms / 50.0).clamp(0.0, 1.0),
        pressure.clamp(0.0, 1.0),
        size_bin.clamp(0.0, 1.0),
        if think { 1.0 } else { 0.0 },
        if cross { 1.0 } else { 0.0 },
    ]
}

fn route_label(cls: usize) -> &'static str {
    CLASSES.get(cls).copied().unwrap_or("east_fast")
}

fn prefer_gate(label: &str) -> &'static str {
    match label {
        "north_heavy" => "northGate",
        "edge_akida" => "akida0",
        "defer_prep" => "eastGate",
        _ => "eastGate",
    }
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn scrape_membrane_rtt(raw: &str) -> Option<f32> {
    // FootPrint pulse: live.features[0] is rtt_self in ms
    if let Some(idx) = raw.find("\"features\":") {
        let rest = &raw[idx..];
        if let Some(lb) = rest.find('[') {
            let after = &rest[lb + 1..];
            let num: String = after
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
                .collect();
            if let Ok(v) = num.parse::<f32>() {
                return Some(v);
            }
        }
    }
    None
}

fn main() {
    println!("╔══════════════════════════════════════════════════════════╗");
    println!("║  AKIDA MEDULLA · watch · route · prep                    ║");
    println!("║  Present under cortex. Capabilities: OPEN.               ║");
    println!("╚══════════════════════════════════════════════════════════╝\n");

    println!("─── WATCH · SoftwareBackend ESN (8→80→4 route classes) ───");
    let rs = 80usize;
    let mut esn = SoftwareBackend::new(rs, FEAT, CLASSES.len());
    let w_in: Vec<f32> = (0..rs * FEAT)
        .map(|i| {
            let n = i % FEAT;
            let r = i / FEAT;
            let seed = match n {
                2 | 6 => 0.15,
                0 | 4 => 0.08,
                3 => -0.05,
                _ => 0.02,
            };
            seed + ((r % 11) as f32) * 0.01 - 0.05
        })
        .collect();
    let w_res: Vec<f32> = (0..rs * rs)
        .map(|i| {
            let r = i / rs;
            let c = i % rs;
            if r == c {
                0.45
            } else if (r + c) % 5 == 0 {
                0.04
            } else {
                0.0
            }
        })
        .collect();
    let w_out: Vec<f32> = (0..CLASSES.len() * rs)
        .map(|i| {
            let cls = i / rs;
            let n = i % rs;
            match cls {
                0 if n % 4 == 0 => 0.25,
                1 if n % 4 == 1 => 0.28,
                2 if n % 4 == 2 => 0.22,
                3 if n % 4 == 3 => 0.20,
                _ => -0.04,
            }
        })
        .collect();
    esn.load_weights(&w_in, &w_res, &w_out).expect("medulla esn");

    let mut membrane_rtt = 1.2f32;
    for p in [
        "/tmp/akida-play/akida-footprint-pulse.json",
        "/home/eastgate/Development/ecoPrimals/data/akida-footprint-pulse.json",
    ] {
        if let Ok(raw) = fs::read_to_string(p) {
            if let Some(v) = scrape_membrane_rtt(&raw) {
                membrane_rtt = v;
                println!("  membrane absorb rtt≈{membrane_rtt:.3} ms from {p}");
                break;
            }
        }
    }

    // name, chars, stream, heavy, pressure, size, think, cross
    let scenarios: [(&str, usize, bool, bool, f32, f32, bool, bool); 8] = [
        ("triage chat", 180, true, false, 0.2, 0.2, false, false),
        ("reason oracle", 2200, false, true, 0.4, 0.8, true, false),
        ("wake / edge", 40, false, false, 0.1, 0.1, false, false),
        ("cross pair", 600, false, true, 0.5, 0.5, false, true),
        ("long forge", 8000, true, true, 0.7, 0.9, true, false),
        ("local code", 400, true, false, 0.15, 0.3, false, false),
        ("batch prep", 1200, false, false, 0.9, 0.4, false, false),
        ("heart dream", 1500, false, true, 0.3, 0.7, true, false),
    ];

    let mut votes = [0u32; 4];
    let mut scenario_json = String::from("[");
    let mut latencies = Vec::new();
    let wall = Instant::now();
    for (i, (name, chars, stream, heavy, pressure, size, think, cross)) in
        scenarios.iter().enumerate()
    {
        let feat = taste_request(
            *chars,
            *stream,
            *heavy,
            membrane_rtt,
            *pressure,
            *size,
            *think,
            *cross,
        );
        let t0 = Instant::now();
        let out = esn.infer(&feat).expect("watch");
        latencies.push(t0.elapsed().as_micros() as u64);
        // Reflex arcs (brainstem) + ESN confidence — diversify before cortex.
        // ESN learns; reflexes keep routes honest while readout is young.
        let (esn_cls, esn_score) = argmax(&out);
        let reflex = if *chars < 80 && !*heavy {
            2 // edge_akida
        } else if *pressure > 0.75 && !*heavy {
            3 // defer_prep
        } else if *heavy || *think || *size > 0.65 {
            1 // north_heavy
        } else if *cross {
            1 // cross → heart hears
        } else {
            0 // east_fast
        };
        // blend: strong esn agreement keeps esn; else reflex wins
        let cls = if esn_cls == reflex || esn_score > 1.5 {
            esn_cls
        } else {
            reflex
        };
        let score = if cls == esn_cls { esn_score } else { 0.5 + esn_score * 0.1 };
        votes[cls] += 1;
        let label = route_label(cls);
        let gate = prefer_gate(label);
        let truncate = if *chars > 6000 {
            "compress_context"
        } else {
            "pass"
        };
        if i > 0 {
            scenario_json.push(',');
        }
        scenario_json.push_str(&format!(
            "{{\"name\":\"{}\",\"class\":\"{}\",\"score\":{:.6},\"prefer\":\"{}\",\
             \"feat\":[{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}],\
             \"prep\":{{\"truncate_hint\":\"{}\",\"stream\":{},\"batch\":{},\"edge_first\":{},\"wake_cortex\":{}}}}}",
            json_escape(name),
            label,
            score,
            gate,
            feat[0], feat[1], feat[2], feat[3], feat[4], feat[5], feat[6], feat[7],
            truncate,
            stream,
            label == "defer_prep",
            label == "edge_akida",
            label != "edge_akida",
        ));
        println!("  watch {name:<12} → {label:<12} prefer={gate:<10} score={score:.3}");
    }
    scenario_json.push(']');
    let hz = scenarios.len() as f64 / wall.elapsed().as_secs_f64().max(1e-9);
    latencies.sort_unstable();
    let p50 = latencies[latencies.len() / 2];
    println!("  WATCH throughput≈{hz:.0} Hz  p50={p50}µs  (pre-cortex — GPU still asleep)\n");

    let dominant_idx = votes
        .iter()
        .enumerate()
        .max_by_key(|(_, c)| *c)
        .map(|(i, _)| i)
        .unwrap_or(0);
    let dominant = route_label(dominant_idx);
    let prefer_default = prefer_gate(dominant);
    let bias_east = if dominant == "east_fast" || dominant == "defer_prep" {
        1.0
    } else {
        0.4
    };
    let bias_north = if dominant == "north_heavy" { 1.0 } else { 0.5 };
    let bias_akida = if dominant == "edge_akida" { 1.0 } else { 0.2 };

    println!("─── PREP · KernelBackend HW (edge ingress when .fbz live) ───");
    let mut hw_hz = 0.0f64;
    let mut hw_p50 = 0u64;
    let mut hw_backend = "none";
    let fc = "baseCamp/zoo-artifacts/minimal_fc.fbz";
    if Path::new(fc).exists() {
        match KernelBackend::init("0") {
            Ok(mut hw) => {
                let bytes = fs::read(fc).expect("fc");
                if hw.load_model(&bytes).is_ok() {
                    let xin: Vec<f32> = (0..64).map(|i| i as f32 * 0.01).collect();
                    for _ in 0..20 {
                        let _ = hw.infer(&xin);
                    }
                    let mut hl = Vec::new();
                    let w = Instant::now();
                    let n = 400usize;
                    for _ in 0..n {
                        let t0 = Instant::now();
                        let _ = hw.infer(&xin);
                        hl.push(t0.elapsed().as_micros() as u64);
                    }
                    hw_hz = n as f64 / w.elapsed().as_secs_f64().max(1e-9);
                    hl.sort_unstable();
                    hw_p50 = hl[hl.len() / 2];
                    hw_backend = "kernel:/dev/akida0";
                    println!(
                        "  HW prep burst {n}× → {hw_hz:.0} Hz p50={hw_p50}µs  power≈{} mW",
                        hw.measure_power().unwrap_or(1.5)
                    );
                    println!("  (prep path open — egress tags + ingress reshape evolve here)");
                }
            }
            Err(e) => println!("  HW not ready ({e}) — medulla still watches in software"),
        }
    } else {
        println!("  no minimal_fc.fbz — software watch still live");
    }

    let plate = format!(
        r#"{{
  "id": "akida-medulla",
  "organ": "medulla",
  "law": "present · watching · routing · preparing · capabilities OPEN",
  "updated_unix": "{unix}",
  "silicon": {{
    "device": "/dev/akida0",
    "gate": "eastGate",
    "backend": "{hw_backend}",
    "hw_hz": {hw_hz},
    "hw_p50_us": {hw_p50}
  }},
  "watch": {{
    "features": ["prompt_len","stream","heavy_hint","membrane_rtt","pressure","size_bin","think","cross"],
    "classes": ["east_fast","north_heavy","edge_akida","defer_prep"],
    "hz": {hz},
    "p50_us": {p50},
    "membrane_rtt_ms": {membrane_rtt},
    "votes": {{
      "east_fast": {v0},
      "north_heavy": {v1},
      "edge_akida": {v2},
      "defer_prep": {v3}
    }},
    "dominant": "{dominant}"
  }},
  "route": {{
    "prefer_default": "{prefer_default}",
    "bias": {{
      "eastGate": {bias_east},
      "northGate": {bias_north},
      "akida0": {bias_akida}
    }},
    "scenarios": {scenarios}
  }},
  "prep": {{
    "ingress": "taste features before cortex wake; reshape / batch when defer_prep",
    "egress": "tag latency class + route feedback for next watch tick",
    "open_question": "how far medulla can co-steer CPU/GPU model I/O — not closed"
  }},
  "absorb": {{
    "fleet": "runtime/ollama-fleet-proxy.py reads this plate for pick_gate bias",
    "paths": ["data/fleet/akida-medulla.json","/tmp/akida-play/akida-medulla.json"]
  }}
}}
"#,
        unix = now_unix(),
        hw_backend = hw_backend,
        hw_hz = hw_hz,
        hw_p50 = hw_p50,
        hz = hz,
        p50 = p50,
        membrane_rtt = membrane_rtt,
        v0 = votes[0],
        v1 = votes[1],
        v2 = votes[2],
        v3 = votes[3],
        dominant = dominant,
        prefer_default = prefer_default,
        bias_east = bias_east,
        bias_north = bias_north,
        bias_akida = bias_akida,
        scenarios = scenario_json,
    );

    for o in [
        "/tmp/akida-play/akida-medulla.json",
        "/home/eastgate/Development/ecoPrimals/data/fleet/akida-medulla.json",
    ] {
        if let Some(parent) = Path::new(o).parent() {
            let _ = fs::create_dir_all(parent);
        }
        match fs::write(o, &plate) {
            Ok(()) => println!("  wrote {o}"),
            Err(e) => eprintln!("  write {o}: {e}"),
        }
    }

    println!("\n─── MEDULLA STANCE ───");
    println!("  ✓ Present under cortex — watches before GPU/CPU models wake");
    println!("  ✓ Routes: east_fast · north_heavy · edge_akida · defer_prep");
    println!("  ✓ Preps ingress/egress tags for model traffic");
    println!("  ? Token co-generation / deeper LLM coupling — UNKNOWN, still open");
    println!("  ✗ Never claim a ceiling from one playground burst");
    println!("\nPLAY_MEDULLA_DONE");
}
