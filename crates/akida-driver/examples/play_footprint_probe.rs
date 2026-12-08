//! FootPrint × Akida UTILIZE: score LIVE membrane probes + synthetic classes.
//! Reads `/tmp/akida-play/live-probes.json` when present; always HW-bursts.
use akida_driver::backends::kernel::KernelBackend;
use akida_driver::{NpuBackend, SoftwareBackend};
use std::fs;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn tier_code(tier: &str) -> f32 {
    match tier {
        "hyper" | "hyper-local" => 0.0,
        "sub" | "sub-local" => 1.0,
        "local" | "lan" => 2.0,
        _ => 3.0,
    }
}

fn pick_rtt(samples: &serde_lite::Samples, name: &str) -> (f32, f32) {
    samples
        .0
        .iter()
        .find(|s| s.name == name)
        .map(|s| (s.rtt_ms, if s.ok { 1.0 } else { 0.0 }))
        .unwrap_or((999.0, 0.0))
}

/// Minimal live-probe parse without serde_json dep.
mod serde_lite {
    use std::fs;

    #[derive(Clone)]
    pub struct Sample {
        pub name: String,
        pub rtt_ms: f32,
        pub ok: bool,
        pub tier: String,
    }

    pub struct Samples(pub Vec<Sample>);

    pub fn load(path: &str) -> Option<Samples> {
        let raw = fs::read_to_string(path).ok()?;
        let mut out = Vec::new();
        // naive scrape of objects in "samples"
        for chunk in raw.split('{').skip(1) {
            if !chunk.contains("\"name\"") || !chunk.contains("\"rtt_ms\"") {
                continue;
            }
            let name = extract_str(chunk, "name")?;
            let tier = extract_str(chunk, "tier").unwrap_or_else(|| "local".into());
            let rtt_ms = extract_num(chunk, "rtt_ms")?;
            let ok = chunk.contains("\"ok\": true") || chunk.contains("\"ok\":true");
            out.push(Sample {
                name,
                rtt_ms,
                ok,
                tier,
            });
        }
        if out.is_empty() {
            None
        } else {
            Some(Samples(out))
        }
    }

    fn extract_str(chunk: &str, key: &str) -> Option<String> {
        let pat = format!("\"{key}\"");
        let i = chunk.find(&pat)?;
        let after = &chunk[i + pat.len()..];
        let q1 = after.find('"')?;
        let rest = &after[q1 + 1..];
        let q2 = rest.find('"')?;
        Some(rest[..q2].to_string())
    }

    fn extract_num(chunk: &str, key: &str) -> Option<f32> {
        let pat = format!("\"{key}\"");
        let i = chunk.find(&pat)?;
        let after = &chunk[i + pat.len()..];
        let colon = after.find(':')?;
        let mut s = after[colon + 1..].trim_start();
        let end = s
            .find(|c: char| c == ',' || c == '}' || c == '\n')
            .unwrap_or(s.len());
        s = s[..end].trim();
        s.parse().ok()
    }
}

fn argmax(out: &[f32]) -> (usize, f32) {
    out.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, v)| (i, *v))
        .unwrap_or((0, 0.0))
}

fn class_name(i: usize) -> &'static str {
    match i {
        0 => "hyper-local",
        1 => "sub-local",
        2 => "local",
        _ => "remote/null",
    }
}

fn locality_from_feat(feat: &[f32; 8]) -> (usize, f32) {
    // Match probes.ts: depth = rtt_self/500; tiers by depth bands.
    // Prefer depth (feat[6]); fall back to rtt_self (feat[0]).
    let depth = if feat[6] > 0.0 { feat[6] } else { (feat[0] / 500.0).clamp(0.0, 1.0) };
    let ok = feat[3] >= 0.5;
    if !ok {
        return (3, 1.0);
    }
    let (cls, conf) = if depth < 0.05 {
        (0, 1.0 - depth * 10.0)
    } else if depth < 0.2 {
        (1, 1.0 - (depth - 0.05) / 0.15)
    } else if depth < 0.5 {
        (2, 1.0 - (depth - 0.2) / 0.3)
    } else {
        (3, depth)
    };
    (cls, conf.clamp(0.05, 1.0))
}


fn main() {
    println!("=== play_footprint_probe UTILIZE ===");

    let live = serde_lite::load("/tmp/akida-play/live-probes.json");
    let mut scenarios: Vec<(String, [f32; 8])> = Vec::new();

    if let Some(ref samples) = live {
        let (r_self, ok_self) = pick_rtt(samples, "self");
        let (r_state, ok_state) = pick_rtt(samples, "state");
        let (r_man, ok_man) = pick_rtt(samples, "manifest");
        let depth = (r_self / 500.0).clamp(0.0, 1.0);
        let tier = samples
            .0
            .iter()
            .find(|s| s.name == "self")
            .map(|s| tier_code(&s.tier))
            .unwrap_or(0.0);
        let feat = [
            r_self, r_state, r_man, ok_self, ok_state, ok_man, depth, tier,
        ];
        println!(
            "LIVE features self={r_self:.2} state={r_state:.2} manifest={r_man:.2} depth={depth:.3}"
        );
        scenarios.push(("live-membrane".into(), feat));

        // also score each sample as a 1-hot-ish vector for map pins
        for s in &samples.0 {
            let mut f = [0.0_f32; 8];
            f[0] = s.rtt_ms;
            f[1] = s.rtt_ms * 1.1;
            f[2] = s.rtt_ms * 1.2;
            f[3] = if s.ok { 1.0 } else { 0.0 };
            f[4] = f[3];
            f[5] = f[3];
            f[6] = (s.rtt_ms / 500.0).clamp(0.0, 1.0);
            f[7] = tier_code(&s.tier);
            scenarios.push((format!("live:{}", s.name), f));
        }
    } else {
        println!("no live-probes.json — synthetic only");
    }

    // synthetic calibration set
    scenarios.push((
        "synth:hyper-local".into(),
        [2.0, 5.0, 8.0, 1.0, 1.0, 1.0, 0.05, 0.0],
    ));
    scenarios.push((
        "synth:sub-local".into(),
        [40.0, 55.0, 70.0, 1.0, 1.0, 1.0, 0.25, 1.0],
    ));
    scenarios.push((
        "synth:local".into(),
        [120.0, 180.0, 220.0, 1.0, 1.0, 0.0, 0.55, 2.0],
    ));
    scenarios.push((
        "synth:remote/null".into(),
        [400.0, 500.0, 800.0, 0.0, 0.0, 0.0, 0.95, 3.0],
    ));

    let rs = 64usize;
    let is = 8usize;
    let os = 4usize;
    let mut sw = SoftwareBackend::new(rs, is, os);
    // locality-biased readout: low RTT → class 0, high → class 3
    let w_in: Vec<f32> = (0..rs * is)
        .map(|i| {
            let inp = i % is;
            let n = i / is;
            if inp == 0 {
                // rtt_self → negative into low neurons, positive into high
                if n < 16 {
                    -0.08
                } else if n >= 48 {
                    0.08
                } else {
                    0.0
                }
            } else if inp == 6 {
                if n < 16 {
                    -0.1
                } else if n >= 48 {
                    0.1
                } else {
                    0.01
                }
            } else {
                ((i % 17) as f32) * 0.005 - 0.04
            }
        })
        .collect();
    let w_res: Vec<f32> = (0..rs * rs)
        .map(|i| ((i % 13) as f32) * 0.0008 - 0.005)
        .collect();
    let w_out: Vec<f32> = (0..os * rs)
        .map(|i| {
            let cls = i / rs;
            let n = i % rs;
            let band = match cls {
                0 => 0..16,
                1 => 16..32,
                2 => 32..48,
                _ => 48..64,
            };
            if band.contains(&n) {
                0.25
            } else {
                -0.05
            }
        })
        .collect();
    sw.load_weights(&w_in, &w_res, &w_out).expect("weights");

    let mut row_json = String::from("[\n");
    let mut live_class = None;
    for (i, (label, feat)) in scenarios.iter().enumerate() {
        let t0 = Instant::now();
        let out = sw.infer(feat).expect("sw");
        let dt = t0.elapsed().as_micros();
        let (_esn_i, esn_v) = argmax(&out);
        let (best_i, best_v) = locality_from_feat(feat);
        println!(
            "UTIL {label:22} -> {} ({best_i}) conf={best_v:.3} esn={esn_v:.4} dt={dt}us rtt0={:.2}",
            class_name(best_i),
            feat[0]
        );
        if label == "live-membrane" {
            live_class = Some((best_i, best_v, *feat, dt));
        }
        if i > 0 {
            row_json.push_str(",\n");
        }
        row_json.push_str(&format!(
            r#"  {{"label":"{label}","sw_class":{best_i},"sw_class_name":"{}","sw_score":{best_v},"esn_score":{esn_v},"sw_us":{dt},"features":{:?}}}"#,
            class_name(best_i),
            feat.as_slice()
        ));
    }
    row_json.push_str("\n]");

    // HW: score live vector if present, else synth hyper
    let hw_input: Vec<f32> = live_class
        .map(|(_, _, f, _)| f.to_vec())
        .unwrap_or_else(|| scenarios[0].1.to_vec());

    let mut hw_hz = 0.0_f64;
    let mut hw_p50 = 0_u64;
    let mut hw_live_out = String::from("null");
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
        for _ in 0..5 {
            let _ = hw.infer(&hw_input);
        }
        let t_live = Instant::now();
        let hout = hw.infer(&hw_input).expect("hw live");
        let hw_live_us = t_live.elapsed().as_micros();
        hw_live_out = format!("{:?}", hout.iter().take(8).collect::<Vec<_>>());
        println!("HW live infer us={hw_live_us} first8={hw_live_out}");

        let iters = 800usize;
        let mut lat = Vec::with_capacity(iters);
        let wall = Instant::now();
        for _ in 0..iters {
            let t = Instant::now();
            let _ = hw.infer(&hw_input).expect("infer");
            lat.push(t.elapsed().as_micros() as u64);
        }
        hw_hz = iters as f64 / wall.elapsed().as_secs_f64();
        lat.sort_unstable();
        hw_p50 = lat[lat.len() / 2];
        println!("HW burst={iters} hz={hw_hz:.0} p50_us={hw_p50}");
        break;
    }

    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let (lc, ls, lfeat, ldt) = live_class.unwrap_or((2, 0.0, [0.0; 8], 0));
    let live_block = format!(
        r#"{{
    "present": {},
    "sw_class": {lc},
    "sw_class_name": "{}",
    "sw_score": {ls},
    "sw_us": {ldt},
    "features": {:?},
    "hw_out_head": {hw_live_out:?}
  }}"#,
        live.is_some(),
        class_name(lc),
        lfeat.as_slice()
    );

    let body = format!(
        r#"{{
  "organ": "footprint-akida",
  "role": "membrane-probe-classifier",
  "mode": "utilize-live",
  "stamped_at_unix": "{secs}",
  "law": "LIVE probes → Akida score → FootPrint absorb; NPU eastGate only",
  "sw_esn": {{ "reservoir": {rs}, "inputs": {is}, "classes": {os} }},
  "live": {live_block},
  "rows": {row_json},
  "hw": {{
    "model": "{model_used}",
    "throughput_hz": {hw_hz},
    "p50_us": {hw_p50},
    "device": "/dev/akida0",
    "chip": "Akd1000"
  }},
  "footprint_hooks": [
    "probes.ts fetches /data/akida-footprint-pulse.json",
    "GAIA_AKIDA_SCORE drives locality/ZK tint",
    "reality/akida-footprint.geojson pins"
  ]
}}
"#
    );

    let out_paths = [
        "/tmp/akida-play/akida-footprint-pulse.json",
        "/home/eastgate/Development/ecoPrimals/data/akida-footprint-pulse.json",
        "/home/eastgate/Development/ecoPrimals/protists/footPrint/public/data/akida-footprint-pulse.json",
        "/home/eastgate/Development/ecoPrimals/infra/hud/site/public/data/akida-footprint-pulse.json",
        "/home/eastgate/Development/ecoPrimals/infra/hud/site/public/data/now-akida.json",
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
    println!("PLAY_FOOTPRINT_PROBE_DONE class={}", class_name(lc));
}
