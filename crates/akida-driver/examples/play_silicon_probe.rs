//! Probe SILICON_SPEC / akida-chip confirmed offsets on live AKD1000.
use akida_driver::{DeviceManager, NpuBackend, VfioBackend};

fn main() {
    let mgr = DeviceManager::discover().expect("discover");
    let bdf = mgr.devices()[0].pcie_address.clone();
    let mut hw = VfioBackend::init(&bdf).expect("vfio");
    println!(
        "=== silicon_probe bar0={} nps={} mem={} ===",
        hw.bar0_size(),
        hw.capabilities().npu_count,
        hw.capabilities().memory_mb
    );

    // Spec-confirmed / chip-crate offsets
    let probes: &[(&str, usize)] = &[
        ("DEVICE_ID@0x0", 0x0000),
        ("STATUS@0x8", 0x0008),
        ("CONTROL@0x10", 0x0010),
        ("CONTROL_alt@0x1094", 0x1094),
        ("NP_COUNT@0x10C0", 0x10C0),
        ("NP_ENABLE0@0x1E0C", 0x1E0C),
        ("NP_ENABLE1@0x1E10", 0x1E10),
        ("NP_ENABLE2@0x1E14", 0x1E14),
        ("NP_ENABLE3@0x1E18", 0x1E18),
        ("NP_ENABLE4@0x1E1C", 0x1E1C),
        ("NP_ENABLE5@0x1E20", 0x1E20),
        ("SRAM_R0@0x1410", 0x1410),
        ("SRAM_R1@0x1418", 0x1418),
        ("SRAM_R2@0x141C", 0x141C),
        ("DMA_MESH@0x4010", 0x4010),
        ("MODEL_ADDR_LO@0x100", 0x0100),
        ("MODEL_SIZE@0x108", 0x0108),
        ("MODEL_LOAD@0x10C", 0x010C),
        ("NP_CONFIG0@0xE000", 0xE000),
        ("NP_CONFIG1@0xE100", 0xE100),
        ("hi@0x10000", 0x10000),
        ("hi@0x20000", 0x20000),
        ("hi@0x80000", 0x80000),
        ("hi@0x100000", 0x100000),
    ];

    for (name, off) in probes {
        if *off + 4 > hw.bar0_size() {
            println!("{name:24} OOB (bar0={})", hw.bar0_size());
            continue;
        }
        let v = hw.read_bar0_u32(*off);
        println!("{name:24} = {v:#010x} ({v})");
    }

    // Sweep NP_ENABLE-like region for non-zero / interesting
    println!("--- sweep 0x1000..0x2000 step 0x10 (nonzero only) ---");
    for off in (0x1000usize..0x2000).step_by(0x10) {
        let v = hw.read_bar0_u32(off);
        if v != 0 && v != 0x1010_0000 {
            // filter the repeating 0x10100xxx pointer-like pattern somewhat
            println!("  [{off:#06x}] {v:#010x}");
        }
    }

    println!("--- sweep 0x4000..0x4100 ---");
    for off in (0x4000usize..0x4100).step_by(4) {
        let v = hw.read_bar0_u32(off);
        if v != 0 {
            println!("  [{off:#06x}] {v:#010x}");
        }
    }

    println!("--- sweep 0xE000..0xE400 step 0x20 ---");
    for off in (0xE000usize..0xE400).step_by(0x20) {
        let v = hw.read_bar0_u32(off);
        println!("  [{off:#06x}] {v:#010x}");
    }

    // Try writing CONTROL enable at both candidate offsets, read back
    println!("--- CONTROL write probe (restore after) ---");
    for off in [0x10usize, 0x1094] {
        let before = hw.read_bar0_u32(off);
        hw.write_bar0_u32(off, 0x2); // ENABLE bit guess
        let after = hw.read_bar0_u32(off);
        println!("  CONTROL@{off:#x} before={before:#010x} after_write2={after:#010x}");
        hw.write_bar0_u32(off, before);
        let restored = hw.read_bar0_u32(off);
        println!("  restored={restored:#010x}");
    }

    // NP_COUNT write? no — just note. Map BAR2 and compare first dword to BAR0
    let _ = hw.map_bar1();
    let b0 = hw.read_bar0_u32(0);
    let s0 = hw.read_sram_u32(0).unwrap_or(0);
    println!("BAR0[0]={b0:#010x} BAR2[0]={s0:#010x} same={}", b0 == s0);

    // DMA alloc
    match hw.alloc_dma(4096) {
        Ok(b) => println!("DMA OK iova={:#x} size={}", b.iova(), b.size()),
        Err(e) => println!("DMA err: {e}"),
    }

    println!("SILICON_PROBE_DONE");
}
