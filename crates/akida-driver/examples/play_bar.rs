//! Live BAR0 dump + BAR2 SRAM poke on eastGate AKD1000.
use akida_driver::{DeviceManager, NpuBackend, VfioBackend};
use akida_driver::mmio::regs;

fn main() {
    println!("=== play_bar ===");
    let mgr = DeviceManager::discover().expect("discover");
    let bdf = mgr
        .devices()
        .first()
        .map(|d| d.pcie_address.clone())
        .unwrap_or_else(|| "0000:07:00.0".into());
    println!("bdf={bdf}");

    let mut hw = match VfioBackend::init(&bdf) {
        Ok(h) => h,
        Err(e) => {
            println!("VFIO init err: {e}");
            return;
        }
    };
    println!(
        "VFIO OK backend={:?} bar0_size={} nps={} mem_mb={}",
        hw.backend_type(),
        hw.bar0_size(),
        hw.capabilities().npu_count,
        hw.capabilities().memory_mb
    );

    println!("--- BAR0 dword dump (0x000..0x040) ---");
    for off in (0x0..=0x3C).step_by(4) {
        let v = hw.read_bar0_u32(off);
        println!("  BAR0[{off:#06x}] = {v:#010x} ({v})");
    }
    println!("--- known reg aliases ---");
    for (name, off) in [
        ("DEVICE_ID", regs::DEVICE_ID),
        ("VERSION", regs::VERSION),
        ("STATUS", regs::STATUS),
        ("CONTROL", regs::CONTROL),
        ("NPU_COUNT", regs::NPU_COUNT),
        ("SRAM_SIZE", regs::SRAM_SIZE),
        ("IRQ_STATUS", regs::IRQ_STATUS),
        ("MODEL_ADDR_LO", regs::MODEL_ADDR_LO),
        ("MODEL_SIZE", regs::MODEL_SIZE),
        ("MODEL_LOAD", regs::MODEL_LOAD),
        ("INFER_START", regs::INFER_START),
        ("INFER_STATUS", regs::INFER_STATUS),
    ] {
        println!("  {name:14} @{off:#06x} = {:#010x}", hw.read_bar0_u32(off));
    }

    println!("--- map BAR2 (mesh/SRAM) ---");
    match hw.map_bar1() {
        Ok(()) => println!(
            "BAR2 mapped sram_size={} bytes",
            hw.sram_size()
        ),
        Err(e) => {
            println!("map_bar1 err: {e}");
            println!("PLAY_BAR_DONE");
            return;
        }
    }

    // poke/readback first few words
    let magic = 0xA1D1_A1D1u32;
    match hw.write_sram_u32(0, magic) {
        Ok(()) => println!("SRAM[0] write {magic:#010x} OK"),
        Err(e) => println!("SRAM write err: {e}"),
    }
    match hw.read_sram_u32(0) {
        Ok(v) => println!(
            "SRAM[0] readback={v:#010x} match={}",
            v == magic
        ),
        Err(e) => println!("SRAM read err: {e}"),
    }
    for off in [0usize, 4, 8, 0x100, 0x1000] {
        match hw.read_sram_u32(off) {
            Ok(v) => println!("  SRAM[{off:#x}] = {v:#010x}"),
            Err(e) => println!("  SRAM[{off:#x}] err: {e}"),
        }
    }

    // soft reset pulse + STATUS re-read
    println!("--- reset_and_enable probe ---");
    match hw.reset_and_enable() {
        Ok(()) => println!("reset_and_enable OK"),
        Err(e) => println!("reset_and_enable: {e}"),
    }
    println!(
        "STATUS after={:#010x} CONTROL={:#010x}",
        hw.read_bar0_u32(regs::STATUS),
        hw.read_bar0_u32(regs::CONTROL)
    );
    println!("PLAY_BAR_DONE");
}
