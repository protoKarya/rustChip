// SPDX-License-Identifier: AGPL-3.0-or-later
//
// flint-silicon — runtime silicon enumerator for GL-MT6000 (MT7986a)
// Cross-compiles from eastGate (x86_64) → Flint (aarch64)
// Reads sysfs, procfs, devfs to map every peripheral on the SoC.

use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Serialize)]
struct SiliconMap {
    timestamp: String,
    hostname: String,
    model: String,
    compatible: Vec<String>,
    cpu: CpuInfo,
    thermal_mc: Option<i64>,
    memory_kb: Option<u64>,
    uptime_secs: Option<f64>,
    peripherals: Vec<Peripheral>,
    radios: Vec<Radio>,
    bluetooth: BluetoothState,
    efuse_hex: String,
    leds: Vec<Led>,
    gpio: Vec<String>,
    network_interfaces: Vec<NetIface>,
}

#[derive(Serialize)]
struct CpuInfo {
    model_name: String,
    cores: usize,
    features: Vec<String>,
    implementer: String,
    part: String,
}

#[derive(Serialize)]
struct Peripheral {
    address: String,
    name: String,
    driver_bound: bool,
}

#[derive(Serialize)]
struct Radio {
    interface: String,
    mac: String,
    device: String,
    state: String,
}

#[derive(Serialize)]
struct BluetoothState {
    modules_loaded: Vec<String>,
    daemon_running: bool,
    hci_devices: Vec<String>,
    bluez_installed: bool,
}

#[derive(Serialize)]
struct Led {
    name: String,
    brightness: u32,
}

#[derive(Serialize)]
struct NetIface {
    name: String,
    mac: String,
    state: String,
}

fn read_file(path: &str) -> String {
    fs::read_to_string(path).unwrap_or_default().trim().to_string()
}

fn read_file_bytes(path: &str, max: usize) -> Vec<u8> {
    fs::read(path)
        .map(|b| b.into_iter().take(max).collect())
        .unwrap_or_default()
}

fn file_exists(path: &str) -> bool {
    Path::new(path).exists()
}

fn enumerate_cpu() -> CpuInfo {
    let cpuinfo = read_file("/proc/cpuinfo");
    let mut model = String::new();
    let mut cores = 0usize;
    let mut features = Vec::new();
    let mut implementer = String::new();
    let mut part = String::new();

    for line in cpuinfo.lines() {
        if line.starts_with("processor") {
            cores += 1;
        } else if line.starts_with("model name") && model.is_empty() {
            model = line.split(':').nth(1).unwrap_or("").trim().to_string();
        } else if line.starts_with("Features") && features.is_empty() {
            features = line
                .split(':')
                .nth(1)
                .unwrap_or("")
                .split_whitespace()
                .map(String::from)
                .collect();
        } else if line.starts_with("CPU implementer") && implementer.is_empty() {
            implementer = line.split(':').nth(1).unwrap_or("").trim().to_string();
        } else if line.starts_with("CPU part") && part.is_empty() {
            part = line.split(':').nth(1).unwrap_or("").trim().to_string();
        }
    }

    CpuInfo { model_name: model, cores, features, implementer, part }
}

fn enumerate_peripherals() -> Vec<Peripheral> {
    let platform = Path::new("/sys/devices/platform");
    let mut periph = Vec::new();

    if let Ok(entries) = fs::read_dir(platform) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.contains('.') && name.chars().next().map_or(false, |c| c.is_ascii_hexdigit()) {
                let driver_bound = entry.path().join("driver").exists();
                periph.push(Peripheral {
                    address: name.split('.').next().unwrap_or("").to_string(),
                    name: name.clone(),
                    driver_bound,
                });
            }
        }
    }
    periph.sort_by(|a, b| a.address.cmp(&b.address));
    periph
}

fn enumerate_radios() -> Vec<Radio> {
    let mut radios = Vec::new();
    let net = Path::new("/sys/class/net");

    if let Ok(entries) = fs::read_dir(net) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with("ra") || name.starts_with("apcli") {
                let mac = read_file(&format!("/sys/class/net/{name}/address"));
                let operstate = read_file(&format!("/sys/class/net/{name}/operstate"));
                let device = if name.starts_with("rax") { "mt798612 (5GHz)" }
                    else if name.starts_with("ra") { "mt798611 (2.4GHz)" }
                    else { "client" };
                radios.push(Radio {
                    interface: name,
                    mac,
                    device: device.to_string(),
                    state: operstate,
                });
            }
        }
    }
    radios.sort_by(|a, b| a.interface.cmp(&b.interface));
    radios
}

fn enumerate_bluetooth() -> BluetoothState {
    let modules_raw = read_file("/proc/modules");
    let bt_modules: Vec<String> = modules_raw
        .lines()
        .filter(|l| {
            let name = l.split_whitespace().next().unwrap_or("");
            name.starts_with("bt") || name == "bnep" || name.contains("bluetooth")
        })
        .map(|l| l.split_whitespace().next().unwrap_or("").to_string())
        .collect();

    let daemon_running = read_file("/proc/1/comm") != "init"
        && fs::read_dir("/proc")
            .map(|entries| {
                entries.flatten().any(|e| {
                    let comm = format!("/proc/{}/comm", e.file_name().to_string_lossy());
                    read_file(&comm).contains("bluetoothd")
                })
            })
            .unwrap_or(false);

    let hci: Vec<String> = fs::read_dir("/sys/class/bluetooth")
        .map(|e| {
            e.flatten()
                .map(|d| d.file_name().to_string_lossy().to_string())
                .collect()
        })
        .unwrap_or_default();

    let bluez = file_exists("/usr/bin/bluetoothctl") || file_exists("/usr/bin/btmgmt");

    BluetoothState {
        modules_loaded: bt_modules,
        daemon_running,
        hci_devices: hci,
        bluez_installed: bluez,
    }
}

fn enumerate_leds() -> Vec<Led> {
    let mut leds = Vec::new();
    if let Ok(entries) = fs::read_dir("/sys/class/leds") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            let brightness: u32 = read_file(&format!("/sys/class/leds/{name}/brightness"))
                .parse()
                .unwrap_or(0);
            leds.push(Led { name, brightness });
        }
    }
    leds
}

fn enumerate_gpio() -> Vec<String> {
    let mut gpios = Vec::new();
    if let Ok(entries) = fs::read_dir("/sys/class/gpio") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name != "export" && name != "unexport" {
                gpios.push(name);
            }
        }
    }
    gpios
}

fn enumerate_net() -> Vec<NetIface> {
    let mut ifaces = Vec::new();
    if let Ok(entries) = fs::read_dir("/sys/class/net") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            let mac = read_file(&format!("/sys/class/net/{name}/address"));
            let state = read_file(&format!("/sys/class/net/{name}/operstate"));
            ifaces.push(NetIface { name, mac, state });
        }
    }
    ifaces.sort_by(|a, b| a.name.cmp(&b.name));
    ifaces
}

fn main() {
    let model = read_file("/tmp/sysinfo/model");
    let compatible_raw = read_file("/proc/device-tree/compatible");
    let compatible: Vec<String> = compatible_raw
        .split('\0')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();

    let hostname = read_file("/proc/sys/kernel/hostname");

    let thermal: Option<i64> = read_file("/sys/class/thermal/thermal_zone0/temp")
        .parse()
        .ok();

    let meminfo = read_file("/proc/meminfo");
    let memory_kb: Option<u64> = meminfo
        .lines()
        .find(|l| l.starts_with("MemTotal"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok());

    let uptime_raw = read_file("/proc/uptime");
    let uptime_secs: Option<f64> = uptime_raw
        .split_whitespace()
        .next()
        .and_then(|s| s.parse().ok());

    let efuse_bytes = read_file_bytes("/sys/devices/platform/11d00000.efuse/nvmem0/nvmem", 512);
    let efuse_hex: String = efuse_bytes.iter().map(|b| format!("{b:02x}")).collect();

    let map = SiliconMap {
        timestamp: {
            let t = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            format!("{t}")
        },
        hostname,
        model,
        compatible,
        cpu: enumerate_cpu(),
        thermal_mc: thermal,
        memory_kb,
        uptime_secs,
        peripherals: enumerate_peripherals(),
        radios: enumerate_radios(),
        bluetooth: enumerate_bluetooth(),
        efuse_hex,
        leds: enumerate_leds(),
        gpio: enumerate_gpio(),
        network_interfaces: enumerate_net(),
    };

    let json = serde_json::to_string_pretty(&map).expect("serialize");
    println!("{json}");
}
