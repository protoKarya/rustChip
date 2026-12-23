# eastGate silicon plates — 21–23 December 2026

Measured CPU / GPU / NPU numbers from eastGate. The i9-12900K is the
controller. The AKD1000 sits on chipset PCIe Gen2 x1. The RTX 4070 is the
GPU die. NPU silicon time is `inference_clk / 300 MHz` in Performance mode.

These plates are the reproduction data for:

- [`../explorations/SILICON_COMPARISON.md`](../explorations/SILICON_COMPARISON.md)
- [`../explorations/AKD1000_CHARLM_TOADSTOOL_2026-12-23.md`](../explorations/AKD1000_CHARLM_TOADSTOOL_2026-12-23.md)
- [`../explorations/AKD1000_NPU_CAPABILITY_2026-12-23.md`](../explorations/AKD1000_NPU_CAPABILITY_2026-12-23.md)
- [`../explorations/SOFTWARE_NPU_SEAT_2026-12-23.md`](../explorations/SOFTWARE_NPU_SEAT_2026-12-23.md)
- [`../explorations/NPU_ON_GPU_DIE.md`](../explorations/NPU_ON_GPU_DIE.md)
- [`../outreach/akida/SILICON_COMPARISON.md`](../outreach/akida/SILICON_COMPARISON.md)

## Files

| Plate | What it holds |
|-------|----------------|
| [`eastgate-silicon-summary-2026-12-21.json`](eastgate-silicon-summary-2026-12-21.json) | Compact key numbers for the comparison |
| [`eastgate-ondie-silicon-2026-12-21.json`](eastgate-ondie-silicon-2026-12-21.json) | Full CPU / NPU / GPU rerun, clock proof, live ear, concert |
| [`eastgate-pcie-lag-2026-12-21.json`](eastgate-pcie-lag-2026-12-21.json) | Link seat, ideal Gen2 wire time, measured lag, energy |
| [`eastgate-charlm-toadstool-2026-12-23.json`](eastgate-charlm-toadstool-2026-12-23.json) | Character LM, rustChip infer, toadStool NPU seat |
| [`eastgate-npu-capability-2026-12-23.json`](eastgate-npu-capability-2026-12-23.json) | Compact 23 Dec capability: ingest, generate, mapped seat |
| [`akida-toad-npu-lm-reuse-2026-12-23.json`](akida-toad-npu-lm-reuse-2026-12-23.json) | Mapped seat + `reuse_model` character LM |
| [`eastgate-npu-media-play-2026-12-23.json`](eastgate-npu-media-play-2026-12-23.json) | Sound, image, digit ingest and text generate play |
| [`eastgate-mnist-retry-2026-12-23.json`](eastgate-mnist-retry-2026-12-23.json) | Font-drawn MNIST 0/1/2/7 on the mapped seat |
| [`eastgate-software-npu-2026-12-23.json`](eastgate-software-npu-2026-12-23.json) | CPU software NPU `.fbz` seat beside the AKD1000 |

## Accounting

```
T_wall    = T_silicon + T_lag
T_silicon = inference_clk / 300e6
T_ondie   = T_silicon
```

Clock proof: PlantVillage 300 MHz → 100 MHz moved silicon **+98.2 ms** and
left lag near **5.5 ms**. Host memcpy of that 150 KB frame is **3.2 µs**.

## Same Akida graph, batch-1

| Model | CPU ms | NPU wall ms | Lag ms | NPU on-die ms |
|-------|-------:|------------:|-------:|--------------:|
| DS-CNN KWS | 0.867 | 1.090 | 0.810 | **0.280** |
| MNIST | **0.254** | 1.523 | 0.869 | 0.654 |
| MobileNet α0.25 | 20.90 | 22.40 | 6.38 | **16.03** |
| PlantVillage | 49.11 | 54.53 | 5.27 | 49.26 |

On-die, KWS is **3.1×** the i9 Akida path. MobileNet is **1.3×**.

## Stream, lag stripped

| Path | CPU /s | NPU wall /s | NPU on-die /s |
|------|-------:|------------:|--------------:|
| KWS batch-1 | 1290 | 943 | **3571** |
| MobileNet batch-1 | 55.4 | 44.5 | **62.4** |

Live 20 ms ear on the seated card: NPU **49.99 Hz**, RTX 4070 **7.4 W P8**.

## Link and energy

| Quantity | Value |
|----------|------:|
| Seat | CPU DMI → PCH `00:1d.0` → AKD1000 `07:00.0` |
| Link | Gen2 x1 of max x2 |
| Tiny-frame lag | **~0.81 ms** |
| 224×224 lag | **~5.5 ms** |
| Large-frame effective path | **~33 MB/s** (6.7% of Gen2 x1) |
| NPU classify power | **1.00–1.07 W** |
| KWS energy | **1.16 mJ** |

February rustChip VFIO 54 µs ESN rows are a different model and a different
driver stack. Keep those rows separate from the DS-CNN / MobileNet numbers
above.

Host path: Python Akida 2.19.1, Performance clock 300 MHz, `/dev/akida0`,
eastGate.
