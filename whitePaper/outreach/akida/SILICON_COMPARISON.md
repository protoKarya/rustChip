# Silicon Comparison for BrainChip Engineering
## AKD1000 on eastGate — CPU controller, PCIe lag stripped

**Date:** 21 December 2026
**Hardware:** AKD1000 BC.00.000.002, PCIe Gen2 x1 (max x2), eastGate i9-12900K + RTX 4070
**License:** AGPL-3.0-or-later / CC-BY-SA 4.0
**Full paper:** [`../../explorations/SILICON_COMPARISON.md`](../../explorations/SILICON_COMPARISON.md)
**Die paper:** [`../../explorations/NPU_ON_GPU_DIE.md`](../../explorations/NPU_ON_GPU_DIE.md)

This brief is for BrainChip engineers. We seated your AKD1000 on a chipset
Gen2 x1 slot, used the CPU as controller, and scored the NP mesh by its
own clocks so the comparison is silicon against silicon.

---

## Accounting

```
T_silicon = inference_clk / 300 MHz     # Performance mode
T_lag     = T_wall - T_silicon          # PCIe + driver
T_ondie   = T_silicon                   # NPU as if on the CPU or GPU die
```

Clock proof on PlantVillage: 300 MHz → 100 MHz added **98.2 ms** of silicon
and left lag near **5.5 ms**.

---

## Same compiled Akida graph

| Model | CPU ms | NPU wall | NPU on-die | Lag |
|-------|-------:|---------:|-----------:|----:|
| DS-CNN KWS | 0.867 | 1.090 | **0.280** | 0.810 |
| MNIST | **0.254** | 1.523 | 0.654 | 0.869 |
| MobileNet | 20.90 | 22.40 | **16.03** | 6.38 |
| PlantVillage | 49.11 | 54.53 | 49.26 | 5.27 |

On the seated card, wall time loses to the i9. On the die clocks, KWS is
**3.1×** the i9 and MobileNet is **1.3×**.

KWS on-die stream: **3571 Hz**. MobileNet on-die stream: **62.4 Hz**.

---

## What the card already does

- Live 20 ms KWS: **49.99 Hz**, RTX 4070 **7.4 W P8**
- NPU power on the fast KWS image, SoC meter: **864–946 mW** (average 891 mW). Mesh energy at 84,062 cycles: **0.250 mJ**. The earlier path figure was 1.00–1.07 W.
- Concert KWS **1.18 ms** while the 4070 drew **168 W**
- Tiny-frame lag **~0.81 ms**; 224×224 lag **~5.5 ms**
- Large-frame effective path **~33 MB/s** (6.7% of Gen2 x1)

---

## Ask

The NP mesh already beats a desktop CPU on KWS and MobileNet once the
chipset seat is removed. A wider link, a CPU-die seat, or a GPU-die seat
would make that silicon time the wall time. The unused second Gen2 lane
on this card is the smallest hardware step. Die or chiplet integration is
the one that matches the clocks we measured.

Reproduction plates:

- `whitePaper/data/README.md`
- `whitePaper/data/eastgate-silicon-summary-2026-12-21.json`
- `whitePaper/data/eastgate-ondie-silicon-2026-12-21.json`
- `whitePaper/data/eastgate-pcie-lag-2026-12-21.json`
