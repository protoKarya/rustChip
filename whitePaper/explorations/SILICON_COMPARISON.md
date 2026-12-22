# Silicon Comparison — CPU, GPU, and NPU Dies on eastGate

**Date:** 2026-12-21
**Status:** Measured
**License:** CC-BY-SA 4.0
**Host:** eastGate, Intel i9-12900K controller, AKD1000, RTX 4070
**Data:** [`../data/README.md`](../data/README.md), [`../data/eastgate-silicon-summary-2026-12-21.json`](../data/eastgate-silicon-summary-2026-12-21.json), [`../data/eastgate-ondie-silicon-2026-12-21.json`](../data/eastgate-ondie-silicon-2026-12-21.json), [`../data/eastgate-pcie-lag-2026-12-21.json`](../data/eastgate-pcie-lag-2026-12-21.json)

This is the measured follow-on to [`NPU_ON_GPU_DIE.md`](NPU_ON_GPU_DIE.md).
The April paper asked what would change if the NP mesh sat on a GPU die.
On 21 December 2026 we reran the eastGate suite, kept the CPU as the
controller, and stripped PCIe lag so the NPU is scored as silicon.

---

## Method

The i9 submits every job and timestamps wall time.

| Die | Silicon score | What is stripped |
|-----|---------------|------------------|
| CPU | Akida software wall on the i9, already on-package | nothing |
| NPU | `inference_clk / 300 MHz` in Performance mode | PCIe Gen2 x1 + driver lag |
| GPU | CUDA event kernel time, tensors already on the 4070 | H2D + D2H copies |

Two lanes stay separate:

1. **Same Akida graph** — compiled `.fbz` on CPU software and NPU hardware.
2. **Same torch float32 graph** — identical weights on i9 and RTX 4070.

NPU lag is proven by clock: PlantVillage at 300 MHz → 100 MHz moved silicon
by **+98.2 ms** and left lag near **5.5 ms**. Host memcpy of that 150 KB
frame is **3.2 µs**. The tax sits on the driver and the chipset path
(`CPU DMI → PCH 00:1d.0 → AKD1000 07:00.0`, Gen2 x1 of max x2).

```
T_wall = T_silicon + T_lag
T_silicon = inference_clk / 300e6
T_npu_ondie = T_silicon
```

---

## Same Akida graph, batch-1

| Model | CPU ms | NPU wall ms | Lag ms | NPU on-die ms | On-die read |
|-------|-------:|------------:|-------:|--------------:|-------------|
| DS-CNN KWS | 0.867 | 1.090 | 0.810 | **0.280** | NPU 3.1× CPU |
| MNIST | **0.254** | 1.523 | 0.869 | 0.654 | CPU 2.6× NPU |
| MobileNet α0.25 | 20.90 | 22.40 | 6.38 | **16.03** | NPU 1.3× CPU |
| PlantVillage | 49.11 | 54.53 | 5.27 | 49.26 | tie |

Seated on PCIe, the NPU wall loses to the i9 on every one of these graphs.
On-die, KWS and MobileNet flip to the NPU. MNIST stays with the i9.
PlantVillage is a tie.

The i9 column above is that same Software sequence, now pinned. One performance
core: KWS 0.847 ms, MNIST 0.276 ms, MobileNet 17.78 ms, PlantVillage 48.94 ms.
Sixteen physical cores at once hold 10,744 KWS frames/s. One AKD1000 mesh holds
3,571. The chip still wins a single keyword frame (0.280 ms).

---

## Stream, lag stripped

| Path | CPU /s | NPU wall /s | NPU on-die /s |
|------|-------:|------------:|--------------:|
| KWS batch-1 stream | 1290 | 943 | **3571** |
| MobileNet batch-1 stream | 55.4 | 44.5 | **62.4** |

Live 20 ms ear, seated card: NPU **49.99 Hz**, 1 miss, GPU **7.4 W P8**.
CPU ear **49.71 Hz**. Live p50 includes MFCC on the controller, so live
lag is MFCC + PCIe + driver, not silicon.

---

## Same torch graph, batch-1

| Model | Torch CPU ms | GPU kernel ms | GPU wall ms |
|-------|-------------:|--------------:|------------:|
| KWS | 2.201 | **0.434** | 0.514 |
| MobileNet | 2.257 | **0.328** | 0.442 |
| PlantVillage | 2.303 | **0.397** | 0.518 |

The 4070 remains the raw throughput die on float32 nets. Gen4 x16 copies
add about 0.08–0.12 ms. That GPU PCIe tax is already small beside the
NPU's chipset Gen2 x1 tax.

---

## What the seated NPU already does

These wins do not need on-die integration:

- **Always-on sense.** Live KWS at 50 Hz with the 4070 asleep in P8.
- **Energy.** An earlier path figure was **1.00–1.07 W** and about
  **1.16 mJ**. The SoC meter on the fast KWS image read **864–946 mW**
  (average 891 mW, three samples). At 84,062 cycles that is **0.250 mJ**
  of mesh energy. This card has no PCI `power1_average` rail.
- **Concert.** KWS stayed **1.18 ms** while the 4070 drew **168 W**.
  MobileNet silicon stayed **16.03 ms** under GPU load; wall lag grew
  because the controller and DMI were busy.
- **Bulk amortization.** KWS batch-100 lag falls from 0.91 ms to
  0.13 ms per class. MobileNet batch-100 reaches 154.5 class/s on the
  seated card.

Bulk classifications-per-second still belong to the i9 on the Akida
graphs (KWS batch-100: CPU **8049/s**, NPU wall **2845/s**, NPU on-die
**4568/s**) or to the awake 4070.

---

## Two hosts, one counter

The December tables above are the Python Hardware program image.
rustChip's kernel host, calling the same libakida `map` and `predict`
on the same `.fbz` files, does not get the same `forward_loop` clock
except on MNIST.

`inference_clk` is that `forward_loop` delta. KWS batch 1 on the Python
path moved the counter 84,064 cycles and the statistics field read
84,064. The timer reads zero until the window is enabled.

Batch 1, milliseconds:

| Graph | Python silicon | Kernel silicon | Python lag | Kernel lag |
|-------|---------------:|---------------:|-----------:|-----------:|
| DS-CNN KWS | 0.280 | 1.302 | 1.407 | 0.567 |
| MNIST | 0.653 | 0.654 | 1.363 | 0.559 |
| MobileNet α0.25 | 16.04 | 41.74 | 5.76 | 5.42 |
| PlantVillage | 49.26 | 115.39 | 5.24 | 4.85 |

PlantVillage batch 8: both lags are 0.79 ms per image. Kernel silicon is
41.24 ms, Python silicon is 18.28 ms. The gap is on the counter, inside
`forward_loop`, not in the host lag that on-die seating would delete.

The mapped images are not the same bytes. Both are one pass, dense input,
sparse output. Program-info length matches and the bytes do not. Weight-image
lengths differ (KWS 88,060 vs 22,940). MNIST's images differ as well and
its clock matches, so image length alone does not set the mesh time.
`get_macs()` is 0. The die reports clocks.

Plate: `whitePaper/data/eastgate-kernel-inference-clk-2026-12-21.json`.

The kernel column above is Minimal: one `map(device, hw_only)` and no
filter search. Python's default searches `cnp_max_filters` and keeps the
wider NP split. Running that search on the kernel map lands on the Python
image. Batch-1 `forward_loop`: KWS 84,008 cycles (0.280 ms, 4 filters),
MNIST 196,246 (0.654 ms), MobileNet 4,808,105 (16.027 ms), PlantVillage
14,778,914 (49.263 ms). Program data lengths match the Python image
(88,060 / 559,248 / 489,680 / 1,172,832).

A larger batch does not shorten the program. Each frame is one
`forward_loop`, so batch 100 is 100 times the batch-1 clock. Python's
`inference_clk` agrees at batch 1 and reads low at larger batches. The
PlantVillage batch-100 wall was 5.40 s; the hundred runs sum to 4.93 s.
On-die seating deletes the lag and seats this image. The host still
chooses which clock that is.

Plate: `whitePaper/data/eastgate-allnps-one-image-2026-12-21.json`.

---

## What on-die seating unlocks

April 2026 estimated a 500 ns PCIe round-trip. December measurement on
the Python Akida path shows the real seated tax:

| Frame | Ideal Gen2 x1 wire | Measured lag | Ratio |
|-------|-------------------:|-------------:|------:|
| KWS 490 B | 1.24 µs | 810–910 µs | ~700× |
| 224×224×3 150528 B | 301 µs | 5.3–6.4 ms | ~18× |

Effective large-frame path: **~33 MB/s**, **6.7%** of Gen2 x1. Tiny-frame
lag is latency. Large-frame lag is a slow path, not the 500 MB/s wire.

If the same NP mesh sat on the CPU die or the GPU die:

- KWS batch-1 becomes **0.28 ms**. The rebuilt kernel host maps the same fast image and returns **83,926 cycles** (0.280 ms) from its own buffer-timer read. The earlier Minimal map of that file was 1.30 ms. Seating removes lag for the image that was mapped.
- MobileNet batch-1 becomes **16.02 ms**. The kernel host now returns **4,807,326 cycles**. The earlier Minimal map was 41.7 ms.
- KWS stream becomes **3571 Hz**.
- MobileNet stream becomes **62.4 Hz**.
- The 4070 can stay in P8 while the NPU hears, because the NPU no longer
  needs a chipset round-trip to be useful — and today it already leaves
  the GPU asleep.

The mesh, int4 weights, and SRAM budget stay the same. What changes is
that silicon time becomes wall time.

---

## Capability of the silicon NPU

On this box the AKD1000 is a 300 MHz, ~1 W, 80-NP mesh. Its die already:

1. Beats the i9 on KWS and MobileNet once the bus is removed.
2. Holds a 50 Hz live ear without waking the 4070.
3. Keeps classifying while the GPU is in a 168 W generate.
4. Pays almost all of its current latency to the chipset seat, not to
   the NP clocks.

The April question stands, now with numbers: neuromorphic compute on
this silicon is already faster than the desktop CPU on the graphs that
fit the mesh. The discrete PCIe card hides that. A die or chiplet seat
would make the hide unnecessary.

---

## Reproduce

```
# plates
whitePaper/data/README.md
whitePaper/data/eastgate-silicon-summary-2026-12-21.json
whitePaper/data/eastgate-ondie-silicon-2026-12-21.json
whitePaper/data/eastgate-pcie-lag-2026-12-21.json
```

Host path used for the December rerun: Python Akida 2.19.1, Performance
clock 300 MHz, `/dev/akida0`, eastGate. rustChip VFIO 54 µs ESN numbers
from February remain a different model and a different driver stack.
Do not mix those 54 µs rows with the DS-CNN / MobileNet rows above.
