# What If an NPU Were Part of a GPU Die?

**Date:** 2026-04-30
**Measured follow-on:** 2026-12-21 — see [`SILICON_COMPARISON.md`](SILICON_COMPARISON.md). Evening: two hosts, one counter (§1c). The search that makes them one image is §1d.
**Context:** rustChip + coralReef (ecoPrimals infra)

## The Question

What would change if a neuromorphic processing unit — like the AKD1000's
neural processor mesh — was fabricated on the same die as a GPU, sharing
the same package, power delivery, and memory subsystem?

This isn't hypothetical. Apple's Neural Engine shares die with GPU cores.
Intel's Meteor Lake has an NPU tile. AMD's XDNA is an AI engine on the
same package. But none of these are *neuromorphic* in the spiking,
event-driven sense. What would a real spike-domain NPU — like Akida's
NP mesh — look like as a GPU co-processor?

## Architecture: Three Integration Levels

### Level 1: Package-Level (chiplet / MCM)

```
┌──────────────────────────────────────────────┐
│                  Package                      │
│  ┌──────────────┐  ┌──────────────┐          │
│  │   GPU Die    │  │   NPU Die    │          │
│  │  (RDNA/Ada)  │  │  (NP mesh)   │          │
│  │              │──│              │  ← IF     │
│  │  CUs / SMs   │  │  80 NPs     │          │
│  │  L2 cache    │  │  10MB SRAM  │          │
│  └──────────────┘  └──────────────┘          │
│              ↕ HBM / GDDR                     │
└──────────────────────────────────────────────┘
```

**Interconnect:** UCIe, EMIB, or proprietary die-to-die.
**Latency:** ~5-20 ns die-to-die (vs ~500 ns for PCIe round-trip today).
**Bandwidth:** 100+ GB/s (vs 0.5 GB/s for PCIe Gen2 x1).

This is what AMD XDNA does — an AI accelerator tile on the same
interposer as the GPU. The NP mesh would replace the XDNA block
with event-driven spiking hardware.

### Level 2: Die-Level (shared silicon, separate domains)

```
┌───────────────────────────────────────────────┐
│                   GPU Die                      │
│  ┌──────────┐ ┌──────────┐ ┌────────────┐    │
│  │  CU 0-31 │ │ CU 32-63 │ │  NP Mesh   │    │
│  │ (shader) │ │ (shader) │ │  80 NPs    │    │
│  └──────────┘ └──────────┘ │  10MB SRAM │    │
│       ↕            ↕        └────────────┘    │
│  ┌────────────────────────────────────────┐   │
│  │           Shared L2 / Infinity Cache    │   │
│  └────────────────────────────────────────┘   │
│                   ↕ HBM                        │
└───────────────────────────────────────────────┘
```

**Latency:** ~2-5 ns via on-die crossbar.
**Bandwidth:** L2 bandwidth (~TB/s).
**Power sharing:** Same VRM, dynamic power allocation.

The NP mesh has direct L2 cache access. GPU CUs can read NP
output from L2 without crossing any external bus. The NP mesh
sees GPU memory as its DMA target — no IOMMU translation.

### Level 3: Integrated (NPs as special-function CUs)

```
┌───────────────────────────────────────────────┐
│                   GPU Die                      │
│                                                │
│    CU  CU  CU  NP  CU  CU  NP  CU  CU       │
│    CU  NP  CU  CU  CU  NP  CU  CU  NP       │
│    CU  CU  CU  CU  NP  CU  CU  NP  CU       │
│                                                │
│    NPs share register file, scheduler,         │
│    and memory bus with shader CUs.             │
│                                                │
│  ┌────────────────────────────────────────┐   │
│  │           Shared L2 / Infinity Cache    │   │
│  └────────────────────────────────────────┘   │
└───────────────────────────────────────────────┘
```

This is the most radical option. NPs become another execution unit
type in the GPU's wavefront scheduler, like tensor cores are today.
A compute shader dispatches work to NPs the same way it dispatches
to ALUs or tensor units.

## What Changes

### 1. PCIe Bottleneck Disappears

Today, AKD1000 at PCIe Gen2 x1 caps at ~37 MB/s sustained DMA.
A single inference takes 54 µs — but 80% of that is PCIe latency,
not compute. With on-die integration:

| Path              | Round-trip | Bandwidth  | Inference estimate |
|-------------------|-----------|------------|-------------------|
| PCIe Gen2 x1      | ~500 ns   | 0.5 GB/s   | 54 µs             |
| Chiplet (UCIe)     | ~15 ns    | 100 GB/s   | ~5 µs             |
| On-die (L2)        | ~3 ns     | 1 TB/s     | ~1 µs             |
| Integrated (reg)   | ~1 ns     | N/A (local)| ~0.3 µs           |

The NP mesh itself is fast (sub-microsecond for small models).
Almost all measured latency today is data movement.

### 1b. Measured on eastGate, 21 December 2026

The April table used a 500 ns PCIe estimate and the February rustChip
VFIO 54 µs ESN row. The December rerun kept the i9 as controller and
scored the NPU by `inference_clk / 300 MHz`, which is the on-die seat.

| Graph | CPU ms | NPU wall ms | NPU on-die ms | Lag ms |
|-------|-------:|------------:|--------------:|-------:|
| DS-CNN KWS | 0.867 | 1.090 | **0.280** | 0.810 |
| MobileNet | 20.90 | 22.40 | **16.03** | 6.38 |
| PlantVillage | 49.11 | 54.53 | 49.26 | 5.27 |

KWS stream: CPU 1290/s, NPU wall 943/s, NPU on-die **3571/s**.
MobileNet stream: CPU 55.4/s, NPU wall 44.5/s, NPU on-die **62.4/s**.
Tiny-frame lag is **~0.81 ms**, not 500 ns, on the Python Akida path.
224×224 lag is **~5.5 ms**. Clock proof: 300 → 100 MHz moved PlantVillage
silicon **+98.2 ms** and left lag near 5.5 ms.

On-die seating flips KWS and MobileNet to the NPU against the i9 Akida
path. The 4070 torch kernels stay in the 0.3–0.4 ms class. Full tables:
[`SILICON_COMPARISON.md`](SILICON_COMPARISON.md).

### 1c. Two hosts, one counter

The on-die number is the program image the host mapped, not the `.fbz` name.

`inference_clk` is the AKD1000 buffer timer across `forward_loop`. On the
Python Hardware path that delta is the statistics field. KWS batch 1 moved
the counter 84,064 cycles and `inference_clk` was 84,064. Silicon is still
`cycles / 300 MHz`. The timer stays at zero until that window is enabled,
so a wall-only read is not an on-die time.

rustChip's kernel host calls the same libakida `map` and `predict`. Class
vectors match (KWS 33, MNIST 10, MobileNet 1000, plant 38). A frame of
255s differs from zeros on every graph. The `akida-pcie` driver stayed bound.

Batch 1, milliseconds. Lag is wall minus that clock.

| Graph | Python silicon | Kernel silicon | Python lag | Kernel lag |
|-------|---------------:|---------------:|-----------:|-----------:|
| DS-CNN KWS | 0.280 | 1.302 | 1.407 | 0.567 |
| MNIST | 0.653 | 0.654 | 1.363 | 0.559 |
| MobileNet α0.25 | 16.04 | 41.74 | 5.76 | 5.42 |
| PlantVillage | 49.26 | 115.39 | 5.24 | 4.85 |

MNIST lands on the same mesh time. The other three do not. PlantVillage
batch 8 makes the split plain: both lags are 0.79 ms per image, and the
kernel counter is 41.24 ms against Python's 18.28 ms. That extra time is
inside `forward_loop`. Putting the mesh on a GPU die removes the lag
column. It does not close the gap between the two silicon columns.

Both maps report one hardware sequence, one pass, dense input, sparse
output, activation off, two descriptors. The program-info blobs are the
same length and not the same bytes (KWS 712, MNIST 500, MobileNet 8684,
PlantVillage 1012). The weight images differ in length:

| Graph | Python data bytes | Kernel data bytes |
|-------|------------------:|------------------:|
| DS-CNN KWS | 88060 | 22940 |
| MNIST | 559248 | 422256 |
| MobileNet α0.25 | 489680 | 378336 |
| PlantVillage | 1172832 | 1042624 |

MNIST's images differ too, and its clock does not, so a shorter image is
not by itself a longer mesh time. `get_macs()` returns 0 on these graphs.
The mesh reports clocks, not MACs.

What this die can do, widened: one 300 MHz mesh, two host program images,
two on-die times. The fast image is the one worth seating. The kernel
image is a second measurement of the same silicon, and it is the slower
seat on KWS, MobileNet, and plant. Plate:
`whitePaper/data/eastgate-kernel-inference-clk-2026-12-21.json`.

### 1d. One image

`map(device, hw_only)` is Python's Minimal mode. Python's default, AllNps,
binary-searches `cnp_max_filters` and keeps the map that uses more NPs at
the same pass count. The uncompressed model bytes already matched. The
search is the split.

With that search on the kernel map, batch-1 `forward_loop` meets the
Python image.

| Graph | Filters | Data bytes | Cycles | Silicon |
|-------|--------:|-----------:|-------:|--------:|
| DS-CNN KWS | 4 | 88060 | 84008 | 0.280 ms |
| MNIST | 1 | 559248 | 196246 | 0.654 ms |
| MobileNet α0.25 | 26 | 489680 | 4808105 | 16.027 ms |
| PlantVillage | 64 | 1172832 | 14778914 | 49.263 ms |

Each frame is its own `forward_loop`. A batch of 100 is 100 calls and
100 times the mesh clock. The program does not get shorter. Python's
`inference_clk` matches the sum at batch 1 and reads low after that
(PlantVillage batch 100: 1.42 s on the statistic, 4.93 s from the hundred
runs). The wall around that predict was 5.40 s, which holds the sum.

On-die seating deletes the lag and seats this image. The host still
chooses the clock. Minimal is the slow seat. AllNps is the one that
meets Python. Plate:
`whitePaper/data/eastgate-allnps-one-image-2026-12-21.json`.

The same two seats were run on all 23 `.fbz` files in the akida data
directory. Thirteen mapped. The wide split shortens the mesh clock on
the convolutional graphs: KWS 1.302 → 0.280 ms, MobileNet 41.75 → 16.02 ms,
PlantVillage 115.39 → 49.26 ms. MNIST, the character LM, and the eight
hardware FFNs change NP count and program size and keep the same clock.
Eight GEMV tiles are refused because the layer padding is not `same`.
`onehot-char-lm` asks for weight bits outside 1–4. `ds-cnn-kws` (the
non-v1 file) is a different IP version than this AKD1000. Plate:
`whitePaper/data/eastgate-all-models-two-seats-2026-12-21.json`.

The full library record, including the third seat and the refusal
anatomy, is [`AKD1000_LIBRARY_SEATS_2026-12-21.md`](AKD1000_LIBRARY_SEATS_2026-12-21.md).
HwPr matches AllNps on every model this v1 device accepts. The rebuilt
kernel host returns the fast KWS image: 84,194 cycles on one `infer`.

### 2. Ensemble Becomes Free

The `ensemble_npu` binary today runs 3 software backends in
~1 ms per sample. With on-die NPUs, a GPU+NPU ensemble could:

- GPU tensor cores: run the dense floating-point classification
- NPU mesh: run the spiking/event-driven feature extraction
- Both results merge in L2 cache within the same clock domain

No serialization. No DMA. No context switches. The GPU shader
reads NP output from a shared address, just like reading from
a texture unit.

### 3. Power Budget Sharing

AKD1000 burns ~1.5W continuous. A GPU die has a 200-350W power
budget. An integrated NP mesh consuming <5W would be invisible
in the GPU's thermal envelope while providing:

- Always-on event monitoring (no GPU wake needed)
- Spike-domain preprocessing (compress sensor data before GPU sees it)
- Low-power inference when GPU CUs are idle

The NP mesh could run during GPU idle phases (memory refresh,
thermal throttling) at essentially zero marginal power cost.

### 4. Memory Hierarchy Integration

Today's AKD1000 has 10MB on-chip SRAM. On a GPU die:

```
NP Mesh SRAM (10 MB)  ← direct NP access
       ↕
L2 / Infinity Cache (32-96 MB)  ← shared with CUs
       ↕
HBM (16-80 GB)  ← GPU VRAM, NP sees via L2
```

NP weights live in SRAM. NP input comes from L2 (where GPU wrote
it). NP output goes to L2 (where GPU reads it). The entire data
path stays on-die. HBM bandwidth is reserved for GPU's bulk
matrix operations.

### 5. Programming Model

From rustChip/coralReef's perspective, the dispatch model simplifies:

```rust
// Today (PCIe-separated)
let gpu_result = coral_reef.dispatch(input)?;     // GPU via PCIe
let npu_result = rust_chip.infer(input)?;          // NPU via PCIe
let ensemble = merge(gpu_result, npu_result);      // CPU merges

// On-die integrated
let result = unified_dispatch(input, &[
    Substrate::Gpu { shader: "classify.comp" },
    Substrate::Npu { model: "esn_readout.fbz" },
], MergeStrategy::WeightedAverage)?;
// Single dispatch, hardware handles routing
```

The `SubstrateSelector` from `hybrid/mod.rs` already abstracts
this — the difference is that on-die integration removes the PCIe
latency that currently makes hardware substrate selection a
meaningful tradeoff.

## What Stays the Same

1. **Model format** — `.fbz` FlatBuffers, weight quantization (int4),
   NP configuration. The neural processor mesh is the same hardware
   regardless of where it lives on silicon.

2. **NpuBackend trait** — The backend abstraction works unchanged.
   A `GpuNpuBackend` would implement `NpuBackend` using GPU-local
   MMIO instead of PCIe VFIO, but the API is identical.

3. **Quantization gap** — f32→int4 quantization cost (~1-3%) is a
   property of the NP hardware, not the bus. Integration doesn't
   change this.

4. **SRAM capacity** — NP mesh SRAM is small (10 MB). Models must
   fit in SRAM regardless of integration level. What changes is how
   fast you can swap models (on-die: microseconds vs PCIe: milliseconds).

## Who's Closest?

| Company     | Product         | NPU Type    | Integration |
|------------|-----------------|------------|-------------|
| Apple       | M-series        | Neural Engine | Die-level, custom |
| Intel       | Meteor Lake     | XDNA NPU    | Tile (chiplet) |
| AMD         | Ryzen AI        | XDNA        | Package-level |
| Qualcomm    | Snapdragon X    | Hexagon NPU | Die-level |
| **BrainChip** | **AKD1000**  | **Spiking NP mesh** | **Discrete PCIe** |

BrainChip is the only one with a true spiking neuromorphic architecture,
but they're the furthest from integration — still discrete PCIe.
The path forward is clear: license the NP mesh IP to a GPU vendor
(AMD, Intel) for chiplet or die-level integration.

## For ecoPrimals

The `toadStool → coralReef + rustChip` dispatch model already
assumes heterogeneous substrates. The code is structured for this
future:

- `SubstrateSelector` picks GPU vs NPU based on task characteristics
- `HybridEsn` mixes hardware and software reservoirs
- `NpuBackend` trait abstracts the bus entirely
- `ensemble_npu` demonstrates cooperative multi-backend inference

When on-die NPUs arrive, the only change is a new backend
implementation. The architecture, models, and dispatch logic
carry forward unchanged.

## The Real Question

The real question isn't "what if an NPU was on a GPU die?" — it's
"what if neuromorphic computing was as cheap as a texture lookup?"

At 1 ns round-trip and zero marginal power cost, you'd use spiking
NPs for *everything*: every sensor read, every frame, every packet.
Not as a special accelerator you dispatch to, but as a fundamental
operation the GPU scheduler can invoke per-wavefront, like `sin()`
or `dot()`.

That's what Level 3 integration means. And that's what the
`hybrid/mod.rs` abstraction is already designed to support.
