# AKD1000 capability — ingest, generate, and the mapped seat

**Device:** eastGate AKD1000, `0000:07:00.0`, `/dev/akida0`, IP v1, 80 NPs,
driver `akida-pcie`. Performance clock 300 MHz.
**Published:** yes. 2026-12-23.
**Host path:** rustChip `infer` on the kernel driver. toadStool enumerates
the chip and dispatches `.fbz` through `science.npu.dispatch`. VFIO was not
used.

Silicon time is `inference_clk / 300 MHz`. RPC time is the toadStool
round trip on `127.0.0.1:7795`.

This note is the capability record for the same morning as
[`AKD1000_CHARLM_TOADSTOOL_2026-12-23.md`](AKD1000_CHARLM_TOADSTOOL_2026-12-23.md).
That earlier seat shipped the whole `.fbz` on every token. The mapped seat
below keeps the model on the mesh.

## What the chip does on this seat

| Sense | Model | Input | Native NPU result |
|---|---|---|---|
| Sound in | `ds-cnn-kws-v1.fbz` | 1 s mic → 49×10×1 MFCC | `_silence_`, conf 0.794 |
| Image in | `akidanet-plantvillage-v1.fbz` | 224×224×3 | healthy tomato 31, septoria 27, apple 4 |
| Image in | `mobilenet-imagenet-a025-v1.fbz` | 224×224×3 | ImageNet class 325 |
| Digit in | `gxnor-mnist-v1.fbz` | 28×28×1 | 0, 1, 2, 7 all correct |
| Text out | `charlm-conv-v1.fbz` | 8×28×1 | `gaia hears the room and sees the screen. kevin walks the` |

The live keyword ear, before the play, was already scoring `_silence_` at
1.84 ms infer. Seed for the language model: `gaia hea`.

## Mapped seat, later the same morning

A persistent helper holds the mapped `.fbz` on `/tmp/akida-npu.sock`.
toadStool talks to that seat. After the first upload, `reuse_model` sends
only the frame.

| Path | Generate | mean RPC ms | later RPC ms | cached silicon ms | clk |
|---|---|---:|---:|---:|---:|
| Spawn rustChip every token | same sentence | 208.317 | 208.317 | — | 121088 |
| Mapped seat, still reship `.fbz` | same sentence | 62.490 | 59.677 | 1.161 | 120545 |
| Mapped seat + `reuse_model` | same sentence | **8.518** | **4.766** | **1.670** | 120936 |

First token on the reuse seat: **184.839 ms**, because it still uploads and
maps. 47 of 48 frames were cache hits.

The 21 December library seats remain the comparison baseline for KWS,
MNIST, MobileNet, and PlantVillage. The play clocks below are the same
graphs on the mapped toadStool seat.

## Play clocks, 23 December 2026

| Frame | clk | silicon ms | seat wall ms |
|---|---:|---:|---:|
| KWS mic MFCC | 87667 | 0.292 | 13.613 |
| PlantVillage healthy tomato, first map | 14915396 | 49.718 | 98.877 |
| PlantVillage septoria, cached | 14901958 | 49.673 | 55.088 |
| MobileNet tomato leaf | 5190724 | 17.302 | 55.857 |
| MNIST digit 7, cached | 197435 | 0.658 | 1.874 |
| charlm cached token | 120936 | 0.403 | 1.670 |

A blocky hand-drawn 7 was read as 2. Font-drawn MNIST digits 0, 1, 2, and 7
then classified correctly. The chip followed the pixels it was given.

## What leaves the chip

The AKD1000 classifies sound and images, and it writes characters. It does
not hold a speech synthesizer, a diffusion image model, or a video model.
On-chip SRAM is about 10 MB. A Qwen-class Q4 weight file is measured in
gigabytes, so that class stays hybrid: host attention, NPU FFN tiles.

From the generated sentence the host scored:

- 8.62 s pentatonic melody, `npu-sentence.wav`
- contact sheet, `npu-play.png`
- 68-frame score video with the melody muxed, `npu-play.mp4`

Those files are host renders of NPU output. They are not a native NPU
music, image, or video model.

## Reproduce

```
akida infer charlm-conv-v1.fbz in.bin out.bin
```

toadStool seat: `127.0.0.1:7795`, `dispatch_mode=akida`.
Persistent map: `/tmp/akida-npu.sock`.
Later tokens: `"reuse_model": true`.

Plates:

- [`../data/eastgate-npu-capability-2026-12-23.json`](../data/eastgate-npu-capability-2026-12-23.json)
- [`../data/akida-toad-npu-lm-reuse-2026-12-23.json`](../data/akida-toad-npu-lm-reuse-2026-12-23.json)
- [`../data/eastgate-npu-media-play-2026-12-23.json`](../data/eastgate-npu-media-play-2026-12-23.json)
- [`../data/eastgate-mnist-retry-2026-12-23.json`](../data/eastgate-mnist-retry-2026-12-23.json)
