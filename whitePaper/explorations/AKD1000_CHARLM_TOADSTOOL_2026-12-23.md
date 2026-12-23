# AKD1000 character LM through toadStool — 23 December 2026

**Device:** eastGate AKD1000, `0000:07:00.0`, `/dev/akida0`, IP v1, driver `akida-pcie`.
**Published:** yes. 2026-12-23.

Silicon time is `inference_clk / 300 MHz`. Wall time is the host around that run.

## What seated

toadStool enumerates the AKD1000 and advertises dispatch modes `akida` and `npu`.
`science.npu.dispatch` maps a `.fbz` through rustChip `infer` on the kernel driver.
VFIO was not used.

The mapped language model is `charlm-conv-v1.fbz`: input `8×28×1`, vocab
`abcdefghijklmnopqrstuvwxyz .`, conv 16 then 32, dense 64, 28 logits.

## Silicon, 23 December 2026

| Path | Generate | HW/SW agree | HW acc | NPU wall ms | silicon ms | clk |
|---|---|---:|---:|---:|---:|---:|
| Python Akida map | `gaia hears the room and sees the screen. kevin walks the` | 4552 / 4552 | 0.9912 | 2.575 | 0.4027 | 120806.7 |
| rustChip `infer` one frame `gaia hea` | next char `r` | — | — | 23.067 | 0.4031 | 120941 |
| toadStool `science.npu.dispatch` | same sentence as the Python map | — | — | 208.317 RPC | — | 121088 |

Burst on the Python map: **782 Hz**. Seed: `gaia hea`.

The toadStool RPC ships the whole `.fbz` on every token, so the 208 ms figure
is the seat plus JSON, not the mesh.

Later the same morning a persistent mapped seat held the `.fbz` and
`reuse_model` sent only the frame. Later tokens then ran at **4.766 ms**
RPC, with cached silicon wall **1.670 ms**. Full capability note:
[`AKD1000_NPU_CAPABILITY_2026-12-23.md`](AKD1000_NPU_CAPABILITY_2026-12-23.md).

## Longer context

`charlm-conv-ctx16-v1.fbz` mapped. Input `16×28×1`. Hardware agreed with
software on **8834 / 8834** windows. Float train accuracy **1.0**. After
quantize and convert, hardware accuracy **0.4405**, and greedy decode left
the corpus sentence. The chip followed the converted model.

## What the SRAM holds

AKD1000 on-chip SRAM is about 10 MB. A Qwen-class Q4 weight file is measured
in gigabytes, so that class stays hybrid: host attention, NPU FFN tiles.
The 20 December FFN tiles already mapped.

## Reproduce

```
akida infer charlm-conv-v1.fbz in.bin out.bin
```

toadStool seat used for the 23 December decode: `127.0.0.1:7795`,
`dispatch_mode=akida`.
