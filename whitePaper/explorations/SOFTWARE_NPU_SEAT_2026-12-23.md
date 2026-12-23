# Software NPU seat — CPU `.fbz` beside the AKD1000

**Date:** 2026-12-23
**Published:** yes
**Host:** eastGate, rustChip software NPU
**Hardware seat:** AKD1000 `0000:07:00.0`, `/dev/akida0`, driver `akida-pcie`
**Software seat:** pure-Rust CPU executor in `akida-models::software_npu`

This is the software NPU beside the Akida hardware NPU, the same split
bearDog uses for a software HSM beside a hardware HSM. The echo-state
`SoftwareBackend` stays a separate reservoir twin. It does not execute
`.fbz` graphs.

## Seats

| Mode | Path | Device |
|---|---|---|
| `hardware` (default) | kernel `akida-pcie` | opens `/dev/akida0` |
| `software` | pure-Rust `.fbz` executor | never opens the device |
| `auto` | hardware if free, else software | falls back when the device is missing or busy |

```
akida infer model.fbz in.bin out.bin --backend software
akida infer model.fbz in.bin out.bin --backend auto
```

VFIO was not used. The live KWS loop kept `/dev/akida0` during the
software measurements. `auto` saw that file lock and fell back to the
CPU seat.

## Graph math

The software NPU reads the BrainChip FlatBuffer: layers, `weights`,
`threshold`, `act_step`, and the integer layer properties.

- `InputConvolutional` is cross-correlation.
- `Convolutional` and separable depthwise flip the kernel on the two
  spatial axes.
- Fully-connected layers flatten the previous activation in Fortran order.
- Quantized activation is `clip(ceil((pot - threshold) / act_step), 0, 2^act_bits - 1)`
  when `pot > threshold`, otherwise 0.
- Max pool runs on the potentials. Global average pool sums the spatial
  potentials; the stored threshold and `act_step` already carry the `H*W`
  factor.
- Last-layer `predict` logits are `(potential - threshold) / act_step`.
- Same-padding uses each layer's `padding_value`. MobileNet `conv_0`
  pads with 128.

## Measured software seat, 23 December 2026

Compared with Akida Python `predict` on the same frames. KWS pid 528911
held `/dev/akida0`.

| Graph | Frame | Argmax | maxabs vs `predict` | software wall ms |
|---|---|---:|---:|---:|
| `charlm-conv-v1.fbz` | seed `gaia hea` | 17 | 0.130 | 0.664 |
| `gxnor-mnist-v1.fbz` | stroke | 1 | 0 | 4.100 |
| `gxnor-mnist-v1.fbz` | random | 8 | 0 | 4.320 |
| `ds-cnn-kws-v1.fbz` | random | 20 | 0 | 1.882 |
| `mobilenet-imagenet-a025-v1.fbz` | random | 533 | 1.21 | 31.257 |
| charlm `auto` | seed `gaia hea` | 17 | 0.130 | 0.675 |

MNIST and KWS matched Akida `predict` exactly. Charlm argmax stayed 17.
Two fc0 neurons sit on the documented ceil boundary, so the charlm logits
are close and not bit-identical. MobileNet `conv_0` potentials matched;
two conv0 activation boundary samples then drifted, and the later logits
are not exact. The hardware integer step behind those boundaries is still
unknown.

## What this seat is

The CPU can now run the same `.fbz` graphs as the AKD1000. That is a
software NPU. GPU shaders stay with coralReef. Other silicon is the next
seat, after this CPU path.

Plate: [`../data/eastgate-software-npu-2026-12-23.json`](../data/eastgate-software-npu-2026-12-23.json)
