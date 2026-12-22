# AKD1000 library seats — 2026-12-21

**Device:** eastGate AKD1000, `/dev/akida0`, IP version **v1**, performance clock 300 MHz, driver `akida-pcie` bound.
**Library:** every `.fbz` in `/opt/Gaia/data/akida`. 23 files.
**Published:** yes. 2026-12-21.

Silicon is the `forward_loop` buffer-timer delta divided by 300 MHz. The timer counts only while it is enabled. A wall clock is the host around that run.

Three seats, batch 1, one hardware sequence:

| Seat | What it does |
|---|---|
| Minimal | `map(device, hw_only)` at the device default, 504 filters per CNP |
| AllNps | binary search of `cnp_max_filters`, keep more NPs at the same or fewer passes. This is Python's default |
| HwPr | the same search without the "fewer passes" preference |

On this library HwPr and AllNps produce the same program: same filter cap, same data length, same NP count, one pass, and the same clock within run noise. There is no third image.

A frame of 255 differs from a frame of zeros on all 13 models that mapped.

## Models that mapped

Milliseconds are the mesh clock. `min` is the 504-filter seat. `wide` is AllNps, and HwPr matches it.

| Model | min ms | wide ms | min NPs | wide NPs | wide filters | min data | wide data | out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DS-CNN KWS v1 | 1.302 | 0.280 | 5 | 65 | 4 | 22940 | 88060 | 33 |
| MobileNet α0.25 | 41.74 | 16.03 | 22 | 76 | 26 | 378336 | 489680 | 1000 |
| PlantVillage | 115.39 | 49.26 | 33 | 69 | 64 | 1042624 | 1172832 | 38 |
| MNIST GXNOR | 0.653 | 0.651 | 3 | 66 | 1 | 422256 | 559248 | 10 |
| charlm-conv | 0.394 | 0.396 | 3 | 34 | 1 | 352608 | 420992 | 28 |
| FFN 8×8×32 | 0.030 | 0.030 | 3 | 18 | 1 | 28708 | 47428 | 32 |
| FFN 16×16×64 | 0.240 | 0.240 | 3 | 18 | 1 | 204096 | 222816 | 64 |
| FFN distill 16×16×64 | 0.240 | 0.241 | 3 | 18 | 1 | 204096 | 222816 | 64 |
| FFN 16×32×128 | 0.871 | 0.872 | 3 | 18 | 1 | 805184 | 823904 | 128 |
| FFN 32×32×128 | 1.676 | 1.674 | 3 | 18 | 1 | 1591616 | 1610336 | 128 |
| FFN 64×64×128 | 3.270 | 3.287 | 4 | 18 | 1 | 3164624 | 3174928 | 128 |
| FFN 32×32×256 | 3.374 | 3.375 | 3 | 18 | 1 | 3205452 | 3224172 | 256 |
| FFN 64×64×256 | 6.531 | 6.540 | 4 | 18 | 1 | 6351324 | 6361628 | 256 |

The wide seat shortens the mesh on three graphs: KWS 4.6×, MobileNet 2.6×, PlantVillage 2.3×. Those are the wide convolution stacks (KWS filters 64, MobileNet up to 256, PlantVillage up to 512). The minimal map keeps them on a handful of NPs. The search spreads them.

The other ten change the program and keep the clock. MNIST's convolutions are 2-bit GXNOR, 32 then 64 filters, and the search still spends 66 NPs. The clock stays 0.65 ms. charlm-conv is 16 then 32 filters. The hardware FFNs have a stem of 4 or 8 filters and a mix of 8 or 16, then a dense tail (`units` 32 to 256). `cnp_max_filters` splits the convolutions. It does not split that dense tail. Spending 18 NPs on a 4-filter stem does not move a clock set by the dense layer.

A larger program is the wide image. It is a faster mesh only when the minimal seat was serializing a wide convolution.

## Models the device refused

Thirteen files are v1 and mapped. Ten did not. The parameters below are read from the model with no device mapping. Padding 0 is `Valid`. Padding 1 is `Same`.

### `ds-cnn-kws.fbz` — wrong IP

IP version **v2**. This AKD1000 is **v1**. The mapper stops on that check. The file is 11 layers, 8-bit weights on every convolution, a dense layer with `output_bits` 28, and a dequantizer. The measured KWS graph is the other file, `ds-cnn-kws-v1.fbz`, which is v1.

### Eight `ffn-tile-*` — `gemv` padding is Valid

Each tile is two layers. The input is 4-bit. `gemv` is a 1×1 kernel, stride 1, `filters` equal to the output width, `weights_bits` 8, **padding 0 (`Valid`)**. The device requires `Same`. The spatial size is already 1×1, so the pixels would not change, and the mapper still rejects the enum. The layer parameters are not assignable after load. The eight shapes are 64→32, 128→64, 256→64, 256→128, 512→128, 512→256, 1024→128, 1024→256.

Four of the smaller tiles are padded with nonzero bytes past the snappy stream (the working length is 11 bytes before the last nonzero byte). They open. They then fail on the same `gemv` check as the others.

### `onehot-char-lm-v1.fbz` — dense weights are 8-bit

IP v1. Input 1×1×224, 4-bit. `fc0` is 64 units at **`weights_bits` 8**. `fc1` is 28 units at 4 bits. The device accepts weight bits 1 through 4 on that fully connected layer. An 8-bit weight is legal on the input convolution of the models that mapped (the first conv of KWS, MobileNet, PlantVillage, the FFN stem). It is refused on `fc0`.

## Rebuilt kernel host

`akida_kernel_host.cpp` now runs the AllNps search in `akida_k_load`, and the snappy opener looks 32 bytes back so the short tiles inflate. Release build of `akida-driver` completed. Example `prove_allnps_seat` loads `ds-cnn-kws-v1.fbz` through `KernelBackend` and returns 33 outputs.

That process entered `forward_loop` twice and the timer advanced **84,194** cycles, 0.281 ms. The minimal seat on the same file is 390,554 cycles, 1.302 ms. The rebuilt binary is on the fast image.

`akida_k_infer` now toggles that same buffer timer around `Model::predict` and stores the delta. `KernelBackend::last_inference_clk` returns it. `kbench_kernel_measure` writes silicon from that field. Batch 1 on the fast image:

| Graph | inference_clk | silicon ms | wall ms |
|---|---:|---:|---:|
| DS-CNN KWS | 83,926 | 0.280 | 1.266 |
| MNIST | 195,442 | 0.652 | 1.811 |
| MobileNet α0.25 | 4,807,326 | 16.02 | 21.84 |
| PlantVillage | 14,778,775 | 49.26 | 55.12 |

`prove_allnps_seat` printed 83,927 cycles on KWS. At batch 8 the same field is the outer timer (KWS 534,091 cycles). That is Python's shorter `inference_clk`, not the sum of eight `forward_loop` calls. The sum is still the mesh occupancy of the batch. The field is the outer sample.

`play_ai_inference.rs` passed `hz` both inside the format string and as an extra argument, so `cargo build --examples` stopped there. That extra argument is removed. The release build of the library and every example now finishes.

## A legal 64→32 tile seats

The eight `ffn-tile-*` files stay refused. Their `gemv` layer is padding Valid and 8-bit weights, and the loaded parameters cannot be rewritten.

A new v1 model of the same 64→32 shape does seat. Input 1×1×64 at 4 bits, one convolution, kernel 1×1, 32 filters, padding Same, weights 4-bit, activation off, weights filled with 1. It mapped. One frame took **1,466 cycles, 0.0049 ms**, 32 outputs, and a frame of 15s differed from zeros. A fully connected layer, 32 units, 4-bit, activation off, mapped at **1,395 cycles**.

The refusal is the file. The chip runs a 4-bit 1×1 convolution with Same padding.

## Mesh energy on the fast KWS image

The SoC power meter was enabled. This card has no PCI `power1_average` rail. During a KWS burst the meter returned 3 samples, 864 to 946 mW, average 891 mW. At 84,062 cycles that is **0.250 mJ** of mesh energy for one frame. Three samples are a range, not a scope trace.

## The CNP width

The same legal convolution, swept wider, has a hard edge. The device error is: filter size is too big to fit in a CNP.

| Weights | Fits | Refuses |
|---|---:|---:|
| 4-bit | 448 inputs | 449 |
| 2-bit | 896 inputs | 897 |
| 1-bit | 896 inputs | 897 |

4-bit to 2-bit doubles the channels that fit. 1-bit does not go past 896. 1024 channels do not map. Seated 4-bit clocks: 64→32 is 1,461 cycles, 128→64 is 2,365, 256→64 is 3,685, 256→128 is 3,833. A frame of 15s differed from zeros on every shape that mapped.

## The i9 die is a software NPU

`akida.AKD1000()` returns a virtual device, version BC.00.000.002, IP v1. Mapping it raises `An actual hardware device is required.` The unmapped model already holds a sequence whose backend is `Software`. That sequence predicts on the CPU. The AKD1000 stayed on its own loop.

One performance core, pinned:

| Graph | One P-core | AKD1000 mesh |
|---|---:|---:|
| DS-CNN KWS | 0.847 ms | 0.280 ms |
| MNIST | 0.276 ms | 0.652 ms |
| MobileNet α0.25 | 17.78 ms | 16.02 ms |
| PlantVillage | 48.94 ms | 49.26 ms |

Output widths are 33, 10, 1000, and 38. A frame of 255s differs from zeros.

Eight performance cores keep those times (KWS 0.90 ms each). Eight efficiency cores run KWS at 1.23 ms each. All sixteen physical cores together: performance cores 1.21 ms, efficiency cores 1.93 ms, **10,744 KWS frames/s**. One AKD1000 mesh is 3,571 frames/s. The chip still finishes one keyword frame sooner. The die wins as sixteen copies of the software mesh.

A later KWS power burst, meter armed, returned 9 samples, 865 to 958 mW, average 928 mW. That run's inference window was 97,887 cycles, which is 0.303 mJ. The program clock on that run was 154,051, next to 153,014 when the window read 84,062.

## What this does not claim

On-die seating deletes host lag and seats whichever image was mapped. The host chooses the image. On this v1 AKD1000 the choice that changes the clock is the wide-convolution split. HwPr does not find a faster one. The shipped dense GEMV files and the v2 KWS file do not seat. A rebuilt convolution with Same padding and 4-bit weights seats through 448 inputs. The software sequence on the i9 is a second NPU. This pass did not compare its output values with the chip.

Plates: `whitePaper/data/eastgate-library-seats-2026-12-21.json`, `whitePaper/data/eastgate-clk-tile-energy-2026-12-21.json`, `whitePaper/data/eastgate-tile-cnp-ceiling-2026-12-21.json`, `whitePaper/data/eastgate-cpu-die-npu-2026-12-21.json`.
