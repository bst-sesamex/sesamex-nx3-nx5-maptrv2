# MapTRv2 · `maptrv2_backbone-c1200`

Vectorized HD map construction · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `maptrv2` · part 1 of 3 (`backbone`)

Parts in execution order: **`maptrv2_backbone-c1200`** → [`maptrv2_decoder_part1-c1200`](../../../benchmarks/c1200/maptrv2_decoder_part1-c1200/mapping.md) → [`maptrv2_decoder_part2-c1200`](../../../benchmarks/c1200/maptrv2_decoder_part2-c1200/mapping.md)

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **16.121 ms** (rounds: 16.118, 16.121, 16.132 ms, 20 inferences per round) |
| Equivalent rate | **62.03 FPS** |
| Probe latency | 16.097 ms |
| NPU memory | 137.5 MiB (weights 23.9 MiB, internal 107.7 MiB, I/O 6.0 MiB) |
| Stability | 294 inferences in 5.00 s, 0 failures |
| `maptrv2` (each package once) | **114.830 ms / 8.71 FPS** |
| Model UID | `0xa1fa8246` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input.1` | 1x3x480x800 | INT8 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/maptrv2_backbone-c1200/`, compiled from [`conversion/configs/c1200/maptrv2_backbone-c1200/mapping.yaml`](../../../conversion/configs/c1200/maptrv2_backbone-c1200/mapping.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `maptrv2_backbone.ModelGraph.bin` | 264 | `fc6db040420c97edf4224d02145436f32dea62a52821a9772329d6d52f37d30e` |
| `maptrv2_backbone.ModelGraph.bin.txt` | 4,453 | `f4f8fd5123dba0ea8f40045b0c06c33f777b0280eefe577e7da8e8136750ccf4` |
| `maptrv2_backbone.meta` | 5,572 | `771cd2d1e29d71eb0df06a5d6a7f9c2c2934366fb171587bf75ebc471415fc34` |
| `maptrv2_backbone.sdag.bin` | 26,880 | `48462c8e96d2e313a4a9344aaa8883a13fe5dcdf01e14a116246dcb168836daf` |
| `weights.bin` | 25,014,272 | `d262546be6f3cfb347f9a4e41308f112f8be2d49ae5477768b5886d1b677a2e7` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 maptrv2
sh tools/benchmark.sh maptrv2 --chip c1200
```
