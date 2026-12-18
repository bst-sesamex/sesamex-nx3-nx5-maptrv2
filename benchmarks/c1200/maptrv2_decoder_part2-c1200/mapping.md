# MapTRv2 · `maptrv2_decoder_part2-c1200`

Vectorized HD map construction · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `maptrv2` · part 3 of 3 (`decoder_part2`)

Parts in execution order: [`maptrv2_backbone-c1200`](../../../benchmarks/c1200/maptrv2_backbone-c1200/mapping.md) → [`maptrv2_decoder_part1-c1200`](../../../benchmarks/c1200/maptrv2_decoder_part1-c1200/mapping.md) → **`maptrv2_decoder_part2-c1200`**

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
| Latency (median) | **49.343 ms** (rounds: 49.384, 49.255, 49.343 ms, 20 inferences per round) |
| Equivalent rate | **20.27 FPS** |
| Probe latency | 49.573 ms |
| NPU memory | 87.9 MiB (weights 5.7 MiB, internal 75.7 MiB, I/O 6.5 MiB) |
| Stability | 100 inferences in 5.03 s, 0 failures |
| `maptrv2` (each package once) | **114.830 ms / 8.71 FPS** |
| Model UID | `0x212ae1f6` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `onnx::Reshape_0` | 1x256x1x1000 | INT16 | DEFAULT | DWH |
| input `onnx::Reshape_1` | 1x256x1x1000 | INT16 | DEFAULT | DWH |
| input `input.17` | 1x256x200x100 | INT8 | DEFAULT | DWH |
| input `onnx::Add_3` | 1x64x1x1000 | INT16 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/maptrv2_decoder_part2-c1200/`, compiled from [`conversion/configs/c1200/maptrv2_decoder_part2-c1200/mapping.yaml`](../../../conversion/configs/c1200/maptrv2_decoder_part2-c1200/mapping.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `maptrv2_decoder_part2.ModelGraph.bin` | 1,084 | `2b5deec4fe074baebdc446da8d3cd1b1e8b20d028b3886781f68a01437752639` |
| `maptrv2_decoder_part2.ModelGraph.bin.txt` | 19,129 | `c009d1ed1d0f04b8a21e96a435d8d491701c78e8f2229047f5c5e1e94a09b308` |
| `maptrv2_decoder_part2.meta` | 3,320 | `834d03379f84a4999cfda658fe8d77f22a7776f857f398592d159608b75ea2c2` |
| `maptrv2_decoder_part2.sdag.bin` | 1,563,392 | `cdef3447e0e476b4ced0549883e681cdccf21494a8d2786e45fb609ac590a71f` |
| `weights.bin` | 5,982,720 | `e7f6b57d8a360ce42dd930c4d32196eda8cdb72ddbe4bf63b88717f5d6c93de6` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 maptrv2
sh tools/benchmark.sh maptrv2 --chip c1200
```
