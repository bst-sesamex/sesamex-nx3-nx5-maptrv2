# MapTRv2 · `maptrv2_decoder_part1-a1000`

Vectorized HD map construction · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `maptrv2` · part 2 of 3 (`decoder_part1`)

Parts in execution order: [`maptrv2_backbone-a1000`](../../../benchmarks/a1000/maptrv2_backbone-a1000/mapping.md) → **`maptrv2_decoder_part1-a1000`** → [`maptrv2_decoder_part2-a1000`](../../../benchmarks/a1000/maptrv2_decoder_part2-a1000/mapping.md)

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **85.635 ms** (rounds: 85.635, 85.621, 85.639 ms, 8 inferences per round) |
| Equivalent rate | **11.68 FPS** |
| Probe latency | 85.605 ms |
| NPU memory | 94.2 MiB (weights 9.5 MiB, internal 78.3 MiB, I/O 6.5 MiB) |
| Stability | 58 inferences in 5.08 s, 0 failures |
| `maptrv2` (each package once) | **198.744 ms / 5.03 FPS** |
| Model UID | `0xe3f67455` |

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

Directory `model/a1000/maptrv2_decoder_part1-a1000/`, compiled from [`conversion/configs/a1000/maptrv2_decoder_part1-a1000/mapping.yaml`](../../../conversion/configs/a1000/maptrv2_decoder_part1-a1000/mapping.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `maptrv2_decoder_part1.ModelGraph.bin` | 1,180 | `10675d59052e4c0609736fe7d9e5ebeb8b46fbf04ee8c967a7a725facf8714e9` |
| `maptrv2_decoder_part1.ModelGraph.bin.txt` | 20,874 | `4267b25a30ff9702faeeb5c63b6d982818de251ebb6130a4e6a9a5b95e4d1c4e` |
| `maptrv2_decoder_part1.meta` | 3,323 | `95493c6c10b424375b14db616626b701b805674aa5a3e91c2316e8a8c2997cac` |
| `maptrv2_decoder_part1.sdag.bin` | 1,805,312 | `a2dfa18148dce0732291cea361101ae55fb205804a7ccd01d7572b1f4146f691` |
| `weights.bin` | 9,938,496 | `ce108a6fb525d75737b3df8b597a05bd36ded251a673c707622e4397c1a0a75e` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 maptrv2
sh tools/benchmark.sh maptrv2 --chip a1000
```
