# MapTRv2 · `maptrv2_decoder_part2-a1000`

Vectorized HD map construction · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `maptrv2` · part 3 of 3 (`decoder_part2`)

Parts in execution order: [`maptrv2_backbone-a1000`](../../../benchmarks/a1000/maptrv2_backbone-a1000/mapping.md) → [`maptrv2_decoder_part1-a1000`](../../../benchmarks/a1000/maptrv2_decoder_part1-a1000/mapping.md) → **`maptrv2_decoder_part2-a1000`**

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
| Latency (median) | **85.604 ms** (rounds: 85.604, 85.605, 85.597 ms, 8 inferences per round) |
| Equivalent rate | **11.68 FPS** |
| Probe latency | 85.612 ms |
| NPU memory | 94.2 MiB (weights 9.5 MiB, internal 78.3 MiB, I/O 6.5 MiB) |
| Stability | 58 inferences in 5.08 s, 0 failures |
| `maptrv2` (each package once) | **198.744 ms / 5.03 FPS** |
| Model UID | `0x1674bd3b` |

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

Directory `model/a1000/maptrv2_decoder_part2-a1000/`, compiled from [`conversion/configs/a1000/maptrv2_decoder_part2-a1000/mapping.yaml`](../../../conversion/configs/a1000/maptrv2_decoder_part2-a1000/mapping.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `maptrv2_decoder_part2.ModelGraph.bin` | 1,180 | `10675d59052e4c0609736fe7d9e5ebeb8b46fbf04ee8c967a7a725facf8714e9` |
| `maptrv2_decoder_part2.ModelGraph.bin.txt` | 20,874 | `4267b25a30ff9702faeeb5c63b6d982818de251ebb6130a4e6a9a5b95e4d1c4e` |
| `maptrv2_decoder_part2.meta` | 3,322 | `5bec2c7d97488597bd6e1cf87585963c64dfc9755908d7c2c7cc2cb16d6c48c4` |
| `maptrv2_decoder_part2.sdag.bin` | 1,805,312 | `655d2234a9221b4e2773448f2d0ff00315e0c67d59a9d591972c98ae2e463fa0` |
| `weights.bin` | 9,938,496 | `ef4d5da15acb9b7f3f0f6c243d4d668900de1689e8b0cbc7460c4be30049d1e0` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 maptrv2
sh tools/benchmark.sh maptrv2 --chip a1000
```
