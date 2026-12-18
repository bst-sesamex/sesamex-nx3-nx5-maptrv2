# MapTRv2 · `maptrv2_backbone-a1000`

Vectorized HD map construction · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `maptrv2` · part 1 of 3 (`backbone`)

Parts in execution order: **`maptrv2_backbone-a1000`** → [`maptrv2_decoder_part1-a1000`](../../../benchmarks/a1000/maptrv2_decoder_part1-a1000/mapping.md) → [`maptrv2_decoder_part2-a1000`](../../../benchmarks/a1000/maptrv2_decoder_part2-a1000/mapping.md)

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
| Latency (median) | **27.505 ms** (rounds: 27.492, 27.509, 27.505 ms, 20 inferences per round) |
| Equivalent rate | **36.36 FPS** |
| Probe latency | 27.473 ms |
| NPU memory | 137.5 MiB (weights 23.9 MiB, internal 107.7 MiB, I/O 6.0 MiB) |
| Stability | 170 inferences in 5.02 s, 0 failures |
| `maptrv2` (each package once) | **198.744 ms / 5.03 FPS** |
| Model UID | `0xf3c51818` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input.1` | 1x3x480x800 | INT8 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/maptrv2_backbone-a1000/`, compiled from [`conversion/configs/a1000/maptrv2_backbone-a1000/mapping.yaml`](../../../conversion/configs/a1000/maptrv2_backbone-a1000/mapping.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `maptrv2_backbone.ModelGraph.bin` | 264 | `fc6db040420c97edf4224d02145436f32dea62a52821a9772329d6d52f37d30e` |
| `maptrv2_backbone.ModelGraph.bin.txt` | 4,453 | `f4f8fd5123dba0ea8f40045b0c06c33f777b0280eefe577e7da8e8136750ccf4` |
| `maptrv2_backbone.meta` | 5,574 | `5024d3ac9099ccbcd9efcbcd53cafb4c052690402a1fb931a54bd165cddef7f5` |
| `maptrv2_backbone.sdag.bin` | 26,880 | `5216d8ce89b4245ee12d97b462ff3aebfc070e9632542705117555403dea6376` |
| `weights.bin` | 25,014,272 | `6de0ad32765364f1cbb2e072fec0f0cddad4fa0824d8a55ba25be7c420624fba` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 maptrv2
sh tools/benchmark.sh maptrv2 --chip a1000
```
