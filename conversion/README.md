English | [简体中文](./README_cn.md)

# MapTRv2 model conversion

The packages under `model/` are compiled from the configs in `configs/` with the BSTNNX 8.3.1 toolchain (`bstnnx_run`, compiler version `8.3.1-de1720ad`). Training code is not part of this repository.

## Upstream pretrained weights

- Official MapTRv2 checkpoints (ResNet-50): https://github.com/hustvl/MapTR (Model Zoo links in upstream README)

## Steps

1. **Float model.** The float ONNX used for every released package is included under `assets/` and referenced by `model_path` in its config. The scripts below export it again from the upstream checkpoint if needed.
2. **Calibration data.** Calibration data is not included. Place the calibration data in the directory specified by `input_data_set_path` (column *Calibration input* below): images for `image_folder_data_reader`, `.npy` files for `npy_folder_data_reader`. Configs marked *random* use `random_data_reader` and need no data. For split models, the calibration data of a later part is the quantized output of the previous part on the same inputs.
3. **Compile**　Run the following commands from the repository root on a host with BSTNNX 8.3.1.

```bash
cd conversion
bstnnx_run --config configs/a1000/maptrv2_backbone-a1000/mapping.yaml
bstnnx_run --config configs/a1000/maptrv2_decoder_part1-a1000/mapping.yaml
```

4. **Verify the output**　Test the new package in a separate directory. Keep the distributed files and checksums intact. When publishing a new version, update the packages, configs, checksum records and test reports together.

Paths in the scripts and configs are relative to `conversion/`; the export scripts expect the upstream code, checkpoints and intermediate files under `./work/`. Adjust them to your environment.

## Scripts

- [`export_maptrv2.py`](./export_maptrv2.py): Export the MapTRv2 backbone and decoder to ONNX.
- [`fix_maptrv2_dec.py`](./fix_maptrv2_dec.py): Re-export the MapTRv2 decoder with batch-1 4D attention blocks.

## Configs

| Platform | Package | Config | Float model (`model_path`) | Shipped | Calibration input |
|-|-|-|-|-|-|
| NX-3000-D008-M | `maptrv2_backbone-a1000` | [configs/a1000/maptrv2_backbone-a1000/mapping.yaml](configs/a1000/maptrv2_backbone-a1000/mapping.yaml) | `./assets/maptrv2_backbone/maptrv2_backbone.onnx` | yes | random |
| NX-3000-D008-M | `maptrv2_decoder_part1-a1000` | [configs/a1000/maptrv2_decoder_part1-a1000/mapping.yaml](configs/a1000/maptrv2_decoder_part1-a1000/mapping.yaml) | `./assets/maptrv2_decoder_part1/maptrv2_decoder_part1.onnx` | yes | random |
| NX-3000-D008-M | `maptrv2_decoder_part2-a1000` | [configs/a1000/maptrv2_decoder_part2-a1000/mapping.yaml](configs/a1000/maptrv2_decoder_part2-a1000/mapping.yaml) | `./assets/maptrv2_decoder_part2/maptrv2_decoder_part2.onnx` | yes | random |
| NX-5000-D016-M | `maptrv2_backbone-c1200` | [configs/c1200/maptrv2_backbone-c1200/mapping.yaml](configs/c1200/maptrv2_backbone-c1200/mapping.yaml) | `./assets/maptrv2_backbone/maptrv2_backbone.onnx` | yes | random |
| NX-5000-D016-M | `maptrv2_decoder_part1-c1200` | [configs/c1200/maptrv2_decoder_part1-c1200/mapping.yaml](configs/c1200/maptrv2_decoder_part1-c1200/mapping.yaml) | `./assets/maptrv2_decoder_part1/maptrv2_decoder_part1.onnx` | yes | random |
| NX-5000-D016-M | `maptrv2_decoder_part2-c1200` | [configs/c1200/maptrv2_decoder_part2-c1200/mapping.yaml](configs/c1200/maptrv2_decoder_part2-c1200/mapping.yaml) | `./assets/maptrv2_decoder_part2/maptrv2_decoder_part2.onnx` | yes | random |

## Input format

`Quant.inputs[].image_process_config` in each config defines the color conversion, mean and scale that the compiled model applies on the NPU. The runtimes feed the raw planar uint8 image described by the package `.meta`; they must not repeat these steps.
