[English](./README.md) | 简体中文

# MapTRv2 模型转换

`model/` 下的模型包由 `configs/` 中的配置经 BSTNNX 8.3.1 工具链（`bstnnx_run`，编译器版本 `8.3.1-de1720ad`）编译得到。训练代码不包含在本仓库中。

## 上游预训练权重下载

- 官方 MapTRv2 预训练权重（ResNet-50）：https://github.com/hustvl/MapTR （见上游仓库 README Model Zoo 下载链接）

## 步骤

1. **浮点模型**：每个发布模型包所用的浮点 ONNX 都在 `assets/` 下，配置中的 `model_path` 指向它。需要时可用下列脚本从上游权重重新导出。
2. **校准数据**：校准数据不随仓库提供，请自行准备，放到配置中 `input_data_set_path` 指定的目录（见下表“校准输入”列）：`image_folder_data_reader` 用图像，`npy_folder_data_reader` 用 `.npy` 文件。标为“随机”的配置使用 `random_data_reader`，不需要数据。分段模型的后续段，校准数据是前一段对同一批输入的量化输出。
3. **编译**　在已安装 BSTNNX 8.3.1 的主机环境中，从仓库根目录执行以下命令。

```bash
cd conversion
bstnnx_run --config configs/a1000/maptrv2_backbone-a1000/mapping.yaml
bstnnx_run --config configs/a1000/maptrv2_decoder_part1-a1000/mapping.yaml
```

4. **验证产物**　将新生成的模型包保存在独立目录中验证，保留发布包及原始校验值。维护者发布新版本时再一起更新模型、配置、校验清单和测试报告。

脚本与配置中的路径均相对于 `conversion/`；导出脚本默认上游代码、权重与中间文件位于 `./work/`，请按实际环境调整。

## 脚本

- [`export_maptrv2.py`](./export_maptrv2.py)：导出 MapTRv2 backbone 与 decoder ONNX。
- [`fix_maptrv2_dec.py`](./fix_maptrv2_dec.py)：以 batch-1 4D 注意力模块重新导出 MapTRv2 decoder。

## 编译配置

| 平台 | 包目录 | 配置 | 浮点模型（`model_path`） | 随附 | 校准输入 |
|-|-|-|-|-|-|
| NX-3000-D008-M | `maptrv2_backbone-a1000` | [configs/a1000/maptrv2_backbone-a1000/mapping.yaml](configs/a1000/maptrv2_backbone-a1000/mapping.yaml) | `./assets/maptrv2_backbone/maptrv2_backbone.onnx` | 是 | 随机 |
| NX-3000-D008-M | `maptrv2_decoder_part1-a1000` | [configs/a1000/maptrv2_decoder_part1-a1000/mapping.yaml](configs/a1000/maptrv2_decoder_part1-a1000/mapping.yaml) | `./assets/maptrv2_decoder_part1/maptrv2_decoder_part1.onnx` | 是 | 随机 |
| NX-3000-D008-M | `maptrv2_decoder_part2-a1000` | [configs/a1000/maptrv2_decoder_part2-a1000/mapping.yaml](configs/a1000/maptrv2_decoder_part2-a1000/mapping.yaml) | `./assets/maptrv2_decoder_part2/maptrv2_decoder_part2.onnx` | 是 | 随机 |
| NX-5000-D016-M | `maptrv2_backbone-c1200` | [configs/c1200/maptrv2_backbone-c1200/mapping.yaml](configs/c1200/maptrv2_backbone-c1200/mapping.yaml) | `./assets/maptrv2_backbone/maptrv2_backbone.onnx` | 是 | 随机 |
| NX-5000-D016-M | `maptrv2_decoder_part1-c1200` | [configs/c1200/maptrv2_decoder_part1-c1200/mapping.yaml](configs/c1200/maptrv2_decoder_part1-c1200/mapping.yaml) | `./assets/maptrv2_decoder_part1/maptrv2_decoder_part1.onnx` | 是 | 随机 |
| NX-5000-D016-M | `maptrv2_decoder_part2-c1200` | [configs/c1200/maptrv2_decoder_part2-c1200/mapping.yaml](configs/c1200/maptrv2_decoder_part2-c1200/mapping.yaml) | `./assets/maptrv2_decoder_part2/maptrv2_decoder_part2.onnx` | 是 | 随机 |

## 输入格式

各配置中的 `Quant.inputs[].image_process_config` 定义了编译后模型在 NPU 上执行的颜色转换、均值与缩放。运行时按包内 `.meta` 描述送入原始的平面 uint8 图像，不能重复这些步骤。
