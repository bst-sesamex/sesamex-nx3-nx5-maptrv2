[English](./README.md) | 简体中文

# MapTRv2

适用平台为 NX-3（Kalos 开发板，A1000 芯片）和 NX-5（Aura 开发板，C1200 芯片）。

MapTRv2 在线矢量化高精地图构建（ResNet-50，nuScenes 3 类），在 NPU 上按 backbone 与 decoder 分段部署。模型由 BSTNNX 8.3.1 为黑芝麻 NX-3（A1000）与 NX-5（C1200）编译；本仓库提供编译后的模型包、Python 与 C++ 示例、转换配置和测试报告。

## 概述

- **任务**：矢量化高精地图构建
- **论文**：https://arxiv.org/abs/2308.05736
- **上游实现**：[hustvl/MapTR](https://github.com/hustvl/MapTR)
- **工具链**：BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **板端运行时**：libbsnnrt 0.13.0
训练代码不包含在本仓库中。

### 部署说明

- 分段：`backbone`（ResNet-50 + FPN，`[1,3,480,800]`）与 6 层 decoder（解耦自注意力、可变形交叉注意力与 FFN），decoder 拆为两段。
- 运行时示例在 NPU 上执行各编译段并输出原始张量。相机几何、视角变换（BEV pooling）与 3D 解码属于上游流程的主机侧步骤，不包含在本仓库中。

### 上游预训练权重下载

- 官方 MapTRv2 预训练权重（ResNet-50）：https://github.com/hustvl/MapTR （见上游仓库 README Model Zoo 下载链接）

## 支持的模型

| 模型 | 任务 | 输入 | 段数 | NX-3（A1000）单次分段合计折算 FPS | NX-5（C1200）单次分段合计折算 FPS |
|-|-|-|-:|-:|-:|
| `maptrv2` | 矢量化高精地图构建 | 1x3x480x800 | 3 | 5.03 ([1](benchmarks/a1000/maptrv2_backbone-a1000/mapping.md) + [2](benchmarks/a1000/maptrv2_decoder_part1-a1000/mapping.md) + [3](benchmarks/a1000/maptrv2_decoder_part2-a1000/mapping.md)) | 8.71 ([1](benchmarks/c1200/maptrv2_backbone-c1200/mapping.md) + [2](benchmarks/c1200/maptrv2_decoder_part1-c1200/mapping.md) + [3](benchmarks/c1200/maptrv2_decoder_part2-c1200/mapping.md)) |

基准测试按每包一次计时，仅输出原始张量。图像段按单路输入计时，多路相机重复调用、主机侧几何变换和解码均不计入。

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。单包速率采用工具未舍入的时延换算，分段合计采用报告中各段的毫秒值。稳定性测试独立计数。多段模型按每个包独立测得的时延各计一次后求和，未计入段间处理和重复调用。此值不能代表完整任务吞吐量。 [测试方法](./evaluator/README_cn.md)

## 模型包

| 芯片 | 模型 | 包目录（按执行顺序） | 大小 | 编译配置 | 测试报告 |
|-|-|-|-:|-|-|
| A1000 | `maptrv2` | `maptrv2_backbone-a1000` → `maptrv2_decoder_part1-a1000` → `maptrv2_decoder_part2-a1000` | 46.3 MiB | [1](conversion/configs/a1000/maptrv2_backbone-a1000/mapping.yaml) [2](conversion/configs/a1000/maptrv2_decoder_part1-a1000/mapping.yaml) [3](conversion/configs/a1000/maptrv2_decoder_part2-a1000/mapping.yaml) | [1](benchmarks/a1000/maptrv2_backbone-a1000/mapping.md) [2](benchmarks/a1000/maptrv2_decoder_part1-a1000/mapping.md) [3](benchmarks/a1000/maptrv2_decoder_part2-a1000/mapping.md) |
| C1200 | `maptrv2` | `maptrv2_backbone-c1200` → `maptrv2_decoder_part1-c1200` → `maptrv2_decoder_part2-c1200` | 38.3 MiB | [1](conversion/configs/c1200/maptrv2_backbone-c1200/mapping.yaml) [2](conversion/configs/c1200/maptrv2_decoder_part1-c1200/mapping.yaml) [3](conversion/configs/c1200/maptrv2_decoder_part2-c1200/mapping.yaml) | [1](benchmarks/c1200/maptrv2_backbone-c1200/mapping.md) [2](benchmarks/c1200/maptrv2_decoder_part1-c1200/mapping.md) [3](benchmarks/c1200/maptrv2_decoder_part2-c1200/mapping.md) |

模型包在本仓库 `model/<芯片>/<包目录>/` 下，克隆后可直接在板端使用。执行 `sh tools/verify.sh --chip <芯片> <模型>` 按 `manifest.yaml` 校验每个文件的 SHA256。

## 目录结构

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT 许可
├── manifest.yaml                          # 模型索引与逐文件 SHA256
├── model/<chip>/<package>/                # 编译后的模型包
├── conversion/                            # 导出脚本与编译配置
├── benchmarks/<chip>/<package>/<task>.md  # 逐包测试报告
├── runtime/{common,cpp,python}/           # Python 与 C++ 示例、公共头文件
├── evaluator/                             # 性能与精度评测说明
├── test_data/                             # 示例输入与参考输出
├── tools/                                 # zoo.py、校验 / 运行 / 测速脚本、bsnn_bench
```

## 快速开始

板端需要：libbsnnrt 0.13.0 与 PyBSNN，Python 3 及 numpy、opencv-python、PyYAML，C++ 示例需要 g++ / CMake。

在板端执行 `python3 -c "import pybsnn"` 检查依赖。若未安装，请从目标板系统镜像配套的 SDK 发布包获取匹配 Python ABI 和 libbsnnrt 的 wheel，复制到板端后执行以下命令。仓库不含 wheel。

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

```bash
# 板端，在仓库根目录执行（在 A1000 平台上使用 --chip a1000）
python3 tools/zoo.py list
sh tools/verify.sh --chip c1200 maptrv2
sh tools/run.sh maptrv2 --chip c1200
sh tools/benchmark.sh maptrv2 --chip c1200

# Python 示例（PyBSNN）
(cd runtime/python && python3 pybsnn_demo.py)

# C++ 示例（板端原生编译）
sh tools/build.sh
(cd runtime/cpp && bash run_demo.sh)
```

自行转换与编译模型见 [conversion/README_cn.md](./conversion/README_cn.md)。

## 许可

本仓库的代码与文档采用 MIT 许可，见 [LICENSE](./LICENSE)。

模型源自下列第三方项目与数据集，使用、再分发编译后的模型时须同时遵守其许可：

| 组件 | 来源 | 许可 |
|-|-|-|
| 模型代码与权重 | [hustvl/MapTR](https://github.com/hustvl/MapTR) | MIT |
| 训练数据 | [nuScenes (CC BY-NC-SA 4.0)](https://www.nuscenes.org/terms-of-use) | CC BY-NC-SA 4.0 |
