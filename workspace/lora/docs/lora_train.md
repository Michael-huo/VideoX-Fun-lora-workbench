# LoRA Train Mainline

本说明对应当前仓库里的正式 LoRA 训练主线。前一阶段的 smoke test 已完成，相关工作流已经整理到正式命名，不再保留 `smoke`、`v1`、`v2` 这类临时字样。

## 当前主入口

- 数据制作脚本：`workspace/lora/scripts/build_lora_dataset.py`
- 数据制作配置：`workspace/lora/configs/ncd_rooster_2020-03-10-10-39-18_1_train.json`
- 训练启动脚本：`workspace/lora/scripts/train_lora.sh`
- 核心训练入口：`scripts/wan2.2_fun/train_lora.py`

## 目录分工

### 1. 原生平台层

以下目录属于 VideoX-Fun 原生平台层，本轮不改核心训练逻辑：

- `config/`
- `models/`
- `scripts/` 中原生核心训练脚本
- `videox_fun/`

### 2. 运行资产层

这些目录承载当前主线运行时产物：

- `datasets/lora_train/`
- `outputs/lora/train/`
- `models/Diffusion_Transformer/Wan2.2-Fun-5B-InP/`

### 3. LoRA 工作空间

这些目录承载我方会持续迭代的 LoRA 工作流资产：

- `workspace/lora/configs/`
- `workspace/lora/docs/`
- `workspace/lora/reports/`
- `workspace/lora/scripts/`

## 数据集目录约定

```text
datasets/lora_train/
├── train/
├── val/
├── test/
├── train_metadata.json
├── train_metadata.sample.json
├── val_metadata.sample.json
└── test_metadata.sample.json
```

说明：

- 训练时实际使用 `--train_data_dir` 和 `--train_data_meta`
- `train_metadata.json` 是数据制作脚本导出的真实训练 metadata
- `*_metadata.sample.json` 保留为目录模板，不作为长期主训练入口

## metadata 最小格式

训练 metadata 维持当前 VideoX-Fun 约定，最小字段为：

- `file_path`
- `text`
- `type`

视频样本应显式写成 `"type": "video"`。

## 数据制作

配置检查：

```sh
/usr/bin/python3 workspace/lora/scripts/build_lora_dataset.py \
  --config workspace/lora/configs/ncd_rooster_2020-03-10-10-39-18_1_train.json \
  --check-config
```

实际导出：

```sh
/usr/bin/python3 workspace/lora/scripts/build_lora_dataset.py \
  --config workspace/lora/configs/ncd_rooster_2020-03-10-10-39-18_1_train.json
```

输出目录：

- `datasets/lora_train/train/`
- `datasets/lora_train/train_metadata.json`
- `datasets/lora_train/export_report.json`

补充说明：

- 当前导出器按人工 clip 列表导出 MP4，不做自动切段或自动 caption
- 当前只支持 `dataset_name = ncd`
- 当前机器建议使用 `/usr/bin/python3`，以避免默认 `python` 环境里的 `rosbag/cv2` 依赖冲突
- 如需长期归档某次报告，可手工复制到 `workspace/lora/reports/`

## 训练启动

主线训练脚本：

- `workspace/lora/scripts/train_lora.sh`

默认值已经对齐正式主线：

- `DATASET_NAME=datasets/lora_train`
- `DATASET_META_NAME=datasets/lora_train/train_metadata.json`
- `OUTPUT_DIR=outputs/lora/train`

示例：

```sh
bash workspace/lora/scripts/train_lora.sh
```

该脚本只是主线本地包装，实际仍调用 `scripts/wan2.2_fun/train_lora.py`，不改动核心训练逻辑。核心参数继续对齐 `Wan2.2-Fun-5B-InP` 的现有训练入口：

- `--config_path="config/wan2.2/wan_civitai_5b.yaml"`
- `--boundary_type="full"`
- `--train_mode="inpaint"`
- `--video_sample_n_frames=81`
- `--rank=64`
- `--network_alpha=32`

## 状态说明

- smoke test 已完成
- 当前仓库已进入正式 LoRA 训练主线
- 后续这一条线在 `workspace/lora/` 下持续迭代，不再保留 smoke 命名
