# DCA 项目说明

## 环境说明

- conda 环境名：`dca`
- 项目根目录：`C:\Users\xiong\Desktop\DCA`
- **所有命令均在 PyCharm Terminal（已激活 dca 环境）中执行，工作目录为项目根目录**

激活环境：
```bash
conda activate dca
```

安装依赖（已安装可跳过）：
```bash
pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install timm decord numpy pandas pillow pyyaml matplotlib
```

---

## 项目结构

```text
DCA/
├── models/
│   ├── dca_attention.py        # DCA 注意力：因果路由 + 全特征值分支
│   └── dca_vit.py              # 使用 DCA block 的 ViT 主干
├── losses/
│   └── ico_loss.py             # ICO 损失：align、repel（已归一化）、DAG 正则
├── data/
│   ├── augmentations.py        # 单图增强与 ICO 成对增强
│   ├── video_dataset.py        # 视频帧对数据集
│   └── spurious_datasets.py    # Waterbirds / CelebA / NICO++ 数据集
├── training/
│   ├── trainer.py              # DCA 预训练主循环
│   └── utils.py                # 优化器、学习率、checkpoint 工具
├── evaluation/
│   ├── ood_eval.py             # ImageNet-A / R / Sketch / V2 评测
│   └── spurious_eval.py        # spurious benchmark 的 worst-group 评测
├── scripts/
│   ├── pretrain.py             # ICO 预训练入口
│   ├── finetune.py             # ImageNet 微调
│   ├── finetune_spurious.py    # Waterbirds / CelebA / NICO++ 微调或线性探测
│   ├── evaluate.py             # OOD + spurious 综合评测入口
│   ├── visualize.py            # attention、gate、PCA 可视化
│   └── run_ablations.py        # 消融实验入口
├── configs/
│   ├── vit_b16_kinetics.yaml          # 用 sample/video 快速测试（20个视频）
│   ├── vit_b16_kinetics_full.yaml     # 正式预训练（240k 视频，当前使用）
│   └── ablation_base.yaml
└── PROJECT_GUIDE.md
```

---

## 数据集路径

| 数据集 | 本地路径 | 状态 |
|--------|----------|------|
| Kinetics-400 训练集 | `F:/kinetics400/Kinetics-400/videos_train` | 已就绪 |
| Kinetics-400 验证集 | `F:/kinetics400/Kinetics-400/videos_val` | 已就绪 |
| ImageNet | 待下载后填写 | 未下载 |
| OOD 基准（A/R/Sketch/V2） | 待下载后填写 | 未下载 |
| Waterbirds | 待下载后填写 | 未下载 |
| CelebA | 待下载后填写 | 未下载 |
| NICO++ | 待下载后填写 | 未下载 |

---

## 推荐验证顺序

1. 在 Kinetics-400 上做 DCA + ICO 预训练（**当前正在进行**）
2. 在 ImageNet 上微调并评估 OOD 鲁棒性
3. 在 Waterbirds / CelebA / NICO++ 上做任务级微调
4. 生成可视化结果
5. 跑消融实验

---

## 运行命令

### 1. DCA 预训练（Kinetics-400 完整数据集）

**当前正在运行**，checkpoint 每 10 epoch 保存一次，位置：`./checkpoints/vit_b16_kinetics_full/`

首次启动：
```bash
python -u scripts/pretrain.py --config configs/vit_b16_kinetics_full.yaml
```

中断后恢复训练（填写实际 checkpoint 路径）：
```bash
python -u scripts/pretrain.py --config configs/vit_b16_kinetics_full.yaml --resume ./checkpoints/vit_b16_kinetics_full/dca_epoch0010.pt
```

用 sample 视频快速冒烟测试（20个视频，验证代码可用）：
```bash
python -u scripts/pretrain.py --config configs/vit_b16_kinetics.yaml
```

---

### 2. ImageNet 微调（需先完成预训练）

预训练完成后，checkpoint 路径为：
`./checkpoints/vit_b16_kinetics_full/dca_epochXXXX_final.pt`

线性探测（推荐先跑）：
```bash
python -u scripts/finetune.py \
  --checkpoint ./checkpoints/vit_b16_kinetics_full/dca_epochXXXX_final.pt \
  --imagenet_root D:/imagenet \
  --model_name vit_base_patch16_224 \
  --mode linear_probe \
  --epochs 30
```

全量微调：
```bash
python -u scripts/finetune.py \
  --checkpoint ./checkpoints/vit_b16_kinetics_full/dca_epochXXXX_final.pt \
  --imagenet_root D:/imagenet \
  --model_name vit_base_patch16_224 \
  --mode full \
  --epochs 100
```

> 注意：`--imagenet_root` 需要下载 ImageNet 后替换为实际路径，目录结构要求：
> ```
> imagenet/
> ├── train/class_x/xxx.JPEG
> └── val/class_x/yyy.JPEG
> ```

---

### 3. 评估 ImageNet OOD 鲁棒性

```bash
python -u scripts/evaluate.py \
  --checkpoint ./checkpoints/imagenet_best.pt \
  --model_name vit_base_patch16_224 \
  --num_classes 1000 \
  --imagenet_val D:/imagenet/val \
  --ood_root D:/ood_benchmarks \
  --output_csv ./results_ood.csv
```

> OOD 数据集目录结构要求：
> ```
> D:/ood_benchmarks/
> ├── imagenet-a/
> ├── imagenet-r/
> ├── imagenet-sketch/
> └── imagenet-v2/
> ```

---

### 4. Spurious Benchmark 任务级微调

#### Waterbirds 线性探测
```bash
python -u scripts/finetune_spurious.py \
  --checkpoint ./checkpoints/vit_b16_kinetics_full/dca_epochXXXX_final.pt \
  --benchmark waterbirds \
  --data_root D:/spurious/waterbirds \
  --model_name vit_base_patch16_224 \
  --mode linear_probe \
  --epochs 30 \
  --output_dir ./checkpoints/waterbirds_lp
```

#### CelebA 全量微调
```bash
python -u scripts/finetune_spurious.py \
  --checkpoint ./checkpoints/vit_b16_kinetics_full/dca_epochXXXX_final.pt \
  --benchmark celeba \
  --data_root D:/spurious/celeba \
  --model_name vit_base_patch16_224 \
  --mode full \
  --target_attr Blond_Hair \
  --spurious_attr Male \
  --epochs 30 \
  --output_dir ./checkpoints/celeba_full
```

#### NICO++ 全量微调
```bash
python -u scripts/finetune_spurious.py \
  --checkpoint ./checkpoints/vit_b16_kinetics_full/dca_epochXXXX_final.pt \
  --benchmark nico \
  --data_root D:/spurious/nico \
  --model_name vit_base_patch16_224 \
  --mode full \
  --epochs 30 \
  --output_dir ./checkpoints/nico_full
```

> Waterbirds 目录结构要求：
> ```
> D:/spurious/waterbirds/
> └── waterbird_complete95_forest2water2/
>     ├── metadata.csv
>     └── ...
> ```

---

### 5. 评估 Spurious Benchmark

> 注意：这里用的 checkpoint 必须是对应 benchmark 微调后的，不能直接用 ImageNet 的 1000 类头去评测。

Waterbirds：
```bash
python -u scripts/evaluate.py \
  --checkpoint ./checkpoints/waterbirds_lp/waterbirds_linear_probe_best.pt \
  --model_name vit_base_patch16_224 \
  --num_classes 2 \
  --spurious_root D:/spurious/waterbirds
```

CelebA：
```bash
python -u scripts/evaluate.py \
  --checkpoint ./checkpoints/celeba_full/celeba_full_best.pt \
  --model_name vit_base_patch16_224 \
  --num_classes 2 \
  --spurious_root D:/spurious/celeba \
  --target_attr Blond_Hair \
  --spurious_attr Male
```

NICO++（需填写实际类别数）：
```bash
python -u scripts/evaluate.py \
  --checkpoint ./checkpoints/nico_full/nico_full_best.pt \
  --model_name vit_base_patch16_224 \
  --num_classes 60 \
  --spurious_root D:/spurious/nico
```

---

### 6. 可视化（attention、gate、PCA）

用 ImageNet 微调后的 checkpoint：
```bash
python -u scripts/visualize.py \
  --checkpoint ./checkpoints/imagenet_best.pt \
  --model_name vit_base_patch16_224 \
  --imagenet_val D:/imagenet/val \
  --output_dir ./figures
```

指定自定义图片：
```bash
python -u scripts/visualize.py \
  --checkpoint ./checkpoints/imagenet_best.pt \
  --model_name vit_base_patch16_224 \
  --image_paths C:/path/to/img1.jpg C:/path/to/img2.jpg \
  --output_dir ./figures
```

---

### 7. 消融实验

```bash
python -u scripts/run_ablations.py \
  --config ./configs/ablation_base.yaml \
  --video_root F:/kinetics400/Kinetics-400/videos_train \
  --eval_root D:/ood_benchmarks \
  --output_dir ./checkpoints/ablations
```

> 消融产生的预训练 checkpoint 需配合 `finetune_spurious.py` 做 spurious benchmark 验证。

---

### 8. 快速自检（编译所有模块）

```bash
python -m compileall ./models ./losses ./training ./scripts ./evaluation ./data ./ablations
```

---

## 当前预训练配置（configs/vit_b16_kinetics_full.yaml）

| 参数 | 值 |
|------|-----|
| 模型 | ViT-B/16（85.8M 参数） |
| 数据集 | Kinetics-400（240,436 视频） |
| Epochs | 100（每 10 epoch 保存一次） |
| Batch size | 32 |
| Base LR | 1e-4（含 10 epoch warmup） |
| lambda_align | 1.0 |
| lambda_repel | 0.2（修复发散后调整） |
| AMP | bfloat16 |
| GPU | RTX 2080 Ti 11GB |
| 每 epoch 耗时 | 约 5.7 小时 |

---

## 已知修复记录

### ICO Loss 发散修复（2026-04-19）

**问题**：训练约 36000 步（Epoch 5）时 `L_repel` 爆炸到 -425，损失发散。

**原因**：`L_repel = -‖f_s_t - f_s_tp‖²` 对特征幅度无上限约束，warmup 后期 LR 升高时触发正反馈。

**修复**：`losses/ico_loss.py` 中在计算 align/repel 前对特征做 `F.normalize()`，将损失值限制在有界范围内。同时将 `lambda_repel` 从 0.5 调整为 0.2。
