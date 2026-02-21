# SparseR-CNN Jittor 实现

本目录包含 [SparseR-CNN](https://arxiv.org/abs/2011.12450) 目标检测算法的 Jittor 框架纯净实现。

## 项目特点
- **全框架迁移**：完全剥离了 `torch` 和 `torchvision` 依赖，采用 Jittor 原生算子。
- **动态头（Dynamic Head）**：实现了论文核心的动态交互卷积与多头注意力。
- **匈牙利匹配（Hungarian Matcher）**：集成了基于 Scipy 的最优二分图匹配算法。
- **数值稳定性**：针对分类与回归 Loss 进行了数值稳定性优化（Log-Softmax、GIoU 保护等）。
- **GPU 加速**：支持 Jittor 的一键 GPU 切换训练。

## 目录结构
```text
sparsercnn_jittor/
├── config.py           # 配置文件类，定义超参数、Loss 权重与网络结构
├── data_jittor.py      # 数据加载器，支持标准 PASCAL VOC 数据集格式
├── detector_jittor.py  # 主模型结构，处理 Backbone 特征提取与 ROI 处理
├── head_jittor.py      # 动态头、多头注意力与 ROI Pooling 回退机制实现
├── loss_jittor.py      # 匈牙利匹配器与训练 Loss 准则
└── util/
    └── box_ops.py      # 边界框转换 (xyxy/cxcywh)、IOU 与 GIoU 计算工具
```

## 环境依赖
- Python 3.8+
- [Jittor](https://github.com/Jittor/jittor) (建议 1.3.10+)
- Scipy (用于匈牙利匹配)
- PIL, Numpy

```bash
pip install scipy pillow numpy
```

## 快速开始

### 1. 数据准备
请确保你的数据目录符合 PASCAL VOC 格式：
```text
data/VOCdevkit/VOC2007/
├── Annotations/
├── ImageSets/
└── JPEGImages/
```

### 2. 开始训练
使用 `train_jittor.py` 启动训练（推荐在 WSL2 下使用 Bash 运行）：

```bash
python train_jittor.py \
  --data-root data/VOCtrainval_06-Nov-2007 \
  --batch-size 4 \
  --gpu 1 \
  --epochs 10 \
  --output-dir outputs_jittor
```

### 3. 参数说明
- `--gpu`: 是否使用 GPU (1 表示开启，0 表示 CPU 模式)。
- `--num-proposals`: 初始 Proposal Box 的数量（默认为 100）。
- `--lr`: 初始学习率（默认为 5e-4）。

## 技术细节
- **ROI Pooling**: 针对某些系统环境下 Jittor 的 C++ 编译器崩溃问题，本项目在 `head_jittor.py` 中实现了一套基于纯 Python 索引和插值的回退机制（Fallback Mechanism），确保在不同显卡/系统架构下的稳定性。
- **Loss 计算**: 针对推理过程中可能产生的负 Loss 进行了 Relu 截断和概率 Clamp 保护，有效防止梯度爆炸。
