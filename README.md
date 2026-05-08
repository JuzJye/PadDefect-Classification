# 焊盘缺陷分类 (PadDefect-Classification)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

基于深度学习的 PCB 焊盘缺陷多分类项目，支持 11 种骨干网络横向对比，集成数据清洗、两阶段微调、非对称损失等工程实践。

---

## 项目亮点

| 特性 | 说明 |
|------|------|
| **11 种模型对比** | ResNet-18/34/50、VGG-16、MobileNet-V3、EfficientNet-B0、DenseNet-121、GoogLeNet、ShuffleNet-V2、ViT-B/16、ResNet50+CBAM |
| **非对称损失函数 (ASL)** | 自定义损失，无需手动调权重即可应对 161:1 极端类别不平衡 |
| **两阶段微调** | 阶段一冻结 backbone 快速收敛，阶段二分离学习率精细调优 |
| **CBAM 注意力机制** | 通道注意力 + 空间注意力串联，嵌入 ResNet-50 验证效果 |
| **完整数据清洗流程** | MD5 精确去重 → SSIM 近似去重 → 高 Loss 错标筛查 → train/val 泄漏检测 |

---

## 数据集

共 **7 个缺陷类别**，6,718 张 256×256 BMP 图像：

| 类别 | 含义 | 数量 | 占比 |
|------|------|------|------|
| OK   | 合格品 | 4,515 | 67.2% |
| HDZ  | 焊盘划伤 | 711 | 10.6% |
| XH3  | 锡浮 | 640 | 9.5% |
| XH1  | 少锡 | 464 | 6.9% |
| XH2  | 锡球 | 298 | 4.4% |
| PW   | 偏位 | 62 | 0.9% |
| CX   | 擦伤 | 28 | 0.4% |

> 不平衡比最高达 161:1（OK vs CX），通过 ASL 损失处理，无需过采样。

---

## 目录结构

```
PadDefect-Classification/
├── core/
│   ├── model.py          # 模型定义（11 种架构 + CBAM 注意力）
│   ├── dataset.py        # 数据加载与增强
│   └── loss.py           # 非对称损失函数 (ASL)
├── config.py             # 集中超参配置
│
├── 01_dedup.py               # 数据去重（MD5 + SSIM）
├── 02a_find_noisy_labels.py  # 检测错标样本
├── 02b_auto_clean.py         # 自动清理错标
├── 03a_data_split.py         # 数据集划分（80:20）
├── 03b_check_leakage.py      # train/val 泄漏检测
├── 04_train.py               # 单模型训练
├── 05_train_contrast.py      # 多模型横向对比训练
├── 05b_train_continue.py     # 续跑未收敛模型
├── 05c_train_attention.py    # CBAM 注意力对比实验
├── 05_evaluate.py            # 评估（混淆矩阵 + 分类报告）
├── 06_visualize_comparison.py # 生成 HTML 对比报告
├── remove_mac_metadata.py    # 清除 macOS 元数据文件
│
├── model_comparison.json         # 多模型对比结果
├── attention_comparison.json     # 注意力机制对比结果
├── model_comparison_report.html  # 可视化 HTML 报告
├── confusion_matrix.png          # 混淆矩阵
├── leakage_report.csv            # 数据泄漏检测报告
│
├── requirements.txt
└── README.md
```

> `data/`（约 1 GB）和 `checkpoints/`（约 1.1 GB）不纳入版本控制，请自行准备数据。

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据

将原始图像按类别放入 `data/raw/`，目录结构如下：

```
data/raw/
├── CX/
├── HDZ/
├── OK/
├── PW/
├── XH1/
├── XH2/
└── XH3/
```

### 3. 配置超参

编辑 `config.py`，主要参数：

```python
MODEL_NAME = 'resnet50'   # 选择模型
BATCH_SIZE = 256
IMG_SIZE   = 224
```

### 4. 运行训练

```bash
python 04_train.py
```

---

## 完整数据处理流程

按以下顺序执行脚本（从原始数据到训练完成）：

```
01_dedup.py              ← MD5 + SSIM 双轮去重
  ↓
02a_find_noisy_labels.py ← 高 Loss 筛查疑似错标（Top-300）
  ↓
02b_auto_clean.py        ← 自动将错标移入 trash/（可恢复）
  ↓
03a_data_split.py        ← 80:20 划分 train/val
  ↓
03b_check_leakage.py     ← 检测 train-val 重叠样本
  ↓
04_train.py              ← 单模型两阶段训练
  ↓
05_train_contrast.py     ← 11 个模型统一条件横向对比
  ↓
05_evaluate.py           ← 混淆矩阵 + 分类报告
  ↓
06_visualize_comparison.py ← 生成 HTML 可视化报告
```

---

## 实验结果

在验证集（1,320 张）上的准确率排行：

| 排名 | 模型 | Val Accuracy | 参数量 |
|------|------|-------------|--------|
| 1 | ViT-B/16 | **95.45%** | 86M |
| 2 | ResNet-50 | 94.66% | 25M |
| 3 | ResNet-34 | 93.73% | 21M |
| 4 | DenseNet-121 | 92.58% | 8M |
| 5 | VGG-16 | 92.19% | 138M |

> 完整排行及训练曲线见 `model_comparison_report.html`。

---

## 核心技术细节

### 非对称损失函数（ASL）

针对极端类别不平衡设计：

- **正样本**：`-log(p)`，无 focusing 衰减（γ₊ = 0）
- **负样本**：`-log(1-p) × pᵞ`，强 focusing（γ₋ = 4）

高置信度的负样本（模型把 CX 错判为 OK 且置信度极高）梯度被压制，使模型自动聚焦少数类。

### 两阶段微调

| 阶段 | 操作 | Epochs | 学习率 |
|------|------|--------|--------|
| 阶段一 | 冻结 backbone，仅训练分类头 | 10 | 1e-3 → 1e-5（余弦退火） |
| 阶段二 | 解冻全网络，分离学习率 | 15 | backbone: 1e-5 / head: 1e-4 |

早停机制（patience = 7）防止过拟合。

### CBAM 注意力机制

在 ResNet-50 的 Layer4 输出后串联：
1. **通道注意力**：GlobalAvgPool + GlobalMaxPool → MLP → Sigmoid → 加权各通道
2. **空间注意力**：沿通道 AvgPool + MaxPool → Conv → Sigmoid → 加权各位置

---

## 运行环境

- Python 3.8+
- PyTorch 2.0+（支持 CUDA / MPS / CPU 自动检测）
- 训练建议使用 GPU，MPS（Apple Silicon）也受支持
