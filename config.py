'''
超参数配置：
集中管理 batch_size, 学习率, 图片尺寸, 跑在 mps 还是 cpu 上等设置。
'''

import torch

# ── 数据 ──────────────────────────────────────────────────────────────
RAW_DIR    = 'data/raw'
DATA_DIR   = 'data/processed'
IMG_SIZE   = 224
NUM_CLASSES = 7
TRAIN_RATIO = 0.8
SSIM_THRESHOLD = 0.95
RANDOM_SEED = 42

# ── 训练 ──────────────────────────────────────────────────────────────
MODEL_NAME  = 'resnet50'   # 'resnet18' | 'mobilenet_v3' | 'vgg16'
PRETRAINED  = True
BATCH_SIZE  = 256
WEIGHT_DECAY = 1e-4

# ── DataLoader 性能 ──────────────────────────────────────────────────
NUM_WORKERS = 16
PIN_MEMORY  = True
PREFETCH_FACTOR = 4
PERSISTENT_WORKERS = True

# 阶段一：预热分类头（backbone 冻结）
PHASE1_EPOCHS   = 10
PHASE1_HEAD_LR  = 1e-3
PHASE1_HEAD_ETA_MIN = 1e-5

# 阶段二：全网络微调（backbone 解冻）
PHASE2_EPOCHS   = 15
PHASE2_BACKBONE_LR      = 1e-5
PHASE2_BACKBONE_ETA_MIN  = 1e-7
PHASE2_HEAD_LR           = 1e-4
PHASE2_HEAD_ETA_MIN      = 1e-7
EARLY_STOP_PATIENCE = 7

# ── 设备：优先 MPS（Mac GPU），其次 CUDA，最后 CPU ─────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
else:
    DEVICE = torch.device('cpu')

USE_AMP = DEVICE.type == 'cuda'
USE_COMPILE = DEVICE.type == 'cuda'

# ── 保存 ──────────────────────────────────────────────────────────────
CKPT_DIR  = 'checkpoints'
BEST_CKPT = f'{CKPT_DIR}/best_{MODEL_NAME}.pth'
