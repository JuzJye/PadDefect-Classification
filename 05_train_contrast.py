"""
05_train_contrast.py — 多模型横向对比（修正版）
================================================
与 04_train.py 逻辑完全一致 + AMP 加速 + 阶段二加载 best ckpt

修正清单：
  1. 导入对齐 model.py: get_model, get_param_groups, unfreeze_backbone
  2. 阶段二开始时加载阶段一 best checkpoint（之前遗漏）
  3. AMP 自动混合精度（CUDA 自动启用，MPS/CPU 自动跳过）
  4. DataLoader 使用 config 高性能参数

用法：python 05_train_contrast.py
结果：model_comparison.json
"""

import os
import json
import time
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

import config
from core.dataset import PadDefectDataset
from core.model import get_model, get_param_groups, unfreeze_backbone
from core.loss import AsymmetricLossForSingleLabel


MODEL_LIST = [
    "resnet18",
    "resnet34",
    "resnet50",
    "googlenet",
    "mobilenet_v3",
    "shufflenet_v2",
    "efficientnet_b0",
    "densenet121",
    "vgg16",
    "vit_b_16",
]


# ── 训练 & 评估（与 04_train.py 完全一致）─────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss, correct = 0.0, 0
    use_amp = scaler is not None

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        if use_amp:
            with autocast():
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()

    n = len(loader.dataset)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct = 0.0, 0
    use_amp = device.type == "cuda"

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        if use_amp:
            with autocast():
                outputs = model(imgs)
                loss = criterion(outputs, labels)
        else:
            outputs = model(imgs)
            loss = criterion(outputs, labels)
        total_loss += loss.item() * imgs.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()

    n = len(loader.dataset)
    return total_loss / n, correct / n


# ── 工具函数 ─────────────────────────────────────────────────

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def measure_inference_speed(model, device, img_size=224, n_runs=50):
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size).to(device)
    with torch.no_grad():
        for _ in range(10):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return round((time.perf_counter() - start) / n_runs * 1000, 2)


# ── 单模型训练（逻辑与 04_train.py 完全一致）──────────────────

def train_single_model(model_name, train_loader, val_loader, device, scaler):
    print(f"\n{'='*70}")
    print(f"  模型: {model_name}")
    print(f"{'='*70}")

    ckpt_path = os.path.join(config.CKPT_DIR, f"best_{model_name}.pth")

    try:
        model = get_model(model_name, config.NUM_CLASSES, config.PRETRAINED, freeze_backbone=True)
    except Exception as e:
        print(f"  ❌ 模型加载失败: {e}")
        return None

    model = model.to(device)
    total_params = count_parameters(model)
    print(f"  参数量: {total_params/1e6:.2f}M" +
          ("  |  AMP: ON" if scaler else "  |  AMP: OFF"))

    criterion = AsymmetricLossForSingleLabel(gamma_pos=0, gamma_neg=4)
    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_epoch = 0
    train_history = []
    total_epochs = config.PHASE1_EPOCHS + config.PHASE2_EPOCHS

    # ══ 阶段一：预热分类头（backbone 冻结）════════════════════
    print(f"  ❄️  阶段一：冻结 backbone ({config.PHASE1_EPOCHS} epochs)")

    head_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": config.PHASE1_HEAD_LR}],
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=config.PHASE1_EPOCHS, eta_min=config.PHASE1_HEAD_ETA_MIN,
    )

    for epoch in range(1, config.PHASE1_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        train_history.append({
            "epoch": epoch, "phase": 1,
            "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4),
        })

        lr_now = optimizer.param_groups[0]["lr"]
        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)
            marker = " *"

        print(f"    [{epoch:02d}/{total_epochs}] "
              f"train:{train_loss:.4f}/{train_acc:.4f}  "
              f"val:{val_loss:.4f}/{val_acc:.4f}  "
              f"lr:{lr_now:.2e}{marker}")

    # ══ 阶段二：全网络微调（解冻 + 分层 lr + 早停）════════════
    print(f"  🔓 阶段二：全网络微调 ({config.PHASE2_EPOCHS} epochs)")

    # 关键：加载阶段一 best checkpoint 作为阶段二起点
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    unfreeze_backbone(model)

    param_groups = get_param_groups(
        model, model_name,
        bb_lr=config.PHASE2_BACKBONE_LR,
        hd_lr=config.PHASE2_HEAD_LR,
    )
    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(
        optimizer, T_max=config.PHASE2_EPOCHS, eta_min=config.PHASE2_BACKBONE_ETA_MIN,
    )

    patience = 0
    for epoch in range(1, config.PHASE2_EPOCHS + 1):
        global_epoch = config.PHASE1_EPOCHS + epoch

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        train_history.append({
            "epoch": global_epoch, "phase": 2,
            "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4),
        })

        bb_lr = optimizer.param_groups[0]["lr"]
        hd_lr = optimizer.param_groups[1]["lr"]
        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = global_epoch
            patience = 0
            torch.save(model.state_dict(), ckpt_path)
            marker = " *"
        else:
            patience += 1

        print(f"    [{global_epoch:02d}/{total_epochs}] "
              f"train:{train_loss:.4f}/{train_acc:.4f}  "
              f"val:{val_loss:.4f}/{val_acc:.4f}  "
              f"bb:{bb_lr:.2e} hd:{hd_lr:.2e}{marker}")

        if patience >= config.EARLY_STOP_PATIENCE:
            print(f"    早停触发")
            break

    # ── 推理速度 ──────────────────────────────────────────────
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    inference_ms = measure_inference_speed(model, device, config.IMG_SIZE)

    result = {
        "model": model_name,
        "params_M": round(total_params / 1e6, 2),
        "best_val_acc": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
        "best_epoch": best_epoch,
        "inference_ms": inference_ms,
        "history": train_history,
    }

    print(f"\n  ✅ {model_name}: best_val_acc={best_val_acc:.4f} @ epoch {best_epoch}")
    print(f"     参数量={total_params/1e6:.2f}M, 推理={inference_ms}ms")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


# ── 主函数 ────────────────────────────────────────────────────

def main():
    device = config.DEVICE
    scaler = GradScaler() if config.USE_AMP else None

    print(f"Device: {device}")
    print(f"AMP: {'ON' if scaler else 'OFF'}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"对比模型: {MODEL_LIST}")

    train_ds = PadDefectDataset(
        os.path.join(config.DATA_DIR, "train"), train=True, img_size=config.IMG_SIZE
    )
    val_ds = PadDefectDataset(
        os.path.join(config.DATA_DIR, "val"), train=False, img_size=config.IMG_SIZE
    )

    loader_kwargs = dict(
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
        prefetch_factor=config.PREFETCH_FACTOR, persistent_workers=config.PERSISTENT_WORKERS,
    ) if config.NUM_WORKERS > 0 else dict(num_workers=0)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, **loader_kwargs)
    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    os.makedirs(config.CKPT_DIR, exist_ok=True)

    all_results = []
    for model_name in MODEL_LIST:
        result = train_single_model(model_name, train_loader, val_loader, device, scaler)
        if result:
            all_results.append(result)
            with open("model_comparison.json", "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)

    sorted_results = sorted(all_results, key=lambda x: x["best_val_acc"], reverse=True)

    print(f"\n\n{'='*70}")
    print(f"  📊 模型横向对比排行榜")
    print(f"{'='*70}")
    print(f"{'排名':<4} {'模型':<18} {'Val Acc':<10} {'参数量':<10} {'推理(ms)':<10}")
    print(f"{'-'*56}")
    for i, r in enumerate(sorted_results, 1):
        print(f"{i:<4} {r['model']:<18} {r['best_val_acc']:.4f}    "
              f"{r['params_M']:>6.2f}M     {r['inference_ms']:>6.2f}ms")

    with open("model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(sorted_results, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存: model_comparison.json")


if __name__ == "__main__":
    main()
