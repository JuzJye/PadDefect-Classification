"""
05c_train_attention.py — 注意力机制对比实验（独立章节）
=====================================================
对照实验：ResNet50（基线） vs ResNet50+CBAM（改进，跳过一阶段 直接进入二阶段）
两个模型都从头训练，保证公平对比。

结果存到独立文件 attention_comparison.json
与 model_comparison.json 互不干扰。

用法：python 05c_train_attention.py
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


# ── 对照实验：基线 vs 改进 ────────────────────────────────────
EXPERIMENT = [
    {"name": "resnet50",      "label": "ResNet50 (基线)"},
    {"name": "resnet50_cbam", "label": "ResNet50 + CBAM"},
]

OUTPUT_FILE = "attention_comparison.json"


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


def train_single_model(model_name, display_label, train_loader, val_loader, device, scaler):
    """训练逻辑与 05_train_contrast.py 完全一致"""
    print(f"\n{'='*70}")
    print(f"  {display_label}")
    print(f"{'='*70}")

    ckpt_path = os.path.join(config.CKPT_DIR, f"attn_{model_name}.pth")

    skip_phase1 = model_name == "resnet50_cbam"
    model = get_model(
        model_name,
        config.NUM_CLASSES,
        config.PRETRAINED,
        freeze_backbone=not skip_phase1,
    )
    model = model.to(device)
    total_params = count_parameters(model)
    print(f"  参数量: {total_params/1e6:.2f}M  |  AMP: {'ON' if scaler else 'OFF'}")

    criterion = AsymmetricLossForSingleLabel(gamma_pos=0, gamma_neg=4)
    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_epoch = 0
    train_history = []
    # 覆盖全局配置，针对注意力机制实验增加 epoch 数
    phase2_epochs = 40 
    phase1_epochs = 0 if skip_phase1 else config.PHASE1_EPOCHS
    total_epochs = phase1_epochs + phase2_epochs

    if not skip_phase1:
        # ══ 阶段一：冻结 backbone ════════════════════════════════
        print(f"  ❄️  阶段一：冻结 backbone ({phase1_epochs} epochs)")

        head_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [{"params": head_params, "lr": config.PHASE1_HEAD_LR}],
            weight_decay=config.WEIGHT_DECAY,
        )
        scheduler = CosineAnnealingLR(
            optimizer, T_max=phase1_epochs, eta_min=config.PHASE1_HEAD_ETA_MIN,
        )

        for epoch in range(1, phase1_epochs + 1):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            train_history.append({
                "epoch": epoch, "phase": 1,
                "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4),
            })

            marker = ""
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_epoch = epoch
                torch.save(model.state_dict(), ckpt_path)
                marker = " *"

            lr_now = optimizer.param_groups[0]["lr"]
            print(f"    [{epoch:02d}/{total_epochs}] "
                  f"train:{train_loss:.4f}/{train_acc:.4f}  "
                  f"val:{val_loss:.4f}/{val_acc:.4f}  "
                  f"lr:{lr_now:.2e}{marker}")
    else:
        print("  ⏭️  跳过阶段一：resnet50_cbam 直接进入阶段二")

    # ══ 阶段二：全网络微调 ═══════════════════════════════════
    print(f"  🔓 阶段二：全网络微调 ({phase2_epochs} epochs)")

    if not skip_phase1:
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        unfreeze_backbone(model)

    param_groups = get_param_groups(model, model_name,
                                    bb_lr=config.PHASE2_BACKBONE_LR,
                                    hd_lr=config.PHASE2_HEAD_LR)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=phase2_epochs,
                                   eta_min=config.PHASE2_BACKBONE_ETA_MIN)

    patience = 0
    for epoch in range(1, phase2_epochs + 1):
        global_epoch = phase1_epochs + epoch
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
        "label": display_label,
        "params_M": round(total_params / 1e6, 2),
        "best_val_acc": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
        "best_epoch": best_epoch,
        "inference_ms": inference_ms,
        "history": train_history,
    }

    print(f"\n  ✅ {display_label}: best_val_acc={best_val_acc:.4f} @ epoch {best_epoch}")
    print(f"     参数量={total_params/1e6:.2f}M, 推理={inference_ms}ms")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main():
    device = config.DEVICE
    scaler = GradScaler() if config.USE_AMP else None

    print(f"Device: {device}")
    print(f"AMP: {'ON' if scaler else 'OFF'}")
    print(f"注意力对比实验: {[e['label'] for e in EXPERIMENT]}")

    train_ds = PadDefectDataset(os.path.join(config.DATA_DIR, "train"), train=True, img_size=config.IMG_SIZE)
    val_ds = PadDefectDataset(os.path.join(config.DATA_DIR, "val"), train=False, img_size=config.IMG_SIZE)

    loader_kwargs = dict(
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
        prefetch_factor=config.PREFETCH_FACTOR, persistent_workers=config.PERSISTENT_WORKERS,
    ) if config.NUM_WORKERS > 0 else dict(num_workers=0)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, **loader_kwargs)
    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    os.makedirs(config.CKPT_DIR, exist_ok=True)

    all_results = []
    for exp in EXPERIMENT:
        result = train_single_model(exp["name"], exp["label"],
                                     train_loader, val_loader, device, scaler)
        if result:
            all_results.append(result)
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)

    # ── 对比报告 ──────────────────────────────────────────────
    print(f"\n\n{'='*70}")
    print(f"  📊 注意力机制对比实验结果")
    print(f"{'='*70}")

    baseline = next((r for r in all_results if r["model"] == "resnet50"), None)
    improved = next((r for r in all_results if r["model"] == "resnet50_cbam"), None)

    if baseline and improved:
        delta_acc = improved["best_val_acc"] - baseline["best_val_acc"]
        delta_params = improved["params_M"] - baseline["params_M"]
        delta_speed = improved["inference_ms"] - baseline["inference_ms"]

        print(f"\n  {'指标':<16} {'ResNet50 (基线)':<18} {'ResNet50+CBAM':<18} {'差异':<12}")
        print(f"  {'-'*64}")
        print(f"  {'Val Accuracy':<16} {baseline['best_val_acc']:.4f}            "
              f"{improved['best_val_acc']:.4f}            "
              f"{'+'if delta_acc>=0 else ''}{delta_acc:.4f}")
        print(f"  {'参数量':<16} {baseline['params_M']:.2f}M             "
              f"{improved['params_M']:.2f}M             "
              f"+{delta_params:.2f}M")
        print(f"  {'推理速度':<16} {baseline['inference_ms']}ms            "
              f"{improved['inference_ms']}ms            "
              f"{'+'if delta_speed>=0 else ''}{delta_speed:.2f}ms")
        print(f"  {'最优 Epoch':<16} {baseline['best_epoch']}                "
              f"{improved['best_epoch']}")

        if delta_acc > 0:
            print(f"\n  ✅ CBAM 带来 +{delta_acc*100:.2f}% 的准确率提升，"
                  f"仅增加 {delta_params:.2f}M 参数")
        else:
            print(f"\n  ⚠️ CBAM 未带来提升（{delta_acc*100:.2f}%），"
                  f"可能需要调整插入位置或超参")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n  结果已保存: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
