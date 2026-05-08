"""
05b_train_continue.py — 续跑未收敛模型
=======================================
从已有的 best checkpoint 继续阶段二训练。
跑完后自动合并结果到 model_comparison.json。

逻辑：
  1. 读取 model_comparison.json 获取已有历史
  2. 对指定模型加载 best_xxx.pth，全解冻续跑
  3. 新的 history 追加到已有 history 后面
  4. 合并保存，06_visualize 直接能用

用法：python 05b_train_continue.py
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


# ── 需要续跑的模型和额外 epoch 数 ────────────────────────────
CONTINUE_LIST = {
    "vit_b_16":       20,
    "resnet50":       20,
    "resnet34":       20,
    "densenet121":    20,
    "mobilenet_v3":   20,
    "efficientnet_b0":25,   # 还在明显上升，多跑几轮
    "shufflenet_v2":  30,   # 收敛最慢，多跑
}

# 这些已收敛或过拟合，不续跑：
# resnet18 (gap ok 但已 flat), googlenet (已 flat), vgg16 (过拟合 gap=7.6%)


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


def continue_single_model(model_name, extra_epochs, existing_result,
                           train_loader, val_loader, device, scaler):
    """从已有 checkpoint 续跑阶段二"""
    print(f"\n{'='*70}")
    print(f"  续跑: {model_name} (+{extra_epochs} epochs)")
    print(f"{'='*70}")

    ckpt_path = os.path.join(config.CKPT_DIR, f"best_{model_name}.pth")

    if not os.path.exists(ckpt_path):
        print(f"  ❌ 找不到 checkpoint: {ckpt_path}")
        return existing_result

    # 获取已有历史
    old_history = existing_result.get("history", [])
    last_epoch = old_history[-1]["epoch"] if old_history else 25
    old_best_acc = existing_result["best_val_acc"]
    old_best_epoch = existing_result["best_epoch"]

    print(f"  已有最优: val_acc={old_best_acc:.4f} @ epoch {old_best_epoch}")
    print(f"  将从 epoch {last_epoch+1} 续跑到 epoch {last_epoch+extra_epochs}")

    # 构建模型并加载 checkpoint
    model = get_model(model_name, config.NUM_CLASSES, config.PRETRAINED, freeze_backbone=False)
    model = model.to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    # 全解冻（加载的 checkpoint 可能有冻结状态）
    unfreeze_backbone(model)

    criterion = AsymmetricLossForSingleLabel(gamma_pos=0, gamma_neg=4)

    # 续跑用更低的 lr（因为已经训练过 25 epoch 了）
    param_groups = get_param_groups(
        model, model_name,
        bb_lr=config.PHASE2_BACKBONE_LR * 0.5,   # 比原来再低一半
        hd_lr=config.PHASE2_HEAD_LR * 0.5,
    )
    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=extra_epochs, eta_min=1e-8)

    best_val_acc = old_best_acc
    best_val_loss = existing_result.get("best_val_loss", float("inf"))
    best_epoch = old_best_epoch
    new_history = []
    patience = 0

    for epoch in range(1, extra_epochs + 1):
        global_epoch = last_epoch + epoch

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        new_history.append({
            "epoch": global_epoch, "phase": 3,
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

        print(f"    [{global_epoch:02d}] "
              f"train:{train_loss:.4f}/{train_acc:.4f}  "
              f"val:{val_loss:.4f}/{val_acc:.4f}  "
              f"bb:{bb_lr:.2e} hd:{hd_lr:.2e}{marker}")

        if patience >= config.EARLY_STOP_PATIENCE:
            print(f"    早停触发")
            break

    # 更新推理速度
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    inference_ms = measure_inference_speed(model, device, config.IMG_SIZE)

    # 合并历史
    merged_history = old_history + new_history

    improved = best_val_acc - old_best_acc
    print(f"\n  ✅ {model_name}: {old_best_acc:.4f} → {best_val_acc:.4f} "
          f"({'+'if improved>0 else ''}{improved:.4f})")

    updated_result = {
        "model": model_name,
        "params_M": existing_result["params_M"],
        "best_val_acc": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
        "best_epoch": best_epoch,
        "inference_ms": inference_ms,
        "history": merged_history,
    }

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return updated_result


def main():
    device = config.DEVICE
    scaler = GradScaler() if config.USE_AMP else None

    print(f"Device: {device}")
    print(f"AMP: {'ON' if scaler else 'OFF'}")
    print(f"续跑模型: {list(CONTINUE_LIST.keys())}")

    # 读取已有结果
    json_path = "model_comparison.json"
    if not os.path.exists(json_path):
        print(f"❌ 找不到 {json_path}，请先运行 05_train_contrast.py")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        all_results = json.load(f)

    # 建立索引
    result_map = {r["model"]: r for r in all_results}

    # 数据
    train_ds = PadDefectDataset(os.path.join(config.DATA_DIR, "train"), train=True, img_size=config.IMG_SIZE)
    val_ds = PadDefectDataset(os.path.join(config.DATA_DIR, "val"), train=False, img_size=config.IMG_SIZE)

    loader_kwargs = dict(
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
        prefetch_factor=config.PREFETCH_FACTOR, persistent_workers=config.PERSISTENT_WORKERS,
    ) if config.NUM_WORKERS > 0 else dict(num_workers=0)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, **loader_kwargs)
    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    # 逐模型续跑
    for model_name, extra_epochs in CONTINUE_LIST.items():
        if model_name not in result_map:
            print(f"\n  ⚠️ {model_name} 不在已有结果中，跳过")
            continue

        updated = continue_single_model(
            model_name, extra_epochs, result_map[model_name],
            train_loader, val_loader, device, scaler
        )
        result_map[model_name] = updated

        # 每跑完一个就保存
        merged_list = list(result_map.values())
        merged_sorted = sorted(merged_list, key=lambda x: x["best_val_acc"], reverse=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(merged_sorted, f, indent=2, ensure_ascii=False)
        print(f"  💾 已保存到 {json_path}")

    # 最终排行榜
    final = sorted(result_map.values(), key=lambda x: x["best_val_acc"], reverse=True)

    print(f"\n\n{'='*70}")
    print(f"  📊 续跑后排行榜（含未续跑模型）")
    print(f"{'='*70}")
    print(f"{'排名':<4} {'模型':<18} {'Val Acc':<10} {'参数量':<10} {'总Epochs':<10} {'推理':<8}")
    print(f"{'-'*60}")
    for i, r in enumerate(final, 1):
        total_ep = r["history"][-1]["epoch"] if r.get("history") else "?"
        print(f"{i:<4} {r['model']:<18} {r['best_val_acc']:.4f}    "
              f"{r['params_M']:>6.2f}M     {total_ep:<10} {r['inference_ms']}ms")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    print(f"\n结果已合并保存: {json_path}")
    print(f"可视化: python 06_visualize_comparison.py")


if __name__ == "__main__":
    main()
