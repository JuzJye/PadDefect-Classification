"""
04_train.py — 单模型训练（修正版）
==================================
修正：1. 导入对齐 model.py 实际导出
      2. 阶段二加载阶段一 best checkpoint
      3. 新增 AMP 自动混合精度
"""

import os
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

import config
from core.dataset import PadDefectDataset
from core.model import get_model, get_param_groups, unfreeze_backbone
from core.loss import AsymmetricLossForSingleLabel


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
    use_amp = device.type == 'cuda'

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


def main():
    device = config.DEVICE
    print(f'Device: {device}')

    train_ds = PadDefectDataset(os.path.join(config.DATA_DIR, 'train'), train=True, img_size=config.IMG_SIZE)
    val_ds = PadDefectDataset(os.path.join(config.DATA_DIR, 'val'), train=False, img_size=config.IMG_SIZE)

    loader_kwargs = dict(num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
                         prefetch_factor=config.PREFETCH_FACTOR, persistent_workers=config.PERSISTENT_WORKERS) \
                    if config.NUM_WORKERS > 0 else dict(num_workers=0)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, **loader_kwargs)
    print(f'Train: {len(train_ds)} samples  |  Val: {len(val_ds)} samples')

    model = get_model(config.MODEL_NAME, config.NUM_CLASSES, config.PRETRAINED, freeze_backbone=True)
    model = model.to(device)

    criterion = AsymmetricLossForSingleLabel(gamma_pos=0, gamma_neg=4)
    scaler = GradScaler() if config.USE_AMP else None
    if scaler:
        print('AMP 已启用')

    os.makedirs(config.CKPT_DIR, exist_ok=True)
    best_acc = 0.0
    total_epochs = config.PHASE1_EPOCHS + config.PHASE2_EPOCHS

    # ══ 阶段一：预热分类头 ═══════════════════════════════════
    print(f'\n{"="*60}\n阶段一：预热分类头 (backbone 冻结)\n{"="*60}')

    head_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{'params': head_params, 'lr': config.PHASE1_HEAD_LR}],
                                  weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.PHASE1_EPOCHS, eta_min=config.PHASE1_HEAD_ETA_MIN)

    for epoch in range(1, config.PHASE1_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        lr_now = optimizer.param_groups[0]['lr']
        print(f'Epoch [{epoch:02d}/{total_epochs}]  '
              f'Train loss:{train_loss:.4f} acc:{train_acc:.4f}  |  '
              f'Val loss:{val_loss:.4f} acc:{val_acc:.4f}  |  head_lr:{lr_now:.2e}')

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), config.BEST_CKPT)
            print(f'  -> 保存最优权重  val_acc={best_acc:.4f}')

    # ══ 阶段二：全网络微调 ═══════════════════════════════════
    print(f'\n{"="*60}\n阶段二：全网络微调 (backbone 解冻 + 早停)\n{"="*60}')

    # 关键修正：加载阶段一 best checkpoint
    model.load_state_dict(torch.load(config.BEST_CKPT, map_location=device, weights_only=True))
    unfreeze_backbone(model)

    param_groups = get_param_groups(model, config.MODEL_NAME,
                                    bb_lr=config.PHASE2_BACKBONE_LR, hd_lr=config.PHASE2_HEAD_LR)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.PHASE2_EPOCHS, eta_min=config.PHASE2_BACKBONE_ETA_MIN)

    patience_counter = 0
    for epoch in range(1, config.PHASE2_EPOCHS + 1):
        global_epoch = config.PHASE1_EPOCHS + epoch
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        bb_lr = optimizer.param_groups[0]['lr']
        hd_lr = optimizer.param_groups[1]['lr']
        print(f'Epoch [{global_epoch:02d}/{total_epochs}]  '
              f'Train loss:{train_loss:.4f} acc:{train_acc:.4f}  |  '
              f'Val loss:{val_loss:.4f} acc:{val_acc:.4f}  |  '
              f'bb_lr:{bb_lr:.2e} hd_lr:{hd_lr:.2e}')

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), config.BEST_CKPT)
            print(f'  -> 保存最优权重  val_acc={best_acc:.4f}')
        else:
            patience_counter += 1
            if patience_counter >= config.EARLY_STOP_PATIENCE:
                print(f'  -> 早停触发')
                break

    print(f'\n训练完成，最优 val_acc: {best_acc:.4f}')
    print(f'权重保存于: {config.BEST_CKPT}')


if __name__ == '__main__':
    main()
