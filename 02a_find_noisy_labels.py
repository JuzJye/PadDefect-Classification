'''
第二步 a：错标筛选 — 找出疑似错标样本
========================================
用法：python 02a_find_noisy_labels.py
前提：需要先跑一轮粗训练得到 best checkpoint
功能：用训练好的模型扫描 raw 数据，按 loss 降序导出 Top-K 疑似错标图片
'''

import os
import shutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from core.dataset import PadDefectDataset, CLASSES
from core.model import get_model

TOP_K = 300
OUT_DIR = os.path.join(os.path.dirname(config.DATA_DIR), 'noisy_candidates')


def main():
    print(f'Device: {config.DEVICE}')

    train_dir = os.path.join(config.DATA_DIR, 'train')
    check_ds = PadDefectDataset(train_dir, train=False, img_size=config.IMG_SIZE)
    loader = DataLoader(check_ds, batch_size=config.BATCH_SIZE, shuffle=False)

    model = get_model(config.MODEL_NAME, config.NUM_CLASSES, config.PRETRAINED, freeze_backbone=True)
    model.load_state_dict(torch.load(config.BEST_CKPT, map_location=config.DEVICE))
    model = model.to(config.DEVICE)
    model.eval()

    criterion = nn.CrossEntropyLoss(reduction='none')
    all_results = []

    print("正在全量扫描训练集寻找高 Loss 样本...")
    with torch.no_grad():
        for i, (imgs, labels) in enumerate(loader):
            imgs, labels = imgs.to(config.DEVICE), labels.to(config.DEVICE)
            outputs = model(imgs)
            losses = criterion(outputs, labels)
            preds = outputs.argmax(1)

            start_idx = i * config.BATCH_SIZE
            for j in range(len(imgs)):
                img_path = check_ds.samples[start_idx + j][0]
                true_label = CLASSES[labels[j].item()]
                pred_label = CLASSES[preds[j].item()]
                loss_val = losses[j].item()
                all_results.append((img_path, true_label, pred_label, loss_val))

    all_results.sort(key=lambda x: x[3], reverse=True)

    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR)

    print(f"\n提取 Top {TOP_K} 张疑似错标图片...")
    for rank in range(min(TOP_K, len(all_results))):
        img_path, true_label, pred_label, loss_val = all_results[rank]
        orig_name = os.path.basename(img_path)
        new_name = f"Top{rank+1}_True[{true_label}]_Pred[{pred_label}]_Loss{loss_val:.2f}_{orig_name}"
        shutil.copy(img_path, os.path.join(OUT_DIR, new_name))

    print(f"\n疑似错标图片已保存至: {OUT_DIR}")


if __name__ == '__main__':
    main()
