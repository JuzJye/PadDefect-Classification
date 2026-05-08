'''
第三步 a：数据切分 — 将 raw 按 80:20 划分为 train / val
==========================================================
用法：python 03a_data_split.py
前提：已完成去重（01）和错标清理（02）
功能：从干净的 raw 目录按比例切分到 processed/train 和 processed/val
'''

import random
import shutil
from pathlib import Path

import config

RAW_DIR = Path(config.RAW_DIR)
PROCESSED_DIR = Path(config.DATA_DIR)
TRAIN_DIR = PROCESSED_DIR / "train"
VAL_DIR = PROCESSED_DIR / "val"

TRAIN_RATIO = config.TRAIN_RATIO
VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}

random.seed(config.RANDOM_SEED)


def main():
    if not RAW_DIR.exists():
        print(f"错误: 找不到原始数据目录 {RAW_DIR}")
        return

    if PROCESSED_DIR.exists():
        print("发现旧的 processed 文件夹，正在清理...")
        shutil.rmtree(PROCESSED_DIR)

    classes = [d for d in sorted(RAW_DIR.iterdir()) if d.is_dir()]
    print(f"找到 {len(classes)} 个类别: {[c.name for c in classes]}\n")

    total = 0
    for cls_dir in classes:
        imgs = [p for p in cls_dir.iterdir()
                if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]

        random.shuffle(imgs)
        split = int(len(imgs) * TRAIN_RATIO)
        train_imgs = imgs[:split]
        val_imgs = imgs[split:]

        cls_train = TRAIN_DIR / cls_dir.name
        cls_val = VAL_DIR / cls_dir.name
        cls_train.mkdir(parents=True, exist_ok=True)
        cls_val.mkdir(parents=True, exist_ok=True)

        for p in train_imgs:
            shutil.copy(p, cls_train / p.name)
        for p in val_imgs:
            shutil.copy(p, cls_val / p.name)

        total += len(imgs)
        print(f"类别 [{cls_dir.name}]: {len(imgs)} 张 → Train {len(train_imgs)} / Val {len(val_imgs)}")

    print(f"\n切分完成！共 {total} 张，已保存至 {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
