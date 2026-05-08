'''
第一步：数据去重（MD5 精确去重 → SSIM 结构相似去重）
=========================================================
用法：python 01_dedup.py
功能：对 raw 目录做两轮去重，直接删除重复图片
时机：拿到原始数据后第一步运行
'''

import os
import hashlib
import itertools
from pathlib import Path

import cv2
from skimage.metrics import structural_similarity
from tqdm import tqdm

import config

RAW_DIR = Path(config.RAW_DIR)
SSIM_THRESHOLD = config.SSIM_THRESHOLD
RESIZE_DIM = (64, 64)
VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}


def compute_md5(file_path):
    with open(file_path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def calculate_ssim(img1_path, img2_path):
    img1 = cv2.imread(str(img1_path), cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(str(img2_path), cv2.IMREAD_GRAYSCALE)
    if img1 is None or img2 is None:
        return 0.0
    img1 = cv2.resize(img1, RESIZE_DIM)
    img2 = cv2.resize(img2, RESIZE_DIM)
    score, _ = structural_similarity(img1, img2, full=True, win_size=7, data_range=255)
    return score


def main():
    if not RAW_DIR.exists():
        print(f"错误: 找不到原始数据目录 {RAW_DIR}")
        return

    classes = [d for d in sorted(RAW_DIR.iterdir()) if d.is_dir()]
    print(f"找到 {len(classes)} 个类别: {[c.name for c in classes]}\n")

    total_md5_removed = 0
    total_ssim_removed = 0

    for cls_dir in classes:
        imgs = [p for p in sorted(cls_dir.iterdir())
                if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
        original_count = len(imgs)

        # ── 第一轮：MD5 精确去重 ──
        seen_hashes = {}
        md5_dups = []
        for img_path in imgs:
            h = compute_md5(img_path)
            if h in seen_hashes:
                md5_dups.append(img_path)
            else:
                seen_hashes[h] = img_path

        for dup in md5_dups:
            os.remove(dup)
        total_md5_removed += len(md5_dups)

        # 刷新列表
        imgs = [p for p in sorted(cls_dir.iterdir())
                if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]

        # ── 第二轮：SSIM 结构相似去重 ──
        ssim_dups = set()
        pairs = list(itertools.combinations(imgs, 2))

        if pairs:
            for img1, img2 in tqdm(pairs, desc=f"[{cls_dir.name}] SSIM", leave=False):
                if img1 in ssim_dups or img2 in ssim_dups:
                    continue
                if calculate_ssim(img1, img2) >= SSIM_THRESHOLD:
                    ssim_dups.add(img2)

            for dup in ssim_dups:
                os.remove(dup)
            total_ssim_removed += len(ssim_dups)

        remaining = original_count - len(md5_dups) - len(ssim_dups)
        print(f"类别 [{cls_dir.name}]: {original_count} 张 → MD5去重 -{len(md5_dups)} → SSIM去重 -{len(ssim_dups)} → 剩余 {remaining} 张")

    print(f"\n去重完成！MD5 删除 {total_md5_removed} 张，SSIM 删除 {total_ssim_removed} 张")


if __name__ == "__main__":
    main()
