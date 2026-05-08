'''
第三步 b：防泄漏检查 — 确保 train 和 val 无重叠
==================================================
用法：python 03b_check_leakage.py
前提：已完成 03a 切分
功能：MD5 + SSIM 双重检查，发现泄漏自动移除
'''

import os
import csv
import shutil
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

import config

TRAIN_DIR = os.path.join(config.DATA_DIR, "train")
VAL_DIR = os.path.join(config.DATA_DIR, "val")
BACKUP_DIR = "data/leakage_backup"

SSIM_THRESHOLD = 0.95
COMPARE_SIZE = (64, 64)
REPORT_FILE = "leakage_report.csv"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_gray(path, size=COMPARE_SIZE):
    img = Image.open(path).convert("L").resize(size, Image.BILINEAR)
    return np.array(img, dtype=np.float64) / 255.0


def compute_ssim(img1, img2):
    C1 = (0.01) ** 2
    C2 = (0.03) ** 2
    mu1, mu2 = img1.mean(), img2.mean()
    sigma1_sq, sigma2_sq = img1.var(), img2.var()
    sigma12 = ((img1 - mu1) * (img2 - mu2)).mean()
    numerator = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2)
    return numerator / denominator


def compute_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_images(root_dir):
    images = []
    root = Path(root_dir)
    if not root.exists():
        print(f"  [警告] 目录不存在: {root_dir}")
        return images
    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir():
            continue
        for img_file in sorted(class_dir.iterdir()):
            if img_file.suffix.lower() in IMG_EXTS:
                images.append((str(img_file), class_dir.name))
    return images


def main():
    print("=" * 60)
    print("  防泄漏检查 · 03b_check_leakage.py")
    print("=" * 60)

    print(f"\n[1/4] 收集图片...")
    train_imgs = collect_images(TRAIN_DIR)
    val_imgs = collect_images(VAL_DIR)
    print(f"  训练集: {len(train_imgs)} 张")
    print(f"  验证集: {len(val_imgs)} 张")

    if not train_imgs or not val_imgs:
        print("  [错误] 训练集或验证集为空，请检查路径配置")
        return

    # MD5 精确匹配
    print(f"\n[2/4] MD5 精确匹配检查...")
    train_md5 = {}
    for path, cls in train_imgs:
        md5 = compute_md5(path)
        train_md5.setdefault(md5, []).append((path, cls))

    md5_leaks = []
    for path, cls in val_imgs:
        md5 = compute_md5(path)
        if md5 in train_md5:
            for train_path, train_cls in train_md5[md5]:
                md5_leaks.append({
                    "val_path": path, "val_class": cls,
                    "train_path": train_path, "train_class": train_cls,
                    "ssim": 1.0, "type": "MD5精确重复"
                })

    if md5_leaks:
        print(f"  发现 {len(md5_leaks)} 对 MD5 精确重复！")
    else:
        print(f"  未发现 MD5 精确重复")

    # SSIM 近似匹配
    print(f"\n[3/4] SSIM 近似匹配检查（阈值={SSIM_THRESHOLD}）...")

    train_by_class = {}
    for path, cls in train_imgs:
        train_by_class.setdefault(cls, []).append(path)

    val_by_class = {}
    for path, cls in val_imgs:
        val_by_class.setdefault(cls, []).append(path)

    md5_leaked_vals = {item["val_path"] for item in md5_leaks}
    ssim_leaks = []
    all_classes = sorted(set(list(train_by_class.keys()) + list(val_by_class.keys())))

    for cls in all_classes:
        t_paths = train_by_class.get(cls, [])
        v_paths = [p for p in val_by_class.get(cls, []) if p not in md5_leaked_vals]
        if not t_paths or not v_paths:
            continue

        print(f"  类别 [{cls}]: {len(v_paths)} val x {len(t_paths)} train ...", end="")

        t_loaded = [(p, load_gray(p)) for p in t_paths]
        v_loaded = [(p, load_gray(p)) for p in v_paths]

        count = 0
        for v_path, v_img in v_loaded:
            for t_path, t_img in t_loaded:
                ssim_val = compute_ssim(v_img, t_img)
                if ssim_val >= SSIM_THRESHOLD:
                    ssim_leaks.append({
                        "val_path": v_path, "val_class": cls,
                        "train_path": t_path, "train_class": cls,
                        "ssim": round(ssim_val, 4), "type": "SSIM近似重复"
                    })
                    count += 1
        print(f" 发现 {count} 对" if count else " 干净")

    # 汇总
    all_leaks = md5_leaks + ssim_leaks
    print(f"\n[4/4] 汇总结果...")

    if not all_leaks:
        print(f"  未发现任何泄漏，数据切分是干净的")
        return

    print(f"  发现 {len(all_leaks)} 对泄漏！")
    for i, leak in enumerate(all_leaks, 1):
        print(f"  [{i}] {leak['type']} | SSIM={leak['ssim']}")
        print(f"      val:   {leak['val_path']} ({leak['val_class']})")
        print(f"      train: {leak['train_path']} ({leak['train_class']})")

    with open(REPORT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["val_path", "val_class", "train_path", "train_class", "ssim", "type"])
        writer.writeheader()
        writer.writerows(all_leaks)
    print(f"\n  报告已保存: {REPORT_FILE}")

    leaked_val_paths = list({leak["val_path"] for leak in all_leaks})
    print(f"\n  准备将 {len(leaked_val_paths)} 张泄漏图片从 val 移到 backup...")

    os.makedirs(BACKUP_DIR, exist_ok=True)
    moved = 0
    for val_path in leaked_val_paths:
        p = Path(val_path)
        dst_dir = Path(BACKUP_DIR) / p.parent.name
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / p.name
        if dst.exists():
            dst = dst_dir / f"dup_{p.name}"
        shutil.move(str(p), str(dst))
        moved += 1

    print(f"  已移动 {moved} 张图片到 {BACKUP_DIR}/")


if __name__ == "__main__":
    main()
