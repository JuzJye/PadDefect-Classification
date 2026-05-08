'''
第二步 b：自动清理 — 将确认的错标样本从 raw 移除
==================================================
用法：python 02b_auto_clean.py
前提：先跑 02a，人工审查 noisy_candidates 文件夹，删掉误报
功能：将剩余的疑似错标从 raw 移到 trash 文件夹（安全删除）
'''

import shutil
from pathlib import Path

import config

RAW_DIR = Path(config.RAW_DIR)
NOISY_DIR = Path(config.DATA_DIR) / "noisy_candidates"
TRASH_DIR = Path(config.DATA_DIR) / "trash"


def main():
    if not NOISY_DIR.exists():
        print(f"找不到嫌疑文件夹: {NOISY_DIR}")
        return

    TRASH_DIR.mkdir(parents=True, exist_ok=True)

    noisy_files = [f for f in NOISY_DIR.iterdir() if f.is_file()]
    if not noisy_files:
        print("嫌疑文件夹为空，无需清理。")
        return

    count = 0
    print("开始自动清理原始数据集...")

    for f in noisy_files:
        parts = f.name.split('_', 4)
        if len(parts) < 5:
            continue

        orig_name = parts[4]
        true_label = parts[1].replace('True[', '').replace(']', '')

        raw_target = RAW_DIR / true_label / orig_name

        if raw_target.exists():
            shutil.move(str(raw_target), str(TRASH_DIR / f"{true_label}_{orig_name}"))
            count += 1

    print(f"\n自动清理完成！从 raw 中移除了 {count} 张脏数据。")
    print(f"已安全隔离至: {TRASH_DIR}")


if __name__ == "__main__":
    main()
