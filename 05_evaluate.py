'''
模型评估:
加载训练好的权重，在测试集上跑出准确率、召回率、混淆矩阵等指标。
'''
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
import config
from core.dataset import PadDefectDataset, CLASSES
from core.model import get_model

@torch.no_grad()
def run_evaluation():
    print(f"Device: {config.DEVICE}")
    
    # 1. 加载验证集 (务必使用 processed/val)
    val_ds = PadDefectDataset(
        root=f"data/processed/val", 
        train=False, 
        img_size=config.IMG_SIZE
    )
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False)

    # 2. 初始化模型并加载最优权重
    model = get_model(config.MODEL_NAME, config.NUM_CLASSES, config.PRETRAINED, freeze_backbone=False)
    model.load_state_dict(torch.load(config.BEST_CKPT, map_location=config.DEVICE))
    model = model.to(config.DEVICE)
    model.eval()

    all_preds = []
    all_labels = []

    print("🚀 开始在验证集上进行全量评估...")
    for imgs, labels in val_loader:
        imgs, labels = imgs.to(config.DEVICE), labels.to(config.DEVICE)
        outputs = model(imgs)
        preds = torch.argmax(outputs, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    # 3. 生成分类报告 (P, R, F1)
    print("\n📊 分类报告 (Classification Report):")
    print(classification_report(all_labels, all_preds, target_names=CLASSES))

    # 4. 生成混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(12, 9))
    
    # 使用 Seaborn 绘制热力图
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASSES, yticklabels=CLASSES)
    
    plt.title(f'Confusion Matrix - {config.MODEL_NAME}')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    # 保存结果图
    save_path = "confusion_matrix.png"
    plt.savefig(save_path)
    print(f"\n✅ 混淆矩阵已保存至: {save_path}")
    plt.show()

if __name__ == "__main__":
    run_evaluation()