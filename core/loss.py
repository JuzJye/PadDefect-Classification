"""
core/loss.py — 单标签版 ASL (Asymmetric Loss)
=============================================
适用于单标签多分类任务（如焊盘 7 分类）。

与原始 ASL 的区别：
  - 原始 ASL 用 sigmoid（多标签），这里用 softmax（单标签）
  - 保留 ASL 的核心思想：对简单多数类的 loss 做非对称压制

参考：ASL 论文 https://arxiv.org/abs/2009.14119
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricLossForSingleLabel(nn.Module):
    """
    单标签版 ASL。
    
    原理：在标准 CrossEntropy 基础上，加入 Focal 式的调制因子，
    但对正样本（ground truth 类别）和负样本（非 ground truth 类别）
    使用不同的 gamma，从而实现"非对称关注"。
    
    参数：
        gamma_pos: 正样本（正确类别）的 focusing 参数，默认 0
                   设为 0 表示不压制正样本 loss（保留正常学习）
        gamma_neg: 负样本（错误类别）的 focusing 参数，默认 4
                   值越大，模型对"已经很自信是错的"类别压制越狠
        reduction: 'mean' 或 'sum'
    
    效果：
        - OK 类模型很快就能认出来（高置信度），ASL 自动把 OK 的 loss 压低
        - CX/PW 等少数类模型不确定，ASL 保留甚至放大它们的 loss
        - 不需要手动设置类别权重
    """
    
    def __init__(self, gamma_pos=0, gamma_neg=4, reduction='mean'):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.reduction = reduction

    def forward(self, logits, targets):
        """
        logits:  (B, C) — 模型原始输出，未经 softmax
        targets: (B,)   — 类别标签索引（0 到 C-1）
        """
        # softmax 得到概率分布
        probs = F.softmax(logits, dim=1)                    # (B, C)
        
        # one-hot 编码 targets
        num_classes = logits.size(1)
        one_hot = F.one_hot(targets, num_classes).float()   # (B, C)
        
        # 分离正样本概率和负样本概率
        # 正样本：p_pos = 正确类别的概率
        # 负样本：p_neg = 1 - 错误类别的概率（这些应该趋向 0）
        
        # 正样本 loss：-log(p) * (1-p)^gamma_pos
        pos_probs = (probs * one_hot).sum(dim=1)            # (B,) 每个样本正确类别的概率
        pos_probs = torch.clamp(pos_probs, min=1e-8)        # 防 log(0)
        pos_loss = -torch.log(pos_probs)
        if self.gamma_pos > 0:
            pos_modulator = (1 - pos_probs) ** self.gamma_pos
            pos_loss = pos_modulator * pos_loss
        
        # 负样本 loss：对每个错误类别，-log(1-p) * p^gamma_neg
        neg_probs = probs * (1 - one_hot)                   # (B, C) 错误类别的概率
        neg_probs_clamped = torch.clamp(1 - neg_probs, min=1e-8)
        neg_loss = -torch.log(neg_probs_clamped) * (1 - one_hot)  # 只算非目标类
        if self.gamma_neg > 0:
            neg_modulator = neg_probs ** self.gamma_neg
            neg_loss = neg_modulator * neg_loss
        neg_loss = neg_loss.sum(dim=1)                      # (B,)
        
        # 合并
        loss = pos_loss + neg_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss