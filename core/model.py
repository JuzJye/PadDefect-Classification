"""
core/model.py — 多模型支持 + CBAM 注意力
==========================================
支持的模型：
  resnet18, resnet34, resnet50, resnet50_cbam,
  googlenet, mobilenet_v3, shufflenet_v2,
  efficientnet_b0, vgg16, densenet121, vit_b_16
"""

import torch
import torch.nn as nn
from torchvision import models


# ══════════════════════════════════════════════════════════════
# CBAM: Convolutional Block Attention Module
# 论文: https://arxiv.org/abs/1807.06521
# ══════════════════════════════════════════════════════════════

class ChannelAttention(nn.Module):
    """通道注意力：学习"哪些特征通道更重要" """
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.shared_mlp = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(),
            nn.Linear(mid, channels, bias=False),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.shared_mlp(x.mean(dim=[2, 3]))
        max_out = self.shared_mlp(x.amax(dim=[2, 3]))
        attn = torch.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * attn


class SpatialAttention(nn.Module):
    """空间注意力：学习"图片哪个位置更重要" """
    def __init__(self, kernel_size=7):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=pad, bias=False)

    def forward(self, x):
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.amax(dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn


class CBAM(nn.Module):
    """CBAM = 通道注意力 + 空间注意力，串联"""
    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(spatial_kernel)

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x


class ResNet50WithCBAM(nn.Module):
    """
    ResNet50 + CBAM
    CBAM 插在 layer4 输出之后、avgpool 之前
    """
    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        weights = "IMAGENET1K_V1" if pretrained else None
        base = models.resnet50(weights=weights)

        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.cbam = CBAM(channels=2048)
        self.avgpool = base.avgpool
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.cbam(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ══════════════════════════════════════════════════════════════
# 统一接口（原有模型不动，只新增 resnet50_cbam）
# ══════════════════════════════════════════════════════════════

def get_model(name: str, num_classes: int, pretrained: bool = True, freeze_backbone: bool = False):
    weights_arg = "IMAGENET1K_V1" if pretrained else None

    if name == "resnet18":
        model = models.resnet18(weights=weights_arg)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head_name = "fc"
    elif name == "resnet34":
        model = models.resnet34(weights=weights_arg)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head_name = "fc"
    elif name == "resnet50":
        model = models.resnet50(weights=weights_arg)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head_name = "fc"
    elif name == "resnet50_cbam":
        model = ResNet50WithCBAM(num_classes, pretrained)
        head_name = "fc"
    elif name == "googlenet":
        model = models.googlenet(weights=weights_arg)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head_name = "fc"
    elif name == "mobilenet_v3":
        model = models.mobilenet_v3_small(weights=weights_arg)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        head_name = "classifier"
    elif name == "shufflenet_v2":
        model = models.shufflenet_v2_x1_0(weights=weights_arg)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head_name = "fc"
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights_arg)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        head_name = "classifier"
    elif name == "vgg16":
        model = models.vgg16(weights=weights_arg)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        head_name = "classifier"
    elif name == "densenet121":
        model = models.densenet121(weights=weights_arg)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        head_name = "classifier"
    elif name == "vit_b_16":
        model = models.vit_b_16(weights=weights_arg)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        head_name = "heads"
    else:
        raise ValueError(f"不支持的模型: {name}")

    if freeze_backbone:
        for name_p, param in model.named_parameters():
            if head_name not in name_p:
                param.requires_grad = False

    return model


def get_param_groups(model, model_name: str, bb_lr: float, hd_lr: float):
    head_keywords = {
        "resnet18": "fc", "resnet34": "fc", "resnet50": "fc",
        "resnet50_cbam": "fc",
        "googlenet": "fc", "shufflenet_v2": "fc",
        "mobilenet_v3": "classifier", "efficientnet_b0": "classifier",
        "vgg16": "classifier", "densenet121": "classifier",
        "vit_b_16": "heads",
    }
    head_key = head_keywords.get(model_name, "fc")

    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        # CBAM 参数和 fc 参数都用 head 的高学习率
        if head_key in name or "cbam" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    return [
        {"params": backbone_params, "lr": bb_lr},
        {"params": head_params, "lr": hd_lr},
    ]


def unfreeze_backbone(model):
    for param in model.parameters():
        param.requires_grad = True
