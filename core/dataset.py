'''
数据增强、数据加载:
写继承自 torch.utils.data.Dataset 的类，以及 torchvision.transforms 增强策略。
'''

import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


CLASSES = ['CX', 'HDZ', 'OK', 'PW', 'XH1', 'XH2', 'XH3']
CLASS_TO_IDX = {cls: i for i, cls in enumerate(CLASSES)}


def get_transforms(train: bool, img_size: int = 224):
    # train 和 val 必须用完全相同的归一化参数
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            # 不做水平/垂直翻转——焊盘缺陷有方向性
            transforms.RandomAffine(degrees=5, translate=(0.03, 0.03), scale=(0.97, 1.03)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ])

class PadDefectDataset(Dataset):
    def __init__(self, root: str, train: bool = True, img_size: int = 224):
        self.transform = get_transforms(train, img_size)
        self.samples = []  # list of (path, label)

        for cls in CLASSES:
            cls_dir = os.path.join(root, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(('.bmp', '.jpg', '.png')):
                    self.samples.append((os.path.join(cls_dir, fname), CLASS_TO_IDX[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img, label
