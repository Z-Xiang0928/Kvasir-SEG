import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
from pathlib import Path
import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

cv2.setNumThreads(1)


def transform(size, train=False, seed=42):
    ops = [A.Resize(size, size)]
    if train:
        ops += [A.HorizontalFlip(p=.5), A.VerticalFlip(p=.5), A.RandomRotate90(p=.5),
                A.ShiftScaleRotate(shift_limit=.05, scale_limit=.1, rotate_limit=15,
                                   border_mode=0, p=.5),
                A.ColorJitter(brightness=.2, contrast=.2, saturation=.2, hue=.05, p=.3)]
    return A.Compose(ops + [A.Normalize(mean=(.485, .456, .406), std=(.229, .224, .225))],
                     seed=seed)


def read(path, mask=False):
    a = cv2.imdecode(np.fromfile(path, np.uint8), 0 if mask else 1)
    if a is None:
        raise ValueError(path)
    return (a > 127).astype(np.float32) if mask else cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def tensor(image):
    return torch.from_numpy(image.transpose(2, 0, 1).copy())


def checked_split(split, root=Path("data/splits")):
    seen = set()
    groups = {}
    for key, count in (("train", 800), ("val", 100), ("test", 100)):
        rows = (root/f"{key}.txt").read_text().splitlines()
        if len(rows) != count or len(set(rows)) != count or seen.intersection(rows):
            raise ValueError(f"Invalid split or overlap: {key}")
        if any(Path(n).name != n or not n.endswith(".jpg") for n in rows):
            raise ValueError(f"Invalid image name in {key}")
        groups[key] = rows
        seen.update(rows)
    return groups[split]


class Kvasir(Dataset):
    def __init__(self, split, cfg, epoch=0):
        self.names = checked_split(split)[:cfg.get("limit")]
        self.aug = transform(cfg["size"], split == "train", cfg["seed"] + epoch)
        self.root = Path("data/Kvasir-SEG")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        item = self.aug(image=read(self.root/"images"/name), mask=read(self.root/"masks"/name, True))
        return tensor(item["image"]), torch.from_numpy(item["mask"][None])


def loader(split, cfg, epoch=0):
    return DataLoader(Kvasir(split, cfg, epoch), batch_size=cfg["batch_size"],
                      num_workers=cfg["num_workers"], shuffle=split == "train",
                      pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
