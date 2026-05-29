"""MedMNIST dataloaders shared across baseline and HE stages."""

import medmnist
import torch
import torchvision.transforms as transforms
from medmnist import INFO
from torch.utils.data import DataLoader


NORMALIZE_MEAN = [0.5]
NORMALIZE_STD = [0.5]


def get_dataloaders(name, batch_size=128, num_workers=2, augment=True):
    info = INFO[name]
    DataClass = getattr(medmnist, info["python_class"])
    n_classes = len(info["label"])

    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        transforms.Pad((0, 0, 4, 4), fill=0.0),
    ])
    if augment:
        train_tf = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
            transforms.Pad((0, 0, 4, 4), fill=0.0),
        ])
    else:
        train_tf = eval_tf

    train_ds = DataClass(split="train", transform=train_tf, download=True)
    val_ds   = DataClass(split="val",   transform=eval_tf,  download=True)
    test_ds  = DataClass(split="test",  transform=eval_tf,  download=True)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin)
    return train_loader, val_loader, test_loader, n_classes
