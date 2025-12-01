import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .config import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    TRAIN_SIZE,
    VAL_SIZE,
    TEST_SIZE,
    BATCH_SIZE,
    SEED,
)


class SinglePixelDataset(Dataset):
    """
    Synthetic dataset of 1 white pixel on black background.

    Each sample:
    - image: (1, H, W) tensor with a single 1.0 pixel
    - target: (row, col) coordinates of that pixel as float32
    """

    def __init__(self, size: int, seed: int | None = None) -> None:
        self.size = size
        self.seed = seed

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int):
        rng = np.random.RandomState(None if self.seed is None else self.seed + idx)

        img = np.zeros((1, IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.float32)

        row = rng.randint(0, IMAGE_HEIGHT)
        col = rng.randint(0, IMAGE_WIDTH)

        img[0, row, col] = 1.0

        coords = np.array([row, col], dtype=np.float32)

        return torch.from_numpy(img), torch.from_numpy(coords)


def create_dataloaders():
    """
    Create train/val/test DataLoaders.

    Returns
    -------
    train_loader, val_loader, test_loader
    """
    torch.manual_seed(SEED)

    train_dataset = SinglePixelDataset(TRAIN_SIZE, seed=SEED)
    val_dataset = SinglePixelDataset(VAL_SIZE, seed=SEED + 1)
    test_dataset = SinglePixelDataset(TEST_SIZE, seed=SEED + 2)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    return train_loader, val_loader, test_loader
