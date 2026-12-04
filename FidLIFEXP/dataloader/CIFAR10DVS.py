import os
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class CIFAR10DVSLoaderConfig:
    root: str
    frames_number: int
    batch_size: int
    num_workers: int = 4
    train_ratio: float = 0.9
    split_by: str = "number"
    data_type: str = "frame"
    pin_memory: bool = True
    drop_last: bool = True
    integrated_frames_cache_dir: Optional[str] = None
    data_ratio: float = 1.0
    seed: int = 2026
    augment: bool = False


def _maybe_subset(ds: Dataset, ratio: float, seed: int) -> Dataset:
    if ratio is None or float(ratio) >= 1.0:
        return ds
    n = len(ds)
    k = max(1, int(n * float(ratio)))
    g = torch.Generator()
    g.manual_seed(int(seed))
    idx = torch.randperm(n, generator=g)[:k].tolist()
    return torch.utils.data.Subset(ds, idx)


# ── replacement for spikingjelly.datasets.split_to_train_test_set ──
def _fast_split_train_test(
    dataset: Dataset,
    train_ratio: float,
    num_classes: int,
    random_split: bool = False,
    seed: int = 2026,
) -> Tuple[Dataset, Dataset]:
    """Fast train/test split that reads ``dataset.targets`` directly.

    ``torchvision.datasets.DatasetFolder`` (and therefore SpikingJelly's
    ``NeuromorphicDatasetFolder``) already stores all labels in ``self.targets``
    during ``__init__``.  This function uses that list instead of iterating
    through every sample (which would load frame data from disk).

    Behaviour is identical to ``spikingjelly.datasets.split_to_train_test_set``:
    - indices are grouped by class
    - the first ``ceil(n * train_ratio)`` samples of each class go to the train set
    - if ``random_split`` is True, indices within each class are shuffled first
    """
    targets = dataset.targets                     # list[int], length = N
    # --- group indices by class ---
    label_idx = [[] for _ in range(num_classes)]
    for idx, y in enumerate(targets):
        label_idx[y].append(idx)

    if random_split:
        rng = np.random.RandomState(int(seed))
        for indices in label_idx:
            rng.shuffle(indices)

    train_idx: list = []
    test_idx: list = []
    for indices in label_idx:
        pos = math.ceil(len(indices) * float(train_ratio))
        train_idx.extend(indices[:pos])
        test_idx.extend(indices[pos:])

    return (
        torch.utils.data.Subset(dataset, train_idx),
        torch.utils.data.Subset(dataset, test_idx),
    )


# ── optional: persist the split indices so they are reused across runs ──
_SPLIT_CACHE: dict = {}          # key -> (train_idx, test_idx)


def _cached_split_train_test(
    dataset: Dataset,
    train_ratio: float,
    num_classes: int,
    random_split: bool = False,
    seed: int = 2026,
    cache_key: Optional[str] = None,
) -> Tuple[Dataset, Dataset]:
    """Cached version of ``_fast_split_train_test``.

    The cache is in-process only (a module-level dict).  If you want
    cross-process persistence, write/read a tiny ``.pt`` or ``.json`` file
    with the two index lists.
    """
    if cache_key is None:
        cache_key = f"{len(dataset)}-{train_ratio}-{num_classes}-{random_split}-{seed}"
    if cache_key in _SPLIT_CACHE:
        train_idx, test_idx = _SPLIT_CACHE[cache_key]
        return (
            torch.utils.data.Subset(dataset, train_idx),
            torch.utils.data.Subset(dataset, test_idx),
        )
    train_set, test_set = _fast_split_train_test(
        dataset, train_ratio, num_classes, random_split, seed
    )
    _SPLIT_CACHE[cache_key] = (train_set.indices, test_set.indices)
    return train_set, test_set


def build_cifar10dvs_loaders(cfg: CIFAR10DVSLoaderConfig) -> Tuple[DataLoader, DataLoader]:
    """Build CIFAR10DVS DataLoaders (frames mode).

    Returns:
    - train_loader / test_loader yielding (frames, label)
    - frames shape from default collate: [B, T, C, H, W]
    """

    from spikingjelly.datasets.cifar10_dvs import CIFAR10DVS

    os.makedirs(cfg.root, exist_ok=True)
    cache_dir_name = cfg.integrated_frames_cache_dir or "/gemini/output/"
    cache_dir_name = os.path.join(cache_dir_name, f"T{int(cfg.frames_number)}")
    os.makedirs(cache_dir_name, exist_ok=True)

    # ── spatial augmentation transforms ──
    if cfg.augment:
        from torchvision import transforms as T

        train_transform = T.Compose([
            T.RandomCrop(128, padding=4),
            T.RandomHorizontalFlip(),
        ])
    else:
        train_transform = None

    dataset = CIFAR10DVS(
        root=cfg.root,
        data_type=str(cfg.data_type),
        frames_number=int(cfg.frames_number),
        split_by=str(cfg.split_by),
        custom_integrated_frames_dir_name=str(cache_dir_name),
    )

    # Fast split replacement for spikingjelly.datasets.split_to_train_test_set
    train_set, test_set = _cached_split_train_test(
        dataset,
        train_ratio=float(cfg.train_ratio),
        num_classes=10,
        random_split=False,          # 保持与原函数默认一致；需要随机时可改为 True
        seed=int(cfg.seed),
        cache_key=f"cifar10dvs-T{int(cfg.frames_number)}-{cfg.train_ratio}",
    )

    # ── 训练集专属的数据增强 wrapper ──
    if train_transform is not None:
        class _TransformSubset(torch.utils.data.Subset):
            def __init__(self, subset, transform):
                super().__init__(subset.dataset, subset.indices)
                self._transform = transform

            def __getitem__(self, idx):
                x, y = super().__getitem__(idx)
                return self._transform(x), y

        train_set = _TransformSubset(train_set, transform=train_transform)

    train_set = _maybe_subset(train_set, float(cfg.data_ratio), int(cfg.seed))
    test_set = _maybe_subset(test_set, float(cfg.data_ratio), int(cfg.seed) + 1)

    train_loader = DataLoader(
        dataset=train_set,
        batch_size=int(cfg.batch_size),
        shuffle=True,
        num_workers=int(cfg.num_workers),
        drop_last=bool(cfg.drop_last),
        pin_memory=bool(cfg.pin_memory),
    )
    test_loader = DataLoader(
        dataset=test_set,
        batch_size=int(cfg.batch_size),
        shuffle=False,
        num_workers=int(cfg.num_workers),
        drop_last=False,
        pin_memory=bool(cfg.pin_memory),
    )
    return train_loader, test_loader