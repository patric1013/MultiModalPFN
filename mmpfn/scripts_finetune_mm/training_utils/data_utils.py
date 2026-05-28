"""DataLoader utilities for MMPFN fine-tuning.

MMPFN/TabPFN 的训练方式和普通深度学习略有不同：
每个 batch 不是一批互相独立的样本，而是一次“小型任务”：
一部分样本作为上下文训练集，另一部分样本作为当前要预测/计算 loss 的测试集。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from sklearn.model_selection import KFold, StratifiedKFold
from torch.utils.data import DataLoader, Dataset

RANDOM_SEED = 4213

if TYPE_CHECKING:
    import pandas as pd


class ImageTabularDataset(Dataset):
    """Dataset that repeatedly creates train/test splits for in-context fine-tuning.

    Here one dataset item is not one original row. Instead, one item is one
    cross-validation split containing:
    - `X_train` / `image_train` / `y_train`: context samples.
    - `X_test` / `image_test` / `y_test`: samples used to compute the loss.

    Arguments:
    ----------
    X_train: torch.Tensor (n_samples, n_features)
        Input features.
    y_train: torch.Tensor (n_samples, 1)
        Target labels.
    max_steps: int
        Maximum number of steps (splits of the data).
    stratify_split: bool
        Whether the task is classification or regression.
    cross_val_splits: int
        Number of cross-validation splits.
    """

    def __init__(
        self,
        *,
        X_train: torch.Tensor,
        image_train: torch.Tensor,
        y_train: torch.Tensor,
        max_steps: int,
        is_classification: bool,
        cross_val_splits: int | None = 10,
    ):
        self.X_train = X_train
        self.image_train = image_train
        self.y_train = y_train
        self.max_steps = max_steps
        self.cross_val_splits = cross_val_splits
        self.is_classification = is_classification
        self._splits_generator = self.splits_generator(
            X_train=X_train,
            image_train=image_train,
            y_train=y_train,
            cross_val_splits=cross_val_splits,
            stratify_split=is_classification,
            seed=RANDOM_SEED,
        )
        self._rng = np.random.RandomState(RANDOM_SEED)

    @staticmethod
    def splits_generator(
        *,
        X_train: torch.Tensor | None,
        image_train: torch.Tensor | None,
        y_train: torch.Tensor,
        cross_val_splits: int,
        stratify_split: bool,
        seed: int,
    ):
        """Endless generator for splits to perform repeated cross-validation.

        这个生成器会一直 yield `(train_idx, test_idx)`。
        DataLoader 需要多少个 step，就从这里取多少次 split。
        """
        rng = np.random.RandomState(seed)
        splitter = StratifiedKFold if stratify_split else KFold

        if X_train is None:
            while True:
                splits = splitter(
                    n_splits=cross_val_splits,
                    random_state=rng.random_integers(0, int(np.iinfo(np.int32).max)),
                    shuffle=True,
                ).split(
                    X=image_train,
                    y=y_train.cpu().detach().numpy() if stratify_split else None,
                )
                yield from splits
        else:
            while True:
                splits = splitter(
                    n_splits=cross_val_splits,
                    random_state=rng.random_integers(0, int(np.iinfo(np.int32).max)),
                    shuffle=True,
                ).split(
                    X=X_train,
                    y=y_train.cpu().detach().numpy() if stratify_split else None,
                )
                yield from splits

    def __getstate__(self):
        # Python 不能直接 pickle generator；多进程 DataLoader 序列化时先把它删掉。
        state = self.__dict__.copy()
        del state["_splits_generator"]
        return state

    def __setstate__(self, state):
        # 反序列化后重新创建 split generator，保证 worker 中还能继续取 split。
        self.__dict__.update(state)
        self._splits_generator = self.splits_generator(
            X_train=self.X_train,
            image_train=self.image_train,
            y_train=self.y_train,
            cross_val_splits=self.cross_val_splits,
            stratify_split=self.is_classification,
            seed=RANDOM_SEED,
        )

    def __len__(self):
        return self.max_steps

    def get_splits(self) -> tuple[np.ndarray, np.ndarray]:
        """Get train and test indices for next batch."""
        train_idx, test_idx = next(self._splits_generator)
        return train_idx, test_idx

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        train_idx, test_idx = self.get_splits()

        # Correct for equal batch size
        # KFold 在样本数不能整除时会产生略大/略小的 fold；这里修正成稳定大小。
        if self.X_train is None:
            expected_test_size = len(self.image_train) // self.cross_val_splits
        else:
            expected_test_size = len(self.X_train) // self.cross_val_splits
        if len(test_idx) != expected_test_size:
            train_idx = np.concatenate(
                [train_idx, test_idx[: len(test_idx) - expected_test_size]],
            )
            test_idx = test_idx[len(test_idx) - expected_test_size :]
        if self.image_train is None:
            return dict(
                X_train=self.X_train[train_idx],
                y_train=self.y_train[train_idx],
                X_test=self.X_train[test_idx],
                y_test=self.y_train[test_idx],
            )
        elif self.X_train is None:
            return dict(
                image_train=self.image_train[train_idx],
                y_train=self.y_train[train_idx],
                image_test=self.image_train[test_idx],
                y_test=self.y_train[test_idx],
            )
        return dict(
            X_train=self.X_train[train_idx],
            y_train=self.y_train[train_idx],
            image_train=self.image_train[train_idx],
            X_test=self.X_train[test_idx],
            y_test=self.y_train[test_idx],
            image_test=self.image_train[test_idx],
        )


def get_data_loader(
    *,
    X_train: pd.DataFrame,
    image_train: np.array,
    y_train: pd.Series,
    max_steps: int,
    torch_rng: torch.Generator,
    batch_size: int,
    is_classification: bool,
    num_workers: int,
) -> DataLoader:
    """Get data loader.

    This function is used to get data loader.

    Arguments:
    ----------
    X_train: pd.DataFrame
        Input features.
    y_train: pd.Series
        Target labels.
    max_steps: int
        Maximum number of steps (splits of the data).
    torch_rng: torch.Generator
        Torch random number generator for splits and similar.
    batch_size: int
        Batch size. How many splits to load at a time.
    is_classification: bool
        Whether the task is classification or regression.
    num_workers: int
        Number of workers for data loader.

    Returns:
    --------
    DataLoader
        Data loader.
    """
    # 训练代码统一使用 torch.Tensor；这里兼容 pandas/numpy/torch 三种输入。
    if X_train is not None:
        X_train = (
            torch.tensor(X_train.copy().values).float()
            if not isinstance(X_train, torch.Tensor)
            else X_train.float()
        )
    if image_train is not None:
        image_train = (
            torch.tensor(image_train.copy()).float()
            if not isinstance(image_train, torch.Tensor)
            else image_train.float()
        )
    y_train = (
        torch.tensor(y_train.copy().values).reshape(-1, 1).float()
        if not isinstance(y_train, torch.Tensor)
        else y_train.reshape(-1, 1).float()
    )
    dataset = ImageTabularDataset(
        X_train=X_train,
        y_train=y_train,
        image_train=image_train,
        max_steps=max_steps * batch_size,
        is_classification=is_classification,
    )

    return DataLoader(
        dataset,
        # 注意这里 shuffle=False，因为每个 item 内部已经通过 KFold 随机切分。
        batch_size=batch_size,
        shuffle=False,
        num_workers=0, # num_workers,
        pin_memory=False,
        drop_last=True,
        generator=torch_rng,
        persistent_workers=False,
    )
