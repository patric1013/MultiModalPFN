"""Loss-function adapters for MMPFN fine-tuning.

模型 forward 统一输出 logits，但不同任务计算 loss 的方式不同：
- 二分类：只取正类 logit，配合 BCEWithLogitsLoss。
- 多分类：展平样本维度，配合 CrossEntropyLoss。
- 回归：使用 TabPFN 的分桶连续分布 FullSupportBarDistribution。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mmpfn.scripts_finetune_mm.constant_utils import TaskType
from mmpfn.models.mmpfn.model.bar_distribution import FullSupportBarDistribution

if TYPE_CHECKING:
    from torch.nn.modules.loss import _Loss


def get_loss(*, task_type: TaskType, borders: torch.Tensor) -> _Loss:
    """Get the trainings loss function based on the task type.

    Arguments:
    ----------
    task_type: TaskType
        The task type of the competition.
    borders: int
        The buckets for the regression task (from the model).

    Returns:
    --------
    loss: _Loss
        The loss function to use.

    """
    match task_type:
        case TaskType.REGRESSION:
            # 回归 checkpoint 把连续 y 建模成落在不同区间 bucket 的概率分布。
            loss = FullSupportBarDistribution(
                borders=borders,
                ignore_nan_targets=True,
            )
        case TaskType.BINARY_CLASSIFICATION:
            # 二分类使用 logits 版本的 BCE，内部会做 sigmoid，数值更稳定。
            loss = torch.nn.BCEWithLogitsLoss()
        case TaskType.MULTICLASS_CLASSIFICATION:
            # 多分类 CrossEntropyLoss 期望输入 logits 和整数类别标签。
            loss = torch.nn.CrossEntropyLoss()
        case _:
            raise ValueError(f"Loss for task type {task_type} not supported.")

    return loss


def compute_loss(
    *,
    loss_fn: _Loss,
    logits: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Compute the loss of the model.

    This methods selects the correct elements from the logits and target tensors based on the loss function.
    This is essentially an adaptor for the output of the TabPFN model.

    Arguments:
    ----------
    loss_fn: _Loss
        The loss function to use.
    logits: torch.Tensor
        The logits of the model.
            * For classification: (n_samples, batch_size, n_classes)
            * For regression: (n_samples, batch_size, ?TODO?)
    target: torch.Tensor (n_samples, batch_size, 1)
        The target values.

    Returns:
    --------
    loss: torch.Tensor

        The loss tensor.
    """
    match loss_fn:
        case torch.nn.modules.BCEWithLogitsLoss():
            # 输出最后一维是类别 logits；二分类只需要正类 logit。
            logits = logits[:, :, 1]  # select positive class logits only
            target = target[:, :, 0]
        case torch.nn.modules.CrossEntropyLoss():
            # CrossEntropyLoss 期望形状为 (N, C) 的 logits 和形状 (N,) 的类别编号。
            logits = logits.reshape(-1, logits.shape[-1])
            target = target.long().flatten()
        case _ if isinstance(loss_fn, FullSupportBarDistribution):
            # 回归时保持序列/批次结构，由分桶分布对象自己计算每个目标的负对数似然。
            return loss_fn(logits=logits, y=target[:, :, 0]).mean()
        case _:
            raise ValueError(f"Loss of type {type(loss_fn)} not supported.")

    return loss_fn(input=logits, target=target)
