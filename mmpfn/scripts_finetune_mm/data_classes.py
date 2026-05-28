"""Small dataclasses used by the MMPFN fine-tuning loop.

这些类只是“装数据的容器”，不负责训练模型。
把训练结果和训练配置单独封装起来，可以让主循环里的代码更容易读。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mmpfn.scripts_finetune_mm.training_utils.ag_early_stopping import AdaptiveES
    from torch.optim.optimizer import Optimizer


@dataclass
class FineTuneStepResults:
    """Dataclass to store the results of one fine-tuning step.

    初学者阅读提示：
    一次 step 会得到训练损失、梯度范数、验证集状态等信息。
    这些值随后会显示在 tqdm 进度条里，也会用于判断是否保存 checkpoint。
    """

    # Minimal step results
    training_loss: float
    """The training loss of the current step."""
    device_utilization: float
    """The device utilization after the current step."""
    step_with_update: bool
    """Whether the optimizer, lr scheduler, and loss made a step."""
    optimizer_step_skipped: bool
    """Whether the optimizer step was skipped due to NaNs before grad scaling."""
    grad_norm_before_clip: float
    """The gradient norm before clipping."""

    # Optionally set by the loop
    step_index: int | None = None
    """The index of the current step."""
    best_validation_loss: float | None = None
    """The best validation loss seen so far."""
    best_validation_score: float | None = None
    """The best validation score seen so far."""
    patience_left: int | None = None
    """The remaining patience left for early stopping."""
    validation_loss: float | None = None
    """The validation loss of the current step."""

    def register_meta_state(
        self,
        *,
        step_index: int,
        best_validation_loss: float,
        best_validation_score: float,
        patience_left: int,
        validation_loss: float,
    ) -> FineTuneStepResults:
        """Attach validation/early-stopping state that is known only after the step."""
        self.step_index = step_index
        self.best_validation_loss = best_validation_loss
        self.best_validation_score = best_validation_score
        self.patience_left = patience_left
        self.validation_loss = validation_loss
        return self

    def to_results_dict(self) -> dict:
        """Return a compact dictionary for progress-bar display."""
        return {
            "Best Val. Loss": self.best_validation_loss,
            "Best Val. Score": self.best_validation_score,
            "Training Loss": self.training_loss,
            "Val. Loss": self.validation_loss,
            "Patience": self.patience_left,
            "Utilization": self.device_utilization,
            "Grad Norm": self.grad_norm_before_clip,
        }


@dataclass
class FineTuneSetup:
    """Configuration objects created before the fine-tuning loop starts.

    它把 optimizer、loss、batch_size、早停器等集中在一起，方便主循环传递。
    """

    optimizer: Optimizer
    """The optimizer object."""
    loss_fn: callable
    """The loss function used to compute the training loss."""

    batch_size: int
    """The batch size of the fine-tuning."""
    max_steps: int
    """The maximum number of steps for the fine-tuning."""

    adaptive_es: AdaptiveES
    """The configured adaptive early stopping object."""

    update_every_n_steps: int
    """The number of steps to update the model before validation"""
    validate_every_n_steps: int
    """The number of steps to validate the model"""

    data_loader_workers: int
    """The number of workers for the data loader."""

    @property
    def report_str(self):
        return f"""
        === Learning HPs ===
            \tBatch Size: {self.batch_size}
            \tLr: {self.optimizer.defaults["lr"]} | Weight Decay: {self.optimizer.defaults["weight_decay"]}
            \tMax Steps: {self.max_steps}
            \tAdaptiveES: Adaptive Rate {self.adaptive_es.adaptive_rate} | Min Patience {self.adaptive_es.min_patience} | Max Patience {self.adaptive_es.max_patience}
            \tUpdate Every N Steps: {self.update_every_n_steps} | Validate Every N Steps: {self.validate_every_n_steps}
        """
