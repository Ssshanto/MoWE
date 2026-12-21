import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    """0.5*BCE + soft Dice for single-channel (binary) segmentation."""

    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        bce = F.binary_cross_entropy_with_logits(input, target)
        smooth = 1e-5
        input = torch.sigmoid(input)
        num = target.size(0)
        input = input.view(num, -1)
        target = target.view(num, -1)
        intersection = (input * target)
        dice = (2.0 * intersection.sum(1) + smooth) / (input.sum(1) + target.sum(1) + smooth)
        dice = 1 - dice.sum() / num
        return 0.5 * bce + dice


class MulticlassDiceCELoss(nn.Module):
    """0.5*CE + soft Dice over softmax probabilities, for multiclass targets.

    Required for CAMUS. Applying :class:`BCEDiceLoss` to a one-hot multiclass
    target treats the classes as independent sigmoids, which does not match the
    softmax+argmax rule used at evaluation time; the classes are mutually
    exclusive and the objective must say so.

    ``include_background`` defaults to False so the Dice term optimises the same
    foreground classes that ``iou_score_multiclass`` reports.
    """

    def __init__(self, include_background: bool = False, ce_weight: float = 0.5):
        super().__init__()
        self.include_background = bool(include_background)
        self.ce_weight = float(ce_weight)

    @staticmethod
    def _to_label_indices(target: torch.Tensor) -> torch.Tensor:
        if target.ndim == 4:
            if target.shape[1] == 1:
                return target[:, 0].long()
            return torch.argmax(target, dim=1).long()
        if target.ndim == 3:
            return target.long()
        raise ValueError(
            f"Unsupported target rank for multiclass loss: {tuple(target.shape)}"
        )

    def forward(self, input, target):
        if input.ndim != 4:
            raise ValueError(
                f"Expected logits with shape (B,C,H,W), got {tuple(input.shape)}"
            )
        num_classes = input.shape[1]
        target_labels = self._to_label_indices(target)
        ce = F.cross_entropy(input, target_labels)

        probs = torch.softmax(input.float(), dim=1)
        target_onehot = (
            F.one_hot(target_labels, num_classes=num_classes)
            .permute(0, 3, 1, 2)
            .to(probs.dtype)
        )

        start = 0 if self.include_background else 1
        if num_classes > start:
            probs = probs[:, start:]
            target_onehot = target_onehot[:, start:]

        smooth = 1e-5
        batch = probs.shape[0]
        probs_flat = probs.reshape(batch, probs.shape[1], -1)
        target_flat = target_onehot.reshape(batch, target_onehot.shape[1], -1)
        intersection = (probs_flat * target_flat).sum(-1)
        denom = probs_flat.sum(-1) + target_flat.sum(-1)
        dice_per_class = (2.0 * intersection + smooth) / (denom + smooth)
        dice = 1.0 - dice_per_class.mean()

        return self.ce_weight * ce + dice
