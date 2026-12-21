import numpy as np
import torch
from medpy.metric.binary import assd as medpy_assd
from medpy.metric.binary import dc as medpy_dc
from medpy.metric.binary import hd95 as medpy_hd95
from medpy.metric.binary import jc as medpy_jc


def _iter_binary_masks(arr: np.ndarray):
    if arr.ndim == 2:
        yield arr.astype(bool)
        return
    if arr.ndim == 3:
        if arr.shape[0] == 1:
            yield arr[0].astype(bool)
            return
        for idx in range(arr.shape[0]):
            yield arr[idx].astype(bool)
        return
    if arr.ndim == 4:
        for idx in range(arr.shape[0]):
            sample = arr[idx]
            if sample.shape[0] == 1:
                yield sample[0].astype(bool)
            else:
                yield np.any(sample, axis=0).astype(bool)
        return
    raise ValueError(f"Unsupported mask array rank: {arr.ndim}")


def _max_2d_distance(mask: np.ndarray) -> float:
    h, w = mask.shape[-2], mask.shape[-1]
    return float(np.hypot(h, w))


def _safe_hd95_assd(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    pred_bin = np.asarray(pred, dtype=bool)
    target_bin = np.asarray(target, dtype=bool)
    if pred_bin.shape != target_bin.shape:
        raise ValueError(
            f"Shape mismatch for boundary metrics: {pred_bin.shape} vs {target_bin.shape}"
        )
    if not pred_bin.any() and not target_bin.any():
        return 0.0, 0.0
    if not pred_bin.any() or not target_bin.any():
        max_distance = _max_2d_distance(pred_bin)
        return max_distance, max_distance
    pred_u8 = pred_bin.astype(np.uint8)
    target_u8 = target_bin.astype(np.uint8)
    return float(medpy_hd95(pred_u8, target_u8)), float(medpy_assd(pred_u8, target_u8))


def _safe_jaccard_dice(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    pred_bin = np.asarray(pred, dtype=bool)
    target_bin = np.asarray(target, dtype=bool)
    if pred_bin.shape != target_bin.shape:
        raise ValueError(
            f"Shape mismatch for overlap metrics: {pred_bin.shape} vs {target_bin.shape}"
        )
    if not pred_bin.any() and not target_bin.any():
        return 1.0, 1.0
    if not pred_bin.any() or not target_bin.any():
        return 0.0, 0.0
    pred_u8 = pred_bin.astype(np.uint8)
    target_u8 = target_bin.astype(np.uint8)
    return float(medpy_jc(pred_u8, target_u8)), float(medpy_dc(pred_u8, target_u8))


def _binary_mask_pairs(output, target):
    """Threshold logits/targets and return aligned lists of boolean masks."""
    if torch.is_tensor(output):
        output = torch.sigmoid(output).detach().cpu().numpy()
    if torch.is_tensor(target):
        target = target.detach().cpu().numpy()

    output_masks = list(_iter_binary_masks(np.asarray(output) > 0.5))
    target_masks = list(_iter_binary_masks(np.asarray(target) > 0.5))
    if len(output_masks) != len(target_masks):
        raise ValueError(
            f"Batch mismatch for metrics: {len(output_masks)} vs {len(target_masks)}"
        )
    return output_masks, target_masks


def per_case_binary_metrics(output, target) -> list[dict]:
    """Per-sample metrics for a batch, with explicit degeneracy bookkeeping.

    ``hd95``/``assd`` carry the image-diagonal penalty when exactly one of
    (prediction, target) is empty. ``boundary_defined`` marks the cases where
    both masks are non-empty, i.e. where the surface distance is a genuine
    boundary measurement rather than a miss penalty. Aggregate over
    ``boundary_defined`` to report HD95 that is not confounded by miss rate.
    """
    output_masks, target_masks = _binary_mask_pairs(output, target)

    records: list[dict] = []
    for pred_mask, target_mask in zip(output_masks, target_masks):
        iou, dice = _safe_jaccard_dice(pred_mask, target_mask)
        hd95, assd = _safe_hd95_assd(pred_mask, target_mask)
        pred_empty = not bool(pred_mask.any())
        target_empty = not bool(target_mask.any())
        records.append(
            {
                "iou": float(iou),
                "dice": float(dice),
                "hd95": float(hd95),
                "assd": float(assd),
                "pred_empty": bool(pred_empty),
                "target_empty": bool(target_empty),
                "boundary_defined": bool(not pred_empty and not target_empty),
                "pred_area": int(np.count_nonzero(pred_mask)),
                "target_area": int(np.count_nonzero(target_mask)),
            }
        )
    return records


def hd95_assd(output, target):
    records = per_case_binary_metrics(output, target)
    return (
        float(np.mean([r["hd95"] for r in records])),
        float(np.mean([r["assd"] for r in records])),
    )


def iou_score(output, target):
    output_masks, target_masks = _binary_mask_pairs(output, target)
    iou_vals = []
    dice_vals = []
    for pred_mask, target_mask in zip(output_masks, target_masks):
        iou, dice = _safe_jaccard_dice(pred_mask, target_mask)
        iou_vals.append(iou)
        dice_vals.append(dice)
    return float(np.mean(iou_vals)), float(np.mean(dice_vals))


def dice_coef(output, target):
    output_masks, target_masks = _binary_mask_pairs(output, target)
    scores = []
    for pred_mask, target_mask in zip(output_masks, target_masks):
        _, dice = _safe_jaccard_dice(pred_mask, target_mask)
        scores.append(dice)
    return float(np.mean(scores))


def _output_logits_to_labels(output) -> np.ndarray:
    if torch.is_tensor(output):
        if output.ndim != 4:
            raise ValueError(
                f"Expected output logits with shape (B,C,H,W), got {tuple(output.shape)}"
            )
        return torch.argmax(torch.softmax(output, dim=1), dim=1).detach().cpu().numpy()

    arr = np.asarray(output)
    if arr.ndim != 4:
        raise ValueError(
            f"Expected output logits array with shape (B,C,H,W), got {arr.shape}"
        )
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp, axis=1, keepdims=True)
    return np.argmax(probs, axis=1)


def _target_to_labels(target) -> np.ndarray:
    if torch.is_tensor(target):
        arr = target.detach().cpu().numpy()
    else:
        arr = np.asarray(target)

    if arr.ndim == 4:
        if arr.shape[1] == 1:
            return arr[:, 0].astype(np.int64)
        return np.argmax(arr, axis=1).astype(np.int64)
    if arr.ndim == 3:
        return arr.astype(np.int64)
    if arr.ndim == 2:
        return arr[np.newaxis, ...].astype(np.int64)
    raise ValueError(
        f"Unsupported target array rank for multiclass metrics: {arr.ndim}"
    )


def _resolve_multiclass_indices(
    num_classes: int,
    class_indices: list[int] | tuple[int, ...] | None,
    include_background: bool,
) -> list[int]:
    if class_indices is None:
        start = 0 if include_background else 1
        indices = list(range(start, int(num_classes)))
    else:
        indices = [
            int(idx) for idx in class_indices if 0 <= int(idx) < int(num_classes)
        ]
    if not indices:
        return [0]
    return indices


def _infer_num_classes(
    output, target, pred_labels: np.ndarray, target_labels: np.ndarray
) -> int:
    if torch.is_tensor(output) and output.ndim == 4:
        return int(output.shape[1])
    out_arr = np.asarray(output)
    if out_arr.ndim == 4:
        return int(out_arr.shape[1])
    tgt_arr = np.asarray(
        target.detach().cpu().numpy() if torch.is_tensor(target) else target
    )
    if tgt_arr.ndim == 4:
        return int(tgt_arr.shape[1])
    max_label = int(max(np.max(pred_labels), np.max(target_labels)))
    return max_label + 1


def iou_score_multiclass(
    output,
    target,
    class_indices: list[int] | tuple[int, ...] | None = None,
    include_background: bool = False,
) -> tuple[float, float]:
    pred_labels = _output_logits_to_labels(output)
    target_labels = _target_to_labels(target)
    if pred_labels.shape != target_labels.shape:
        raise ValueError(
            f"Shape mismatch for multiclass overlap metrics: {pred_labels.shape} vs {target_labels.shape}"
        )

    num_classes = _infer_num_classes(output, target, pred_labels, target_labels)
    eval_indices = _resolve_multiclass_indices(
        num_classes=num_classes,
        class_indices=class_indices,
        include_background=include_background,
    )

    class_iou_means = []
    class_dice_means = []
    for cls_idx in eval_indices:
        iou_vals = []
        dice_vals = []
        for sample_idx in range(pred_labels.shape[0]):
            pred_mask = pred_labels[sample_idx] == cls_idx
            target_mask = target_labels[sample_idx] == cls_idx
            iou, dice = _safe_jaccard_dice(pred_mask, target_mask)
            iou_vals.append(iou)
            dice_vals.append(dice)
        class_iou_means.append(float(np.mean(iou_vals)))
        class_dice_means.append(float(np.mean(dice_vals)))

    return float(np.mean(class_iou_means)), float(np.mean(class_dice_means))


def hd95_assd_multiclass(
    output,
    target,
    class_indices: list[int] | tuple[int, ...] | None = None,
    include_background: bool = False,
) -> tuple[float, float]:
    pred_labels = _output_logits_to_labels(output)
    target_labels = _target_to_labels(target)
    if pred_labels.shape != target_labels.shape:
        raise ValueError(
            f"Shape mismatch for multiclass boundary metrics: {pred_labels.shape} vs {target_labels.shape}"
        )

    num_classes = _infer_num_classes(output, target, pred_labels, target_labels)
    eval_indices = _resolve_multiclass_indices(
        num_classes=num_classes,
        class_indices=class_indices,
        include_background=include_background,
    )

    class_hd95_means = []
    class_assd_means = []
    for cls_idx in eval_indices:
        hd95_vals = []
        assd_vals = []
        for sample_idx in range(pred_labels.shape[0]):
            pred_mask = pred_labels[sample_idx] == cls_idx
            target_mask = target_labels[sample_idx] == cls_idx
            hd95, assd = _safe_hd95_assd(pred_mask, target_mask)
            hd95_vals.append(hd95)
            assd_vals.append(assd)
        class_hd95_means.append(float(np.mean(hd95_vals)))
        class_assd_means.append(float(np.mean(assd_vals)))

    return float(np.mean(class_hd95_means)), float(np.mean(class_assd_means))


def per_case_multiclass_metrics(
    output,
    target,
    class_indices: list[int] | tuple[int, ...] | None = None,
    include_background: bool = False,
) -> list[dict]:
    """Per-sample macro-averaged multiclass metrics, plus per-class breakdown.

    Mirrors ``per_case_binary_metrics``: the macro values match what
    ``iou_score_multiclass``/``hd95_assd_multiclass`` report in aggregate, and
    ``boundary_defined`` is True only when every evaluated class is non-empty in
    both prediction and target for that sample.
    """
    pred_labels = _output_logits_to_labels(output)
    target_labels = _target_to_labels(target)
    if pred_labels.shape != target_labels.shape:
        raise ValueError(
            f"Shape mismatch for multiclass per-case metrics: "
            f"{pred_labels.shape} vs {target_labels.shape}"
        )

    num_classes = _infer_num_classes(output, target, pred_labels, target_labels)
    eval_indices = _resolve_multiclass_indices(
        num_classes=num_classes,
        class_indices=class_indices,
        include_background=include_background,
    )

    records: list[dict] = []
    for sample_idx in range(pred_labels.shape[0]):
        record: dict = {}
        ious, dices, hd95s, assds = [], [], [], []
        all_defined = True
        any_pred_empty = False
        for cls_idx in eval_indices:
            pred_mask = pred_labels[sample_idx] == cls_idx
            target_mask = target_labels[sample_idx] == cls_idx
            iou, dice = _safe_jaccard_dice(pred_mask, target_mask)
            hd95, assd = _safe_hd95_assd(pred_mask, target_mask)
            pred_empty = not bool(pred_mask.any())
            target_empty = not bool(target_mask.any())
            all_defined = all_defined and not pred_empty and not target_empty
            any_pred_empty = any_pred_empty or pred_empty
            ious.append(iou)
            dices.append(dice)
            hd95s.append(hd95)
            assds.append(assd)
            record[f"dice_c{cls_idx}"] = float(dice)
            record[f"iou_c{cls_idx}"] = float(iou)
            record[f"hd95_c{cls_idx}"] = float(hd95)
            record[f"assd_c{cls_idx}"] = float(assd)

        record.update(
            {
                "iou": float(np.mean(ious)),
                "dice": float(np.mean(dices)),
                "hd95": float(np.mean(hd95s)),
                "assd": float(np.mean(assds)),
                "pred_empty": bool(any_pred_empty),
                "target_empty": False,
                "boundary_defined": bool(all_defined),
            }
        )
        records.append(record)
    return records
