from __future__ import annotations

from collections import OrderedDict
import math
import sys

import numpy as np
import torch
from tqdm import tqdm

from .meters import AverageMeter
from .metrics import (
    iou_score,
    iou_score_multiclass,
    per_case_binary_metrics,
    per_case_multiclass_metrics,
)


def _use_tqdm(progress_mode: str) -> bool:
    mode = str(progress_mode).lower()
    if mode == "tqdm":
        return True
    if mode == "off" or mode == "milestone":
        return False
    return bool(sys.stdout.isatty())


def _milestone_steps(total_steps: int, updates: int) -> list[int]:
    if total_steps <= 0:
        return []
    target = max(1, min(20, int(updates)))
    points = set()
    for i in range(1, target + 1):
        points.add(int(math.ceil((i * total_steps) / target)))
    for frac in (0.25, 0.50, 0.75, 1.0):
        points.add(int(math.ceil(total_steps * frac)))
    return sorted(p for p in points if 1 <= p <= total_steps)


def _milestone_log(phase: str, step: int, total_steps: int, stats: OrderedDict) -> None:
    pct = (100.0 * float(step) / float(total_steps)) if total_steps > 0 else 0.0
    parts = [
        f"[progress][{phase}]",
        f"step={step}/{total_steps}",
        f"pct={pct:.1f}",
    ]
    for key, value in stats.items():
        parts.append(f"{key}={value:.4f}")
    print(" ".join(parts))


def _use_camus_multiclass_eval(eval_mode: str) -> bool:
    return str(eval_mode).lower() == "camus_multiclass"


def _clear_gate_aux_losses(model: torch.nn.Module) -> None:
    """Clear per-batch gate aux losses after optimizer step bookkeeping."""
    if hasattr(model, "_last_gate_balance"):
        model._last_gate_balance = None


def train_epoch(
    train_loader,
    model,
    criterion,
    optimizer,
    device,
    gate_balance_weight: float = 0.0,
    amp: bool = False,
    scaler: torch.cuda.amp.GradScaler | None = None,
    progress_mode: str = "auto",
    progress_updates: int = 8,
    progress_mininterval: float = 5.0,
    progress_leave: bool = False,
    eval_mode: str = "binary_union",
):
    avg_meters = {"loss": AverageMeter(), "iou": AverageMeter(), "dice": AverageMeter()}
    model.train()
    amp_enabled = bool(amp and str(device).startswith("cuda"))
    active_scaler = scaler if amp_enabled else None

    total_steps = len(train_loader)
    use_tqdm = _use_tqdm(progress_mode)
    pbar = None
    milestones: list[int] = []
    next_milestone_idx = 0
    if use_tqdm:
        pbar = tqdm(
            total=total_steps,
            mininterval=float(progress_mininterval),
            leave=bool(progress_leave),
            dynamic_ncols=True,
        )
    elif str(progress_mode).lower() in ("milestone", "auto"):
        milestones = _milestone_steps(total_steps, progress_updates)

    for step_idx, (images, targets) in enumerate(train_loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            output = model(images)
            loss = criterion(output, targets)
            if gate_balance_weight:
                gate_balance = getattr(model, "_last_gate_balance", None)
                if gate_balance is not None:
                    loss = loss + float(gate_balance_weight) * gate_balance

        if active_scaler is not None:
            active_scaler.scale(loss).backward()
            active_scaler.step(optimizer)
            active_scaler.update()
        else:
            loss.backward()
            optimizer.step()

        if _use_camus_multiclass_eval(eval_mode):
            iou, dice = iou_score_multiclass(output.float(), targets.float())
        else:
            iou, dice = iou_score(output.float(), targets.float())
        _clear_gate_aux_losses(model)

        avg_meters["loss"].update(loss.item(), images.size(0))
        avg_meters["iou"].update(iou, images.size(0))
        avg_meters["dice"].update(dice, images.size(0))

        postfix = OrderedDict((name, meter.avg) for name, meter in avg_meters.items())
        current_step = step_idx + 1
        if pbar is not None:
            pbar.set_postfix(postfix)
            pbar.update(1)
        elif milestones and next_milestone_idx < len(milestones):
            if current_step >= milestones[next_milestone_idx]:
                _milestone_log("train", current_step, total_steps, postfix)
                next_milestone_idx += 1
    if pbar is not None:
        pbar.close()

    return OrderedDict((name, meter.avg) for name, meter in avg_meters.items())


def validate_epoch(
    val_loader,
    model,
    criterion,
    device,
    compute_boundary_metrics: bool = False,
    progress_mode: str = "auto",
    progress_updates: int = 8,
    progress_mininterval: float = 5.0,
    progress_leave: bool = False,
    progress_phase: str = "val",
    eval_mode: str = "binary_union",
    per_case_sink: list | None = None,
):
    """Evaluate ``model``; optionally collect per-case records into ``per_case_sink``.

    When ``compute_boundary_metrics`` is set, metrics are computed per case and
    then aggregated, so the returned means are exactly the means of the records
    written to ``per_case_sink``. Two extra aggregates are reported alongside the
    penalised HD95/ASSD:

    ``hd95_defined``/``assd_defined``
        Averaged only over cases where both prediction and target are non-empty,
        i.e. genuine boundary distances rather than image-diagonal miss
        penalties.
    ``empty_pred_rate``
        Fraction of cases with an empty prediction. Because an empty prediction
        contributes the full image diagonal, this is the number that says whether
        an HD95 difference reflects boundary quality or miss rate.
    """
    avg_meters = {"loss": AverageMeter(), "iou": AverageMeter(), "dice": AverageMeter()}
    if compute_boundary_metrics:
        avg_meters["hd95"] = AverageMeter()
        avg_meters["assd"] = AverageMeter()
        avg_meters["hd95_defined"] = AverageMeter()
        avg_meters["assd_defined"] = AverageMeter()
        avg_meters["empty_pred_rate"] = AverageMeter()
    model.eval()
    case_offset = 0

    with torch.no_grad():
        total_steps = len(val_loader)
        use_tqdm = _use_tqdm(progress_mode)
        pbar = None
        milestones: list[int] = []
        next_milestone_idx = 0
        if use_tqdm:
            pbar = tqdm(
                total=total_steps,
                mininterval=float(progress_mininterval),
                leave=bool(progress_leave),
                dynamic_ncols=True,
            )
        elif str(progress_mode).lower() in ("milestone", "auto"):
            milestones = _milestone_steps(total_steps, progress_updates)

        for step_idx, (images, targets) in enumerate(val_loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            output = model(images)
            loss = criterion(output, targets)
            batch_size = images.size(0)

            if compute_boundary_metrics:
                # Single per-case pass, so the reported means are by construction
                # the means of the exported per-case records.
                if _use_camus_multiclass_eval(eval_mode):
                    records = per_case_multiclass_metrics(output, targets)
                else:
                    records = per_case_binary_metrics(output, targets)

                iou = float(np.mean([r["iou"] for r in records]))
                dice = float(np.mean([r["dice"] for r in records]))
                hd95 = float(np.mean([r["hd95"] for r in records]))
                assd = float(np.mean([r["assd"] for r in records]))

                defined = [r for r in records if r["boundary_defined"]]
                n_empty = sum(1 for r in records if r["pred_empty"])

                avg_meters["hd95"].update(hd95, batch_size)
                avg_meters["assd"].update(assd, batch_size)
                avg_meters["empty_pred_rate"].update(
                    float(n_empty) / float(len(records)), len(records)
                )
                if defined:
                    avg_meters["hd95_defined"].update(
                        float(np.mean([r["hd95"] for r in defined])), len(defined)
                    )
                    avg_meters["assd_defined"].update(
                        float(np.mean([r["assd"] for r in defined])), len(defined)
                    )

                if per_case_sink is not None:
                    for offset, record in enumerate(records):
                        enriched = dict(record)
                        enriched["case_index"] = case_offset + offset
                        per_case_sink.append(enriched)
                case_offset += len(records)
            else:
                if _use_camus_multiclass_eval(eval_mode):
                    iou, dice = iou_score_multiclass(output, targets)
                else:
                    iou, dice = iou_score(output, targets)

            avg_meters["loss"].update(loss.item(), batch_size)
            avg_meters["iou"].update(iou, batch_size)
            avg_meters["dice"].update(dice, batch_size)

            postfix = OrderedDict(
                (name, meter.avg) for name, meter in avg_meters.items()
            )
            current_step = step_idx + 1
            if pbar is not None:
                pbar.set_postfix(postfix)
                pbar.update(1)
            elif milestones and next_milestone_idx < len(milestones):
                if current_step >= milestones[next_milestone_idx]:
                    _milestone_log(progress_phase, current_step, total_steps, postfix)
                    next_milestone_idx += 1
        if pbar is not None:
            pbar.close()

    # A meter that never fired must not report 0.0 -- for HD95 that reads as a
    # perfect score when it actually means "no case had a defined boundary".
    return OrderedDict(
        (name, meter.avg if meter.count > 0 else float("nan"))
        for name, meter in avg_meters.items()
    )
