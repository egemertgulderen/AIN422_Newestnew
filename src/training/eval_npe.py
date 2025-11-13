# src/training/eval_npe.py

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.npe import NeuralPhysicsEngine


@torch.no_grad()
def evaluate_velocity_mse(
    model: NeuralPhysicsEngine,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """
    Evaluate the model on a dataset by computing MSE on the *velocity*
    components of the target (dims 2:4 in the 5D state).

    This mirrors npe.lua, where the loss is computed on velocities (and
    angular velocities; here we only have linear vx, vy).

    Args:
        model:      trained NeuralPhysicsEngine
        dataloader: DataLoader yielding
                    (this_past, context_past, y_future, context_mask)
        device:     torch.device("cuda") or torch.device("cpu")

    Returns:
        mean_mse:   scalar float, averaged over all examples and timesteps
    """
    model.eval()
    total_se = 0.0
    total_elems = 0

    for batch in dataloader:
        this_past, context_past, y_future, context_mask = batch

        this_past = this_past.to(device)          # (B, num_past, 5)
        context_past = context_past.to(device)    # (B, N-1, num_past, 5)
        y_future = y_future.to(device)            # (B, num_future, 5)
        context_mask = context_mask.to(device)    # (B, N-1)

        pred_future = model(this_past, context_past, context_mask)  # (B, 1, 5)

        # We only care about velocity components (vx, vy),
        # which are dims 2 and 3 in our 5D state: [x, y, vx, vy, m].
        pred_vel = pred_future[..., 2:4]  # (B, num_future, 2)
        gt_vel = y_future[..., 2:4]       # same shape

        # Sum of squared errors (no reduction), then accumulate.
        se = F.mse_loss(pred_vel, gt_vel, reduction="sum").item()
        n = pred_vel.numel()

        total_se += se
        total_elems += n

    mean_mse = total_se / max(1, total_elems)
    return mean_mse
