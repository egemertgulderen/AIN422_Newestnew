# src/evaluation/rollout_npe.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.serialization import add_safe_globals

from src.models.npe import NeuralPhysicsEngine, NPEConfig
from src.data.npe_dataset import NPEDatasetConfig


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def set_seed(seed: int):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_npe_from_checkpoint(
    ckpt_path: Path,
    device: torch.device,
) -> Tuple[NeuralPhysicsEngine, dict]:
    """
    Load NPE model + config from a training checkpoint.

    PyTorch 2.6+ uses weights_only=True by default in torch.load, which
    disallows unpickling arbitrary Python objects (like our NPEConfig
    dataclass). We explicitly allowlist NPEConfig as a safe global.
    """
    add_safe_globals([NPEConfig])
    ckpt = torch.load(ckpt_path, map_location=device)

    cfg_obj = ckpt.get("npe_cfg", None)
    if cfg_obj is None:
        raise ValueError("Checkpoint does not contain 'npe_cfg'.")

    # npe_cfg may be a dataclass or a plain dict depending on how it was saved
    if isinstance(cfg_obj, dict):
        cfg_dict = cfg_obj
    else:
        from dataclasses import asdict

        cfg_dict = asdict(cfg_obj)

    npe_cfg = NPEConfig(**cfg_dict)
    model = NeuralPhysicsEngine(npe_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    model.eval()
    return model, cfg_dict


def compute_context_mask_one(
    this_past: np.ndarray,        # (num_past, D)
    context_past: np.ndarray,     # (num_context, num_past, D)
    ds_cfg: NPEDatasetConfig,
) -> np.ndarray:
    """
    Same neighborhood logic as NPETrajectoryDataset._compute_context_mask.

    Uses distance at last past timestep, in pixels:
        dist_world = ||pos_i - pos_j|| * position_normalize
        neighbor if dist_world <= nbrhd_size * ball_radius
    """
    num_context = context_past.shape[0]
    mask = np.ones((num_context,), dtype=np.float32)

    if not ds_cfg.use_neighborhood:
        return mask

    this_last = this_past[ds_cfg.num_past - 1]      # (D,)
    this_pos_norm = this_last[0:2]                 # (x_norm, y_norm)

    context_last = context_past[:, ds_cfg.num_past - 1, :]  # (num_context, D)
    context_pos_norm = context_last[:, 0:2]

    diff_norm = context_pos_norm - this_pos_norm[None, :]
    dist_norm = np.linalg.norm(diff_norm, axis=1)          # (num_context,)

    pnc = float(ds_cfg.position_normalize)
    dist_world = dist_norm * pnc

    threshold = ds_cfg.nbrhd_size * ds_cfg.ball_radius     # e.g. 3.5 * 60
    mask[dist_world > threshold] = 0.0

    return mask


# ---------------------------------------------------------------------
# Core rollout logic with metrics
# ---------------------------------------------------------------------
def rollout_single_trajectory(
    traj: np.ndarray,            # (T, N, D) normalized
    model: NeuralPhysicsEngine,
    npe_cfg: NPEConfig,
    ds_cfg: NPEDatasetConfig,
    horizon: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Roll out the NPE on a single trajectory for `horizon` steps.

    Returns:
        vel_se_per_step:      (H,) sum of squared error for vx,vy at each step
        vel_count_per_step:   (H,) number of scalar velocity components
        cos_sum_per_step:     (H,) sum of cosine similarities (one per object)
        cos_count_per_step:   (H,) number of cosine terms
        mag_sum_per_step:     (H,) sum of relative magnitude errors
        mag_count_per_step:   (H,) number of magnitude terms
    """
    T, N, D = traj.shape
    num_past = npe_cfg["num_past"]
    num_future = npe_cfg["num_future"]
    assert num_future == 1, "This rollout assumes num_future=1 (Section 3.1)."

    # We can't predict beyond available timesteps
    max_horizon = T - num_past
    H = min(horizon, max_horizon)

    # Initialize past window with ground truth (shape: num_past, N, D)
    past = traj[0:num_past].copy()  # (num_past, N, D)

    # Arrays to accumulate squared error and other metrics
    vel_se_per_step = np.zeros((H,), dtype=np.float64)
    vel_count_per_step = np.zeros((H,), dtype=np.float64)

    cos_sum_per_step = np.zeros((H,), dtype=np.float64)
    cos_count_per_step = np.zeros((H,), dtype=np.float64)

    mag_sum_per_step = np.zeros((H,), dtype=np.float64)
    mag_count_per_step = np.zeros((H,), dtype=np.float64)

    pnc = float(ds_cfg.position_normalize)
    vnc = 60.0  # velocity_normalize_constant (fixed in our setup)
    eps = 1e-8

    # Rollout for H steps
    for step_idx in range(H):
        t_pred = num_past + step_idx  # absolute timestep in this trajectory

        # Container for predicted next states at this step (for all objects)
        next_states = np.zeros((N, D), dtype=np.float32)

        for obj_idx in range(N):
            # this_past_raw: (num_past, D)
            this_past_raw = past[:, obj_idx, :]                 # (num_past, D)

            # context: all j != obj_idx
            context_indices = [j for j in range(N) if j != obj_idx]
            context_past_raw = past[:, context_indices, :]      # (num_past, num_context, D)
            context_past_raw = np.transpose(context_past_raw, (1, 0, 2))

            # Neighbor mask
            context_mask_np = compute_context_mask_one(
                this_past=this_past_raw,
                context_past=context_past_raw,
                ds_cfg=ds_cfg,
            )  # (num_context,)

            # To torch
            this_past_t = torch.from_numpy(this_past_raw).unsqueeze(0).to(device)          # (1, num_past, D)
            context_past_t = torch.from_numpy(context_past_raw).unsqueeze(0).to(device)    # (1, num_context, num_past, D)
            context_mask_t = torch.from_numpy(context_mask_np).unsqueeze(0).to(device)     # (1, num_context)

            with torch.no_grad():
                pred_rel = model(this_past_t, context_past_t, context_mask_t)  # (1, 1, D)

            pred_rel_np = pred_rel.squeeze(0).squeeze(0).cpu().numpy()        # (D,)

            # ------------------------------------------------------------------
            # Relative -> Absolute (data_process.relative_pair with rta=true)
            # future_abs[0:4] = future_rel[0:4] + past_last[0:4]
            # ------------------------------------------------------------------
            last_past = this_past_raw[num_past - 1]          # (D,)
            pred_abs = pred_rel_np.copy()
            pred_abs[0:4] = pred_rel_np[0:4] + last_past[0:4]
            if D > 4:
                pred_abs[4] = last_past[4]  # mass/property: copy

            # ------------------------------------------------------------------
            # Update position like model:update_position (num_future=1 case)
            # ------------------------------------------------------------------
            # lastpos_px, lastvel_px
            last_pos_px = last_past[0:2] * pnc
            last_vel_px = last_past[2:4] * vnc

            # predicted absolute velocity at future step in px
            curr_vel_px = pred_abs[2:4] * vnc

            # For num_future=1, update_position integrator uses lastvel
            # to move from lastpos to next position:
            #   pos[2] = pos[1] + vel[1]
            next_pos_px = last_pos_px + last_vel_px

            # Normalize back
            next_pos_norm = next_pos_px / pnc
            next_vel_norm = curr_vel_px / vnc

            # Build next state (normalized)
            next_state = np.zeros((D,), dtype=np.float32)
            next_state[0:2] = next_pos_norm
            next_state[2:4] = next_vel_norm
            if D > 4:
                next_state[4] = last_past[4]  # mass/properties unchanged

            next_states[obj_idx, :] = next_state

            # ---------------- Metrics (velocity only) ------------------
            gt_vel = traj[t_pred, obj_idx, 2:4]     # ground truth normalized
            v_pred = next_vel_norm
            v_gt = gt_vel

            # MSE
            se = np.sum((v_pred - v_gt) ** 2)
            vel_se_per_step[step_idx] += se
            vel_count_per_step[step_idx] += v_gt.size  # 2

            # Cosine similarity
            dot = float(np.dot(v_pred, v_gt))
            norm_pred = float(np.linalg.norm(v_pred))
            norm_gt = float(np.linalg.norm(v_gt))
            if norm_pred > eps and norm_gt > eps:
                cos_val = dot / (norm_pred * norm_gt)
            else:
                cos_val = 0.0
            cos_sum_per_step[step_idx] += cos_val
            cos_count_per_step[step_idx] += 1.0

            # Relative error in magnitude
            mag_pred = norm_pred
            mag_gt = norm_gt
            if mag_gt > eps:
                relmag = abs(mag_pred - mag_gt) / mag_gt
            else:
                relmag = 0.0
            mag_sum_per_step[step_idx] += relmag
            mag_count_per_step[step_idx] += 1.0

        # Update past window: slide and append predicted next_states
        if num_past > 1:
            new_past = np.empty_like(past)
            new_past[0 : num_past - 1] = past[1:num_past]
            new_past[num_past - 1] = next_states
            past = new_past
        else:
            past[0] = next_states

    return (
        vel_se_per_step,
        vel_count_per_step,
        cos_sum_per_step,
        cos_count_per_step,
        mag_sum_per_step,
        mag_count_per_step,
    )


def rollout_dataset(
    trajectories: np.ndarray,            # (num_traj, T, N, D)
    model: NeuralPhysicsEngine,
    npe_cfg: dict,
    ds_cfg: NPEDatasetConfig,
    horizon: int,
    num_trajectories: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run rollout on up to `num_trajectories` trajectories and aggregate per-step metrics.
    """
    num_traj, T, N, D = trajectories.shape
    K = min(num_trajectories, num_traj)

    vel_se_total = None
    vel_count_total = None
    cos_sum_total = None
    cos_count_total = None
    mag_sum_total = None
    mag_count_total = None

    for k in range(K):
        traj = trajectories[k]  # (T, N, D)
        (
            vel_se,
            vel_count,
            cos_sum,
            cos_count,
            mag_sum,
            mag_count,
        ) = rollout_single_trajectory(
            traj=traj,
            model=model,
            npe_cfg=npe_cfg,
            ds_cfg=ds_cfg,
            horizon=horizon,
            device=device,
        )

        if vel_se_total is None:
            vel_se_total = vel_se
            vel_count_total = vel_count
            cos_sum_total = cos_sum
            cos_count_total = cos_count
            mag_sum_total = mag_sum
            mag_count_total = mag_count
        else:
            vel_se_total += vel_se
            vel_count_total += vel_count
            cos_sum_total += cos_sum
            cos_count_total += cos_count
            mag_sum_total += mag_sum
            mag_count_total += mag_count

    return (
        vel_se_total,
        vel_count_total,
        cos_sum_total,
        cos_count_total,
        mag_sum_total,
        mag_count_total,
    )


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-step rollout evaluation for NPE (Section 3.1)."
    )

    parser.add_argument(
        "--dataset-path",
        type=str,
        required=True,
        help="Path to .pkl dataset (e.g., balls_n3_t30_ex1000_m_dim5.pkl)",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        required=True,
        help="Path to trained NPE checkpoint (e.g., npe_best_iter5000.pt)",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=30,
        help="Number of rollout steps (will be clipped to T - num_past).",
    )
    parser.add_argument(
        "--num-trajectories",
        type=int,
        default=50,
        help="Number of trajectories to evaluate.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help='Device to use: "cuda" or "cpu".',
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Random seed.",
    )
    parser.add_argument(
        "--save-metrics",
        type=str,
        default=None,
        help="Optional .npz path to save rollout metrics (for plotting).",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"Using device: {device}")

    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)

    ckpt_path = Path(args.checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)

    # ------------------ Load data ------------------
    import pickle

    with open(dataset_path, "rb") as f:
        data = pickle.load(f)

    trajectories = data["trajectories"]  # (num_traj, T, N, D)
    metadata = data["metadata"]

    num_traj, T, N, D = trajectories.shape
    print(f"Loaded dataset: {dataset_path}")
    print(f"  trajectories: num_traj={num_traj}, T={T}, N={N}, D={D}")

    # ------------------ Load model ------------------
    model, npe_cfg_dict = load_npe_from_checkpoint(ckpt_path, device)
    npe_cfg = npe_cfg_dict
    print("Loaded NPE model from checkpoint:", ckpt_path)

    # ------------------ Dataset config for rollout ------------------
    ds_cfg = NPEDatasetConfig(
        object_dim=D,
        num_past=npe_cfg["num_past"],
        num_future=npe_cfg["num_future"],
        relative=True,  # Section 3.1 uses relative coordinates
        position_normalize=metadata.get("position_normalize", 800.0),
        ball_radius=metadata.get("ball_radius", 60.0),
        nbrhd_size=3.5,
        use_neighborhood=True,
    )

    # ------------------ Rollout ------------------
    (
        vel_se_total,
        vel_count_total,
        cos_sum_total,
        cos_count_total,
        mag_sum_total,
        mag_count_total,
    ) = rollout_dataset(
        trajectories=trajectories,
        model=model,
        npe_cfg=npe_cfg,
        ds_cfg=ds_cfg,
        horizon=args.horizon,
        num_trajectories=args.num_trajectories,
        device=device,
    )

    # Clip horizon based on counts (in case some steps have zero count)
    eps = 1e-8
    valid_mask = vel_count_total > 0
    horizons = np.arange(1, len(vel_se_total) + 1)[valid_mask]

    vel_mse_per_step = vel_se_total[valid_mask] / (vel_count_total[valid_mask] + eps)
    cos_per_step = cos_sum_total[valid_mask] / (cos_count_total[valid_mask] + eps)
    mag_per_step = mag_sum_total[valid_mask] / (mag_count_total[valid_mask] + eps)

    print("\nVelocity MSE vs rollout horizon:")
    for h, mse in zip(horizons, vel_mse_per_step):
        print(f"  step {h:2d}: vel MSE = {mse:.6e}")

    print("\nCosine similarity vs rollout horizon:")
    for h, cs in zip(horizons, cos_per_step):
        print(f"  step {h:2d}: cos = {cs:.6e}")

    print("\nRelative magnitude error vs rollout horizon:")
    for h, rm in zip(horizons, mag_per_step):
        print(f"  step {h:2d}: rel |v| error = {rm:.6e}")

    # Overall averages (mostly for debugging)
    overall_mse = vel_se_total.sum() / (vel_count_total.sum() + eps)
    overall_cos = cos_sum_total.sum() / (cos_count_total.sum() + eps)
    overall_mag = mag_sum_total.sum() / (mag_count_total.sum() + eps)

    print(f"\nOverall averages across horizons:")
    print(f"  Velocity MSE       : {overall_mse:.6e}")
    print(f"  Cosine similarity  : {overall_cos:.6e}")
    print(f"  Rel |v| error      : {overall_mag:.6e}")

    # Optional save for plotting
    if args.save_metrics is not None:
        out_path = Path(args.save_metrics)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_path,
            horizons=horizons,
            vel_mse=vel_mse_per_step,
            cosine=cos_per_step,
            rel_mag_err=mag_per_step,
            overall_mse=overall_mse,
            overall_cos=overall_cos,
            overall_rel_mag_err=overall_mag,
        )
        print(f"\nSaved rollout metrics to {out_path}")


if __name__ == "__main__":
    main()
