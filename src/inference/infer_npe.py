# src/inference/infer_npe.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.serialization import add_safe_globals

from src.models.npe import NeuralPhysicsEngine, NPEConfig
from src.data.npe_dataset import NPEDatasetConfig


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
) -> Tuple[NeuralPhysicsEngine, NPEConfig]:
    add_safe_globals([NPEConfig])
    ckpt = torch.load(ckpt_path, map_location=device)

    cfg_obj = ckpt.get("npe_cfg", None)
    if cfg_obj is None:
        raise ValueError("Checkpoint missing 'npe_cfg'")

    if isinstance(cfg_obj, dict):
        cfg_dict = cfg_obj
    else:
        from dataclasses import asdict
        cfg_dict = asdict(cfg_obj)

    npe_cfg = NPEConfig(**cfg_dict)
    model = NeuralPhysicsEngine(npe_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, npe_cfg


def compute_context_mask_one(
    this_past: np.ndarray,
    context_past: np.ndarray,
    ds_cfg: NPEDatasetConfig,
) -> np.ndarray:
    num_context = context_past.shape[0]
    mask = np.ones((num_context,), dtype=np.float32)

    if not ds_cfg.use_neighborhood:
        return mask

    this_last = this_past[ds_cfg.num_past - 1]
    this_pos_norm = this_last[0:2]

    context_last = context_past[:, ds_cfg.num_past - 1, :]
    context_pos_norm = context_last[:, 0:2]

    diff_norm = context_pos_norm - this_pos_norm[None, :]
    dist_norm = np.linalg.norm(diff_norm, axis=1)

    pnc = float(ds_cfg.position_normalize)
    dist_world = dist_norm * pnc

    threshold = ds_cfg.nbrhd_size * ds_cfg.ball_radius
    mask[dist_world > threshold] = 0.0
    return mask


def rollout_single_trajectory_with_states(
    traj: np.ndarray,
    model: NeuralPhysicsEngine,
    npe_cfg: NPEConfig,
    ds_cfg: NPEDatasetConfig,
    horizon: int,
    device: torch.device,
) -> np.ndarray:
    T, N, D = traj.shape
    num_past = npe_cfg.num_past
    num_future = npe_cfg.num_future
    assert num_future == 1

    max_horizon = T - num_past
    H = min(horizon, max_horizon)

    pred_traj = np.zeros_like(traj, dtype=np.float32)
    pred_traj[0:num_past] = traj[0:num_past]

    past = traj[0:num_past].copy()
    pnc = float(ds_cfg.position_normalize)
    vnc = 60.0

    for step_idx in range(H):
        t_pred = num_past + step_idx
        next_states = np.zeros((N, D), dtype=np.float32)

        for obj_idx in range(N):
            this_past_raw = past[:, obj_idx, :]
            context_indices = [j for j in range(N) if j != obj_idx]
            context_past_raw = past[:, context_indices, :]
            context_past_raw = np.transpose(context_past_raw, (1, 0, 2))

            context_mask_np = compute_context_mask_one(this_past_raw, context_past_raw, ds_cfg)

            this_past_t = torch.from_numpy(this_past_raw).unsqueeze(0).to(device)
            context_past_t = torch.from_numpy(context_past_raw).unsqueeze(0).to(device)
            context_mask_t = torch.from_numpy(context_mask_np).unsqueeze(0).to(device)

            with torch.no_grad():
                pred_rel = model(this_past_t, context_past_t, context_mask_t)  # (1,1,D)

            pred_rel_np = pred_rel.squeeze(0).squeeze(0).cpu().numpy()
            last_past = this_past_raw[num_past - 1]

            pred_abs = pred_rel_np.copy()
            pred_abs[0:4] = pred_rel_np[0:4] + last_past[0:4]
            if D > 4:
                pred_abs[4] = last_past[4]

            last_pos_px = last_past[0:2] * pnc
            last_vel_px = last_past[2:4] * vnc
            curr_vel_px = pred_abs[2:4] * vnc

            next_pos_px = last_pos_px + last_vel_px
            next_pos_norm = next_pos_px / pnc
            next_vel_norm = curr_vel_px / vnc

            next_state = np.zeros((D,), dtype=np.float32)
            next_state[0:2] = next_pos_norm
            next_state[2:4] = next_vel_norm
            if D > 4:
                next_state[4] = last_past[4]
            next_states[obj_idx, :] = next_state

        pred_traj[t_pred] = next_states

        if num_past > 1:
            new_past = np.empty_like(past)
            new_past[0 : num_past - 1] = past[1:num_past]
            new_past[num_past - 1] = next_states
            past = new_past
        else:
            past[0] = next_states

    return pred_traj


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run NPE rollout inference on a single trajectory."
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        required=True,
        help="Path to .pkl dataset.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        required=True,
        help="Path to trained NPE checkpoint.",
    )
    parser.add_argument(
        "--traj-index",
        type=int,
        default=0,
        help="Trajectory index to run inference on.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=25,
        help="Number of rollout steps.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Output .npz path to save GT & predicted trajectories.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help='Device: "cuda" or "cpu".',
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Random seed.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"Using device: {device}")

    dataset_path = Path(args.dataset_path)
    ckpt_path = Path(args.checkpoint_path)
    out_path = Path(args.output_path)

    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)

    import pickle

    with open(dataset_path, "rb") as f:
        data = pickle.load(f)

    trajectories = data["trajectories"]  # (num_traj, T, N, D)
    metadata = data["metadata"]
    num_traj, T, N, D = trajectories.shape
    print(f"Loaded dataset: {dataset_path}")
    print(f"  trajectories: num_traj={num_traj}, T={T}, N={N}, D={D}")

    if not (0 <= args.traj_index < num_traj):
        raise ValueError(f"traj_index={args.traj_index} out of range [0,{num_traj-1}]")

    traj = trajectories[args.traj_index]

    model, npe_cfg = load_npe_from_checkpoint(ckpt_path, device)
    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"NPE config: {npe_cfg}")

    ds_cfg = NPEDatasetConfig(
        object_dim=D,
        num_past=npe_cfg.num_past,
        num_future=npe_cfg.num_future,
        relative=True,
        position_normalize=metadata.get("position_normalize", 800.0),
        ball_radius=metadata.get("ball_radius", 60.0),
        nbrhd_size=3.5,
        use_neighborhood=True,
    )

    pred_traj = rollout_single_trajectory_with_states(
        traj=traj,
        model=model,
        npe_cfg=npe_cfg,
        ds_cfg=ds_cfg,
        horizon=args.horizon,
        device=device,
    )

    # Compute simple per-step velocity MSE for info
    num_past = npe_cfg.num_past
    max_horizon = min(args.horizon, T - num_past)
    se_per_step = []
    count_per_step = []

    for step_idx in range(max_horizon):
        t = num_past + step_idx
        gt_vel = traj[t, :, 2:4]
        pred_vel = pred_traj[t, :, 2:4]
        se = np.sum((gt_vel - pred_vel) ** 2)
        count = gt_vel.size
        se_per_step.append(se)
        count_per_step.append(count)

    se_per_step = np.array(se_per_step)
    count_per_step = np.array(count_per_step)
    mse_per_step = se_per_step / np.maximum(1, count_per_step)
    overall_mse = se_per_step.sum() / np.maximum(1, count_per_step.sum())
    print("\nVelocity MSE per step:")
    for i, mse in enumerate(mse_per_step, start=1):
        print(f"  step {i:2d}: MSE={mse:.6e}")
    print(f"\nOverall average velocity MSE: {overall_mse:.6e}")

    # Save results
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        gt_traj=traj,
        pred_traj=pred_traj,
        metadata=metadata,
        npe_cfg=npe_cfg.__dict__,
    )
    print(f"\n✅ Saved GT & predicted trajectories to {out_path}")


if __name__ == "__main__":
    main()
