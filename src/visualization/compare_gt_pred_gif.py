# src/visualization/compare_gt_pred_gif.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle

from torch.serialization import add_safe_globals

from src.models.npe import NeuralPhysicsEngine, NPEConfig
from src.data.npe_dataset import NPEDatasetConfig


# ---------------------------------------------------------------------
# Utils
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
) -> Tuple[NeuralPhysicsEngine, NPEConfig]:
    """
    Load NPE model + config from a training checkpoint.

    Uses add_safe_globals(NPEConfig) to satisfy PyTorch 2.6+ safety checks.
    """
    add_safe_globals([NPEConfig])
    ckpt = torch.load(ckpt_path, map_location=device)

    cfg_obj = ckpt.get("npe_cfg", None)
    if cfg_obj is None:
        raise ValueError("Checkpoint does not contain 'npe_cfg'.")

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
# Rollout for a single trajectory (recording predictions)
# ---------------------------------------------------------------------
def rollout_single_trajectory_with_states(
    traj: np.ndarray,            # (T, N, D) normalized
    model: NeuralPhysicsEngine,
    npe_cfg: NPEConfig,
    ds_cfg: NPEDatasetConfig,
    horizon: int,
    device: torch.device,
) -> np.ndarray:
    """
    Roll out the NPE on a single trajectory for `horizon` steps and
    return predicted normalized states for each object and timestep.

    Returns:
        pred_traj: (T, N, D) normalized
            - For t < num_past, pred_traj[t] = traj[t] (ground truth).
            - For t >= num_past and t < num_past + horizon, pred_traj[t]
              is filled by NPE predictions (integrated positions + predicted vel).
            - For t >= num_past + horizon, pred_traj[t] is left as zeros
              (not used for visualization if you limit horizon).
    """
    T, N, D = traj.shape
    num_past = npe_cfg.num_past
    num_future = npe_cfg.num_future
    assert num_future == 1, "This rollout assumes num_future=1 (Section 3.1)."

    max_horizon = T - num_past
    H = min(horizon, max_horizon)

    # Initialize predicted trajectory with zeros, then copy GT past frames.
    pred_traj = np.zeros_like(traj, dtype=np.float32)
    pred_traj[0:num_past] = traj[0:num_past]

    # Use ground-truth past to bootstrap the first prediction.
    past = traj[0:num_past].copy()  # (num_past, N, D)

    pnc = float(ds_cfg.position_normalize)
    vnc = 60.0  # velocity_normalize_constant, fixed in our setup

    for step_idx in range(H):
        t_pred = num_past + step_idx  # absolute timestep index in [num_past, num_past+H)

        # Container for predicted next states (for all objects)
        next_states = np.zeros((N, D), dtype=np.float32)

        # Predict per object (B=1) to keep logic simple & faithful
        for obj_idx in range(N):
            this_past_raw = past[:, obj_idx, :]                  # (num_past, D)

            context_indices = [j for j in range(N) if j != obj_idx]
            num_context = len(context_indices)

            context_past_raw = past[:, context_indices, :]       # (num_past, num_context, D)
            context_past_raw = np.transpose(context_past_raw, (1, 0, 2))

            context_mask_np = compute_context_mask_one(
                this_past=this_past_raw,
                context_past=context_past_raw,
                ds_cfg=ds_cfg,
            )

            this_past_t = torch.from_numpy(this_past_raw).unsqueeze(0).to(device)          # (1, num_past, D)
            context_past_t = torch.from_numpy(context_past_raw).unsqueeze(0).to(device)    # (1, num_context, num_past, D)
            context_mask_t = torch.from_numpy(context_mask_np).unsqueeze(0).to(device)     # (1, num_context)

            with torch.no_grad():
                pred_rel = model(this_past_t, context_past_t, context_mask_t)   # (1, 1, D)

            pred_rel_np = pred_rel.squeeze(0).squeeze(0).cpu().numpy()          # (D,)

            # Relative -> absolute: future_abs[0:4] = future_rel[0:4] + last_past[0:4]
            last_past = this_past_raw[num_past - 1]     # (D,)
            pred_abs = pred_rel_np.copy()
            pred_abs[0:4] = pred_rel_np[0:4] + last_past[0:4]
            if D > 4:
                pred_abs[4] = last_past[4]              # copy mass/properties

            # Integrate position like model:update_position for num_future=1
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

        # Store predicted states in pred_traj
        pred_traj[t_pred] = next_states

        # Slide past window to include new prediction
        if num_past > 1:
            new_past = np.empty_like(past)
            new_past[0 : num_past - 1] = past[1:num_past]
            new_past[num_past - 1] = next_states
            past = new_past
        else:
            past[0] = next_states

    return pred_traj


# ---------------------------------------------------------------------
# Visualization (GT vs Pred GIF)
# ---------------------------------------------------------------------
def create_gt_vs_pred_gif(
    gt_traj: np.ndarray,          # (T, N, D) normalized
    pred_traj: np.ndarray,        # (T, N, D) normalized
    metadata: dict,
    start_t: int,
    horizon: int,
    output_gif: Path,
    fps: int = 10,
    show_traces: bool = True,
):
    """
    Create a GIF overlaying GT and predicted trajectories for a given
    time range [start_t, start_t + horizon].

    GT:   filled circles
    Pred: smaller outlined circles with dashed edges
    """
    T, N, D = gt_traj.shape
    end_t = min(start_t + horizon, T - 1)
    frames = end_t - start_t + 1

    pnc = float(metadata.get("position_normalize", 800.0))
    width = float(metadata.get("width", 800.0))
    height = float(metadata.get("height", 600.0))
    ball_radius = float(metadata.get("ball_radius", 60.0))

    # Un-normalize positions for selected window
    gt_x = gt_traj[start_t : end_t + 1, :, 0] * pnc   # (frames, N)
    gt_y = gt_traj[start_t : end_t + 1, :, 1] * pnc
    pred_x = pred_traj[start_t : end_t + 1, :, 0] * pnc
    pred_y = pred_traj[start_t : end_t + 1, :, 1] * pnc

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.invert_yaxis()
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.set_title("GT (filled) vs NPE Prediction (outlined)")

    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(N)]

    # GT circles (filled)
    gt_circles = []
    # Pred circles (outlined, dashed)
    pred_circles = []

    for obj_idx in range(N):
        gx0 = float(gt_x[0, obj_idx])
        gy0 = float(gt_y[0, obj_idx])
        px0 = float(pred_x[0, obj_idx])
        py0 = float(pred_y[0, obj_idx])

        gt_circle = Circle(
            (gx0, gy0),
            radius=ball_radius,
            facecolor=colors[obj_idx],
            edgecolor="k",
            alpha=0.5,
        )
        ax.add_patch(gt_circle)
        gt_circles.append(gt_circle)

        pred_circle = Circle(
            (px0, py0),
            radius=ball_radius * 0.6,
            facecolor="none",
            edgecolor=colors[obj_idx],
            linewidth=2.0,
            linestyle="--",
            alpha=0.9,
        )
        ax.add_patch(pred_circle)
        pred_circles.append(pred_circle)

    gt_traces = []
    pred_traces = []
    if show_traces:
        for obj_idx in range(N):
            (gt_line,) = ax.plot([], [], linewidth=1.5, alpha=0.6, color=colors[obj_idx])
            (pred_line,) = ax.plot([], [], linewidth=1.5, alpha=0.9, color=colors[obj_idx], linestyle="--")
            gt_traces.append(gt_line)
            pred_traces.append(pred_line)

    def init():
        for obj_idx in range(N):
            gt_circles[obj_idx].center = (float(gt_x[0, obj_idx]), float(gt_y[0, obj_idx]))
            pred_circles[obj_idx].center = (float(pred_x[0, obj_idx]), float(pred_y[0, obj_idx]))
            if show_traces:
                gt_traces[obj_idx].set_data([], [])
                pred_traces[obj_idx].set_data([], [])
        return gt_circles + pred_circles + gt_traces + pred_traces

    def update(frame_idx: int):
        for obj_idx in range(N):
            gx = float(gt_x[frame_idx, obj_idx])
            gy = float(gt_y[frame_idx, obj_idx])
            px = float(pred_x[frame_idx, obj_idx])
            py = float(pred_y[frame_idx, obj_idx])

            gt_circles[obj_idx].center = (gx, gy)
            pred_circles[obj_idx].center = (px, py)

            if show_traces:
                gt_traces[obj_idx].set_data(
                    gt_x[: frame_idx + 1, obj_idx],
                    gt_y[: frame_idx + 1, obj_idx],
                )
                pred_traces[obj_idx].set_data(
                    pred_x[: frame_idx + 1, obj_idx],
                    pred_y[: frame_idx + 1, obj_idx],
                )
        return gt_circles + pred_circles + gt_traces + pred_traces

    anim = animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=frames,
        interval=1000 / fps,
        blit=True,
    )

    output_gif.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving GT vs Pred GIF to {output_gif} (fps={fps})...")
    anim.save(str(output_gif), writer="pillow", fps=fps)
    print("✅ GIF saved.")
    plt.close(fig)


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GT vs NPE Prediction GIF for bouncing balls (Section 3.1)."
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
        "--traj-index",
        type=int,
        default=0,
        help="Trajectory index to visualize.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=25,
        help="Rollout horizon (number of predicted steps to show).",
    )
    parser.add_argument(
        "--output-gif",
        type=str,
        required=True,
        help="Output GIF path, e.g., outputs/gt_vs_pred_traj0.gif",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="Frames per second for GIF.",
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
    output_gif = Path(args.output_gif)

    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)

    # Load dataset
    import pickle

    with open(dataset_path, "rb") as f:
        data = pickle.load(f)

    trajectories = data["trajectories"]  # (num_traj, T, N, D)
    metadata = data["metadata"]

    num_traj, T, N, D = trajectories.shape
    print(f"Loaded dataset: {dataset_path}")
    print(f"  trajectories: num_traj={num_traj}, T={T}, N={N}, D={D}")

    if not (0 <= args.traj_index < num_traj):
        raise ValueError(f"traj_index={args.traj_index} out of range [0, {num_traj-1}]")

    traj = trajectories[args.traj_index]  # (T, N, D)

    # Load model
    model, npe_cfg = load_npe_from_checkpoint(ckpt_path, device)
    print(f"Loaded NPE checkpoint: {ckpt_path}")
    print(f"NPE config: {npe_cfg}")

    # Dataset config for neighborhood mask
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

    # Run rollout and record predicted states
    pred_traj = rollout_single_trajectory_with_states(
        traj=traj,
        model=model,
        npe_cfg=npe_cfg,
        ds_cfg=ds_cfg,
        horizon=args.horizon,
        device=device,
    )

    # Create GIF
    create_gt_vs_pred_gif(
        gt_traj=traj,
        pred_traj=pred_traj,
        metadata=metadata,
        start_t=npe_cfg.num_past,   # start from first predicted step
        horizon=args.horizon,
        output_gif=output_gif,
        fps=args.fps,
        show_traces=True,
    )


if __name__ == "__main__":
    main()
