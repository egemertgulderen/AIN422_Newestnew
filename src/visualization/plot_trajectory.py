# src/visualization/plot_trajectory.py

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot a sample bouncing balls trajectory from an NPE dataset."
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        required=True,
        help="Path to the generated .pkl dataset (from generate_data.py).",
    )
    parser.add_argument(
        "--traj-index",
        type=int,
        default=0,
        help="Which trajectory index to plot (0-based).",
    )
    parser.add_argument(
        "--show-vel",
        action="store_true",
        help="If set, also draw arrows for velocity at a few timesteps.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    with open(dataset_path, "rb") as f:
        data = pickle.load(f)

    trajectories: np.ndarray = data["trajectories"]  # (num_traj, T, N, 5)
    metadata = data["metadata"]

    num_traj, T, N, D = trajectories.shape
    print(f"Loaded dataset: {dataset_path}")
    print(f"  trajectories shape: {trajectories.shape}")
    print(f"  num_trajectories: {num_traj}, timesteps: {T}, objects: {N}, state_dim: {D}")

    if not (0 <= args.traj_index < num_traj):
        raise ValueError(
            f"traj_index={args.traj_index} out of range [0, {num_traj-1}]"
        )

    traj = trajectories[args.traj_index]  # (T, N, 5)

    pnc = float(metadata.get("position_normalize", 800.0))
    width = float(metadata.get("width", 800.0))
    height = float(metadata.get("height", 600.0))

    # Un-normalize positions
    # traj[..., 0] = px_norm, traj[..., 1] = py_norm
    x = traj[:, :, 0] * pnc  # (T, N)
    y = traj[:, :, 1] * pnc  # (T, N)

    plt.figure(figsize=(6, 4))
    for obj_idx in range(N):
        plt.plot(
            x[:, obj_idx],
            y[:, obj_idx],
            marker="o",
            linewidth=1.0,
            markersize=2.0,
            label=f"object {obj_idx}",
        )

    # Optionally show some velocity arrows
    if args.show_vel:
        vnc = float(metadata.get("velocity_normalize", 60.0))
        vx = traj[:, :, 2] * vnc
        vy = traj[:, :, 3] * vnc

        # sample a few timesteps for arrows to keep it clean
        arrow_steps = list(range(0, T, max(1, T // 10)))
        for obj_idx in range(N):
            plt.quiver(
                x[arrow_steps, obj_idx],
                y[arrow_steps, obj_idx],
                vx[arrow_steps, obj_idx],
                vy[arrow_steps, obj_idx],
                angles="xy",
                scale_units="xy",
                scale=1.0,
                width=0.004,
                alpha=0.7,
            )

    plt.gca().set_aspect("equal", adjustable="box")
    plt.xlim(0, width)
    plt.ylim(0, height)
    plt.gca().invert_yaxis()  # optional: flip y to have origin at top-left like screen coords

    plt.title(f"Trajectory {args.traj_index}")
    plt.xlabel("x (pixels)")
    plt.ylabel("y (pixels)")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
