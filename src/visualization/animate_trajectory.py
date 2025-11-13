# src/visualization/animate_trajectory.py

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a GIF animation of a bouncing-balls trajectory from an NPE dataset."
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
        help="Which trajectory index to animate (0-based).",
    )
    parser.add_argument(
        "--output-gif",
        type=str,
        required=True,
        help="Output GIF path, e.g. 'outputs/traj0.gif'.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="Frames per second for the GIF.",
    )
    parser.add_argument(
        "--show-traces",
        action="store_true",
        help="If set, also draw past paths (traces) of the balls.",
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

    # Un-normalize positions
    pnc = float(metadata.get("position_normalize", 800.0))
    width = float(metadata.get("width", 800.0))
    height = float(metadata.get("height", 600.0))
    ball_radius = float(metadata.get("ball_radius", 60.0))

    x = traj[:, :, 0] * pnc  # (T, N)
    y = traj[:, :, 1] * pnc  # (T, N)

    # Set up figure and axes
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.invert_yaxis()  # match screen-like coordinates
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.set_title(f"Trajectory {args.traj_index} (animated)")

    # Different colors for each ball
    # Use a matplotlib colormap to get N distinct colors
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(N)]

    # Create circle patches for each ball
    circles = []
    for obj_idx in range(N):
        cx = float(x[0, obj_idx])
        cy = float(y[0, obj_idx])
        circle = Circle(
            (cx, cy),
            radius=ball_radius,
            facecolor=colors[obj_idx],
            edgecolor="k",
            alpha=0.8,
        )
        ax.add_patch(circle)
        circles.append(circle)

    # Optional trace lines
    trace_lines = []
    if args.show_traces:
        for obj_idx in range(N):
            (line,) = ax.plot(
                [],
                [],
                linewidth=1.0,
                alpha=0.8,
                color=colors[obj_idx],
            )
            trace_lines.append(line)

    def init():
        for obj_idx in range(N):
            circles[obj_idx].center = (float(x[0, obj_idx]), float(y[0, obj_idx]))
            if args.show_traces:
                trace_lines[obj_idx].set_data([], [])
        return circles + trace_lines

    def update(frame_idx):
        for obj_idx in range(N):
            cx = float(x[frame_idx, obj_idx])
            cy = float(y[frame_idx, obj_idx])
            circles[obj_idx].center = (cx, cy)

            if args.show_traces:
                trace_lines[obj_idx].set_data(
                    x[: frame_idx + 1, obj_idx],
                    y[: frame_idx + 1, obj_idx],
                )

        return circles + trace_lines

    anim = animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=T,
        interval=1000 / args.fps,
        blit=True,
    )

    output_path = Path(args.output_gif)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Saving GIF to {output_path} (fps={args.fps})...")
    anim.save(output_path, writer="pillow", fps=args.fps)
    print("✅ GIF saved.")

    plt.close(fig)


if __name__ == "__main__":
    main()
