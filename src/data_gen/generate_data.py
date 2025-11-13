# src/data_gen/generate_data.py

import argparse
import os
import pickle
from pathlib import Path

import numpy as np

from .pymunk_env import BouncingBallsEnv


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate bouncing balls trajectories for NPE (Prediction, Section 3.1)."
    )
    parser.add_argument(
        "--num-trajectories",
        type=int,
        default=1000,
        help="Number of trajectories to generate.",
    )
    parser.add_argument(
        "--num-objects",
        type=int,
        default=3,
        help="Number of balls in each trajectory.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=30,
        help="Number of timesteps per trajectory.",
    )
    parser.add_argument(
        "--state-dim",
        type=int,
        default=5,
        help="State dimension per object (default 5: [px,py,vx,vy,m]).",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Path to save the generated dataset (.pkl).",
    )
    parser.add_argument(
        "--velocity-normalize",
        type=float,
        default=60.0,
        help="Velocity normalization constant (VNC).",
    )
    parser.add_argument(
        "--position-normalize",
        type=float,
        default=800.0,
        help="Position normalization constant (PNC).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    output_path = Path(args.output_path)
    os.makedirs(output_path.parent, exist_ok=True)

    env = BouncingBallsEnv(
        width=800,
        height=600,
        ball_radius=60.0,
        ball_mass=1.0,
        max_speed=args.velocity_normalize,
        steps_per_frame=5,  # you can make this a CLI arg if you like
        position_normalize=args.position_normalize,
        velocity_normalize=args.velocity_normalize,
        solver_iterations=30,
    )

    if args.state_dim != env.state_dim:
        raise ValueError(
            f"Requested state_dim={args.state_dim}, but env.state_dim={env.state_dim}. "
            f"For Option 1 we expect state_dim=5."
        )

    print(f"Generating data: {output_path.name}")
    print(f"Generating {args.num_trajectories} trajectories:")
    print(f"  Objects: {args.num_objects}")
    print(f"  Timesteps: {args.timesteps}")
    print(f"  State dim: {env.state_dim}D")
    print(f"  VELOCITY_NORMALIZE: {args.velocity_normalize}")

    trajectories = env.rollout(
        num_trajectories=args.num_trajectories,
        num_steps=args.timesteps,
        num_objects=args.num_objects,
        seed=args.seed,
    )

    assert isinstance(trajectories, np.ndarray)
    assert trajectories.shape == (
        args.num_trajectories,
        args.timesteps,
        args.num_objects,
        env.state_dim,
    )

    metadata = {
        "num_trajectories": args.num_trajectories,
        "num_objects": args.num_objects,
        "timesteps": args.timesteps,
        "state_dim": env.state_dim,
        "width": env.width,
        "height": env.height,
        "ball_radius": env.ball_radius,
        "ball_mass": env.ball_mass,
        "max_speed": env.max_speed,
        "position_normalize": env.position_normalize,
        "velocity_normalize": env.velocity_normalize,
        "seed": args.seed,
    }

    dataset = {
        "trajectories": trajectories.astype("float32"),
        "metadata": metadata,
    }

    with open(output_path, "wb") as f:
        pickle.dump(dataset, f)

    print()
    print(f"✅ Generated dataset shape: {trajectories.shape}")
    print(f"   Expected: ({args.num_trajectories}, {args.timesteps}, {args.num_objects}, {env.state_dim})")
    print()
    print(f"✅ Dataset saved to {output_path}")


if __name__ == "__main__":
    main()
