# src/experiments/run_experiments.py

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple


def project_root() -> Path:
    """
    Return the project root assuming this file is at src/experiments/run_experiments.py.
    """
    return Path(__file__).resolve().parents[2]


def run_cmd(cmd: List[str]):
    print("\n================================================================================")
    print("Running command:", " ".join(cmd))
    print("================================================================================\n")
    subprocess.run(cmd, check=True)


def find_best_checkpoint(ckpt_dir: Path) -> Path:
    """
    Find the best checkpoint (npe_best_iterXXXX.pt) in ckpt_dir.
    Chooses the one with the largest iteration number.
    """
    candidates = list(ckpt_dir.glob("npe_best_iter*.pt"))
    if not candidates:
        raise FileNotFoundError(f"No 'npe_best_iter*.pt' files found in {ckpt_dir}")

    def extract_iter(p: Path) -> int:
        # filename like npe_best_iter5000.pt
        stem = p.stem  # "npe_best_iter5000"
        parts = stem.split("iter")
        if len(parts) < 2:
            return 0
        try:
            return int(parts[-1])
        except ValueError:
            return 0

    candidates.sort(key=extract_iter)
    best = candidates[-1]
    print(f"Selected best checkpoint for rollout: {best}")
    return best


def quick_test_experiment(mode: str):
    """
    Section 3.1 Quick Test:
      - Data: 1000 trajectories, 3 objects, 30 timesteps, state_dim=5, VNC=60
      - Train: 5000 iters, batch_size=50, LR schedule like Lua
      - Rollout: 25-step horizon on 50 trajectories
    """
    root = project_root()
    data_dir = root / "data"
    ckpt_dir = root / "checkpoints" / "quick_test"
    data_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = data_dir / "balls_n3_t30_ex1000_m_dim5.pkl"

    # ------------------------- 1) Data generation -------------------------
    if mode in ("data", "all"):
        if dataset_path.exists():
            print(f"\n[quick_test] Dataset already exists: {dataset_path}")
        else:
            cmd = [
                sys.executable,
                "-m",
                "src.data_gen.generate_data",
                "--num-trajectories",
                "1000",
                "--num-objects",
                "3",
                "--timesteps",
                "30",
                "--state-dim",
                "5",
                "--output-path",
                str(dataset_path),
                "--velocity-normalize",
                "60.0",
                "--position-normalize",
                "800.0",
                "--seed",
                "42",
            ]
            run_cmd(cmd)

    # ------------------------- 2) Training -------------------------
    if mode in ("train", "all"):
        cmd = [
            sys.executable,
            "-m",
            "src.training.train_npe",
            "--dataset-path",
            str(dataset_path),
            "--output-dir",
            str(ckpt_dir),
            "--max-iters-override",
            "5000",       # quick test
            "--print-every",
            "100",
            "--val-every",
            "1000",
            "--save-every",
            "2000",
        ]
        run_cmd(cmd)

    # ------------------------- 3) Rollout evaluation -------------------------
    if mode in ("rollout", "all"):
        best_ckpt = find_best_checkpoint(ckpt_dir)
        cmd = [
            sys.executable,
            "-m",
            "src.evaluation.rollout_npe",
            "--dataset-path",
            str(dataset_path),
            "--checkpoint-path",
            str(best_ckpt),
            "--horizon",
            "25",
            "--num-trajectories",
            "50",
        ]
        run_cmd(cmd)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment driver for NPE (Section 3.1 quick test)."
    )
    parser.add_argument(
        "--experiment",
        type=str,
        required=True,
        choices=["quick_test"],
        help="Experiment name (currently only 'quick_test' is implemented).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "data", "train", "rollout"],
        help="Which part of the pipeline to run.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.experiment == "quick_test":
        quick_test_experiment(args.mode)
    else:
        raise ValueError(f"Unknown experiment: {args.experiment}")


if __name__ == "__main__":
    main()
