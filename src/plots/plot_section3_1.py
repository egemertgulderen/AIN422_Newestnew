# src/plots/plot_section3_1.py

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot Section 3.1-style metrics (NPE only)."
    )
    parser.add_argument(
        "--training-metrics",
        type=str,
        required=True,
        help="Path to training_metrics.npz (from train_npe.py).",
    )
    parser.add_argument(
        "--rollout-metrics",
        type=str,
        required=True,
        help="Path to rollout metrics .npz (from rollout_npe.py --save-metrics).",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Output PNG path, e.g., outputs/section3_1_npe.png",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="NPE – Section 3.1 (Quick Test)",
        help="Figure title.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    train_path = Path(args.training_metrics)
    roll_path = Path(args.rollout_metrics)
    out_path = Path(args.output_path)

    if not train_path.exists():
        raise FileNotFoundError(train_path)
    if not roll_path.exists():
        raise FileNotFoundError(roll_path)

    # ---------------- Load training metrics ----------------
    tdata = np.load(train_path)
    train_iters = tdata["train_iters"]        # (K_train,)
    train_losses = tdata["train_losses"]      # (K_train,)
    val_iters = tdata["val_iters"]            # (K_val,)
    val_mses = tdata["val_mses"]              # (K_val,)
    test_mses = tdata["test_mses"]            # (K_val,)

    # ---------------- Load rollout metrics ----------------
    rdata = np.load(roll_path)
    horizons = rdata["horizons"]              # (H,)
    vel_mse = rdata["vel_mse"]                # (H,)
    cosine = rdata["cosine"]                  # (H,)
    rel_mag_err = rdata["rel_mag_err"]        # (H,)

    overall_mse = float(rdata["overall_mse"])
    overall_cos = float(rdata["overall_cos"])
    overall_rel_mag_err = float(rdata["overall_rel_mag_err"])

    # ---------------- Pretty-print numeric summaries ----------------
    print("\n================= TRAINING METRICS =================")
    if train_losses.size > 0:
        print(f"Final train vel MSE (last logged batch): {train_losses[-1]:.6e}")
    else:
        print("No train loss logs found.")

    if val_mses.size > 0:
        print(f"Final val vel MSE (last eval): {val_mses[-1]:.6e}")
        print(f"Final test vel MSE (last eval): {test_mses[-1]:.6e}")
    else:
        print("No val/test logs found.")

    print("\n================= ROLLOUT METRICS =================")
    print(f"Overall velocity MSE across horizons: {overall_mse:.6e}")
    print(f"Overall cosine similarity across horizons: {overall_cos:.6e}")
    print(f"Overall relative |v| error across horizons: {overall_rel_mag_err:.6e}")

    # Print metrics at a few key horizons
    interesting_steps = [1, 5, 10, 20, horizons[-1]]
    print("\nPer-horizon summary (velocity MSE, cosine, rel |v| error):")
    for h in interesting_steps:
        if h in horizons:
            idx = np.where(horizons == h)[0][0]
            print(
                f"  step {h:2d}: "
                f"MSE={vel_mse[idx]:.6e}, "
                f"cos={cosine[idx]:.6e}, "
                f"rel|v|err={rel_mag_err[idx]:.6e}"
            )

    # ---------------- Create plots ----------------
    fig, axes = plt.subplots(3, 1, figsize=(6, 10), sharex=False)
    fig.suptitle(args.title)

    # Top: Cosine similarity vs horizon
    ax1 = axes[0]
    ax1.plot(horizons, cosine, marker="o")
    ax1.set_ylabel("Cosine similarity")
    ax1.set_xlabel("Timesteps (rollout)")
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(True, alpha=0.3)

    # Middle: Relative magnitude error vs horizon
    ax2 = axes[1]
    ax2.plot(horizons, rel_mag_err, marker="o")
    ax2.set_ylabel("Relative |v| error")
    ax2.set_xlabel("Timesteps (rollout)")
    ax2.grid(True, alpha=0.3)

    # Bottom: Velocity MSE vs training iterations
    ax3 = axes[2]
    if train_iters.size > 0:
        ax3.plot(train_iters, train_losses, label="Train (batch MSE)")
    if val_iters.size > 0:
        ax3.plot(val_iters, val_mses, marker="o", linestyle="--", label="Val MSE")
        ax3.plot(val_iters, test_mses, marker="s", linestyle="--", label="Test MSE")
    ax3.set_xlabel("Iterations")
    ax3.set_ylabel("Velocity MSE")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="best")

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved Section 3.1-style plot figure to {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
