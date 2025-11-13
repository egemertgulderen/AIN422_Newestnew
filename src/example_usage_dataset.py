# example_usage_dataset.py

import pickle
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.npe_dataset import NPEDatasetConfig, NPETrajectoryDataset

data_path = Path("data/balls_n3_t30_ex1000_m_dim5.pkl")

with open(data_path, "rb") as f:
    data = pickle.load(f)

trajectories = data["trajectories"]   # (num_traj, T, N, 5)
metadata = data["metadata"]

cfg = NPEDatasetConfig(
    object_dim=5,
    num_past=2,
    num_future=1,
    relative=True,
    position_normalize=metadata["position_normalize"],
    ball_radius=metadata["ball_radius"],
    nbrhd_size=3.5,
    use_neighborhood=True,
)

dataset = NPETrajectoryDataset(trajectories, cfg=cfg)

loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=8,
)

for batch in loader:
    this_past, context_past, y_future, context_mask = batch
    print(this_past.shape)      # (B, 2, 5)
    print(context_past.shape)   # (B, N-1, 2, 5)
    print(y_future.shape)       # (B, 1, 5)
    print(context_mask.shape)   # (B, N-1)
    break
