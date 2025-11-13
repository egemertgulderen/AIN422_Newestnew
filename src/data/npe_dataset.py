# src/data/npe_dataset.py

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class NPEDatasetConfig:
    """
    Configuration for building NPE training examples from raw trajectories.

    This mirrors the key ideas in datasaver.lua + the prediction setup:

      - object_dim:   state dimension per object (Option 1: 5 = [x, y, vx, vy, m])
      - num_past:     number of past timesteps in the input window
      - num_future:   number of future timesteps to predict
      - relative:     if True, make y_future relative to the last past frame
                      for dims 0:4 (x, y, vx, vy), like Lua's `self.relative`
      - position_normalize: position normalization constant (PNC, paper/Lua: 800)
      - ball_radius:        ball radius in world units (pixels, paper: 60)
      - nbrhd_size:         neighborhood size multiplier (paper: 3.5 radii)
      - use_neighborhood:   whether to compute neighborhood mask based on distance
                            (if False, context_mask will be all ones)
    """

    object_dim: int = 5
    num_past: int = 2
    num_future: int = 1
    relative: bool = True

    position_normalize: float = 800.0
    ball_radius: float = 60.0
    nbrhd_size: float = 3.5
    use_neighborhood: bool = True


class NPETrajectoryDataset(Dataset):
    """
    Turn full trajectories into training examples for the NPE model.

    Input trajectories should have shape:
        trajectories: (num_traj, T, num_objects, object_dim)

    Each sample corresponds to:
      - one trajectory index
      - one starting time t0 (window of length num_past + num_future)
      - one focus object index i

    and returns:
      this_past:    (num_past, object_dim)
      context_past: (num_context, num_past, object_dim)  # num_context = num_objects - 1
      y_future:     (num_future, object_dim)
      context_mask: (num_context,)  # 1 = neighbor, 0 = non-neighbor

    The shapes are chosen so that a PyTorch DataLoader with default collate will
    produce batches of shape:
      this_past:    (B, num_past, object_dim)
      context_past: (B, num_context, num_past, object_dim)
      y_future:     (B, num_future, object_dim)
      context_mask: (B, num_context)

    which is exactly what `NeuralPhysicsEngine.forward` expects.
    """

    def __init__(
        self,
        trajectories: np.ndarray,
        cfg: Optional[NPEDatasetConfig] = None,
    ):
        super().__init__()

        if cfg is None:
            cfg = NPEDatasetConfig()

        self.cfg = cfg

        if trajectories.ndim != 4:
            raise ValueError(
                f"Expected trajectories with shape (num_traj, T, N, D), "
                f"got {trajectories.shape}"
            )

        self.trajectories = trajectories.astype(np.float32)
        self.num_traj, self.T, self.num_objects, self.object_dim = self.trajectories.shape

        if self.object_dim != self.cfg.object_dim:
            raise ValueError(
                f"object_dim mismatch: data has {self.object_dim}, cfg.object_dim={self.cfg.object_dim}"
            )

        self.num_past = self.cfg.num_past
        self.num_future = self.cfg.num_future
        self.winsize = self.num_past + self.num_future

        if self.T < self.winsize:
            raise ValueError(
                f"Trajectory length T={self.T} is smaller than window size "
                f"{self.winsize} (= num_past + num_future)."
            )

        # Precompute index mapping from dataset index -> (traj_idx, t0, obj_idx)
        self._indices: List[Tuple[int, int, int]] = []
        self._build_index()

    # ------------------------------------------------------------------
    # Index construction (which windows / objects become samples?)
    # ------------------------------------------------------------------
    def _build_index(self):
        """
        Build a list of (traj_idx, t0, obj_idx) triples for all valid windows.

        For each trajectory k, each valid window start t0, each object i,
        we create a training example.
        """
        self._indices.clear()
        for traj_idx in range(self.num_traj):
            for t0 in range(self.T - self.winsize + 1):
                for obj_idx in range(self.num_objects):
                    self._indices.append((traj_idx, t0, obj_idx))

        self.num_samples = len(self._indices)

    def __len__(self) -> int:
        return self.num_samples

    # ------------------------------------------------------------------
    # Neighborhood mask
    # ------------------------------------------------------------------
    def _compute_context_mask(
        self,
        this_past: np.ndarray,        # (num_past, D)
        context_past: np.ndarray,     # (num_context, num_past, D)
    ) -> np.ndarray:
        """
        Compute neighborhood mask (num_context,) based on distance at the last
        past timestep, following the spirit of Lua's model:select_neighbors.

        dist_world = ||pos_i - pos_j||_2 * position_normalize
        neighbor if dist_world <= nbrhd_size * ball_radius
        """
        num_context = context_past.shape[0]
        mask = np.ones((num_context,), dtype=np.float32)

        if not self.cfg.use_neighborhood:
            return mask  # all ones

        # Last past frame of focus object: (D,)
        this_last = this_past[self.num_past - 1]  # (D,)
        this_pos_norm = this_last[0:2]           # (x_norm, y_norm)

        # Last past frame of each context object: (num_context, D)
        context_last = context_past[:, self.num_past - 1, :]
        context_pos_norm = context_last[:, 0:2]  # (num_context, 2)

        # Distances in normalized coord
        diff_norm = context_pos_norm - this_pos_norm[None, :]
        dist_norm = np.linalg.norm(diff_norm, axis=1)  # (num_context,)

        # Convert to world coords (pixels)
        pnc = float(self.cfg.position_normalize)
        dist_world = dist_norm * pnc

        threshold = self.cfg.nbrhd_size * self.cfg.ball_radius  # e.g. 3.5 * 60

        mask[dist_world > threshold] = 0.0
        return mask

    # ------------------------------------------------------------------
    # Single example extraction
    # ------------------------------------------------------------------
    def __getitem__(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
          this_past:    (num_past, object_dim)    torch.float32
          context_past: (num_context, num_past, object_dim)
          y_future:     (num_future, object_dim)
          context_mask: (num_context,)
        """
        traj_idx, t0, obj_idx = self._indices[index]

        # Trajectory: (T, N, D)
        traj = self.trajectories[traj_idx]  # view, shape (T, num_objects, D)

        # Window: (winsize, num_objects, D)
        window = traj[t0 : t0 + self.winsize]

        # Focus object past & future
        # this_past_raw: (num_past, D)
        this_past_raw = window[0 : self.num_past, obj_idx, :]
        # y_future_raw: (num_future, D)
        y_future_raw = window[self.num_past : self.winsize, obj_idx, :]

        # Context objects: all j != obj_idx
        context_indices = [j for j in range(self.num_objects) if j != obj_idx]
        num_context = len(context_indices)

        # context_past_raw: (num_context, num_past, D)
        context_past_raw = window[0 : self.num_past, context_indices, :]
        # Reorder axes from (num_past, num_context, D) -> (num_context, num_past, D)
        context_past_raw = np.transpose(context_past_raw, (1, 0, 2))

        # Relative target, like datasaver.lua when self.relative is true
        if self.cfg.relative:
            # Subtract last past [x, y, vx, vy] from future targets
            # this_past_raw[-1, 0:4] has shape (4,)
            offset = this_past_raw[self.num_past - 1, 0:4]  # (4,)
            y_future_raw = y_future_raw.copy()
            y_future_raw[:, 0:4] = y_future_raw[:, 0:4] - offset[None, :]

        # Neighborhood mask based on distance at last past timestep
        context_mask_np = self._compute_context_mask(
            this_past=this_past_raw,
            context_past=context_past_raw,
        )  # (num_context,)

        # Convert to torch tensors (float32)
        this_past = torch.from_numpy(this_past_raw.astype(np.float32))              # (num_past, D)
        context_past = torch.from_numpy(context_past_raw.astype(np.float32))        # (num_context, num_past, D)
        y_future = torch.from_numpy(y_future_raw.astype(np.float32))                # (num_future, D)
        context_mask = torch.from_numpy(context_mask_np.astype(np.float32))         # (num_context,)

        return this_past, context_past, y_future, context_mask
