# src/models/npe.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn


@dataclass
class NPEConfig:
    """
    Config mirroring key mp.* fields in the Lua NPE implementation.

    - object_dim:   state dim per object (Option 1: 5 = [x, y, vx, vy, m])
    - num_past:     number of past timesteps used as input (Prediction: 2)
    - num_future:   number of future timesteps to predict (Prediction: 1)
    - rnn_dim:      hidden size for pairwise interaction (paper uses 50)
    - num_layers:   number of Linear+ReLU layers in pairwise core AND decoder
    - use_batch_norm: whether to use BatchNorm1d like mp.batch_norm
    - nbrhd:        whether to use neighborhood masking (mp.nbrhd)
                    -> controls bias flag exactly as in Lua:
                       bias = not nbrhd
    """

    object_dim: int
    num_past: int
    num_future: int
    rnn_dim: int = 50
    num_layers: int = 5
    use_batch_norm: bool = False
    nbrhd: bool = True  # in main experiments, they use neighborhood masking


class NeuralPhysicsEngine(nn.Module):
    """
    PyTorch reimplementation of the Neural Physics Engine (NPE) core network.

    Faithfully reproduces:
        - init_object_encoder (modules.lua)
        - init_network (npe.lua)
        - init_object_decoder_with_identity (modules.lua)

    Expected shapes (batch-first):

      this_past:    (B, num_past, object_dim)
      context_past: (B, num_context, num_past, object_dim)
      context_mask: (B, num_context), 1 = valid neighbor, 0 = padding (optional)

    Returns:
      pred_future:  (B, num_future, object_dim)
    """

    def __init__(self, cfg: NPEConfig):
        super().__init__()

        self.cfg = cfg
        self.object_dim = cfg.object_dim
        self.num_past = cfg.num_past
        self.num_future = cfg.num_future
        self.rnn_dim = cfg.rnn_dim
        self.num_layers = cfg.num_layers
        self.use_batch_norm = cfg.use_batch_norm
        self.nbrhd = cfg.nbrhd

        # Lua invariants:
        #   mp.input_dim == mp.object_dim * mp.num_past
        #   mp.out_dim   == mp.object_dim * mp.num_future
        self.input_dim = self.object_dim * self.num_past
        self.out_dim = self.object_dim * self.num_future

        if self.rnn_dim % 2 != 0:
            raise ValueError("rnn_dim must be even (required by init_object_encoder).")

        # In Lua:
        #   local bias = not params.nbrhd
        #   layer = nn.Linear(params.rnn_dim, params.rnn_dim, bias)
        #   encoder = init_object_encoder(params.input_dim, params.rnn_dim, bias)
        bias = not self.nbrhd

        # -----------------------------
        # Encoder (init_object_encoder)
        # -----------------------------
        half_dim = self.rnn_dim // 2

        self.this_encoder = nn.Sequential(
            nn.Linear(self.input_dim, half_dim, bias=bias),
            nn.ReLU(),
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(self.input_dim, half_dim, bias=bias),
            nn.ReLU(),
        )

        # -----------------------------
        # Pairwise core MLP (step)
        # -----------------------------
        pair_layers: list[nn.Module] = []
        for i in range(self.num_layers):
            pair_layers.append(nn.Linear(self.rnn_dim, self.rnn_dim, bias=bias))
            pair_layers.append(nn.ReLU())
            if self.use_batch_norm:
                pair_layers.append(nn.BatchNorm1d(self.rnn_dim))

        self.pair_core = nn.Sequential(*pair_layers)

        # -----------------------------
        # Decoder with identity skip
        # (init_object_decoder_with_identity)
        # -----------------------------
        decoder_in_dim = self.rnn_dim + self.input_dim

        if self.num_layers in (0, 1):
            # Linear(decoder_in_dim, out_dim)
            self.decoder = nn.Linear(decoder_in_dim, self.out_dim)
        else:
            dec_layers: list[nn.Module] = []
            for i in range(self.num_layers):
                if i == 0:
                    dec_layers.append(nn.Linear(decoder_in_dim, self.rnn_dim))
                    dec_layers.append(nn.ReLU())
                    if self.use_batch_norm:
                        dec_layers.append(nn.BatchNorm1d(self.rnn_dim))
                elif i == self.num_layers - 1:
                    dec_layers.append(nn.Linear(self.rnn_dim, self.out_dim))
                else:
                    dec_layers.append(nn.Linear(self.rnn_dim, self.rnn_dim))
                    dec_layers.append(nn.ReLU())
                    if self.use_batch_norm:
                        dec_layers.append(nn.BatchNorm1d(self.rnn_dim))
            self.decoder = nn.Sequential(*dec_layers)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        this_past: torch.Tensor,
        context_past: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            this_past:    (B, num_past, object_dim)
            context_past: (B, num_context, num_past, object_dim)
            context_mask: (B, num_context) or None

        Returns:
            pred_future:  (B, num_future, object_dim)
        """
        B, T_p, D = this_past.shape
        assert T_p == self.num_past and D == self.object_dim

        B2, num_context, T_pc, D2 = context_past.shape
        assert B2 == B and T_pc == self.num_past and D2 == self.object_dim

        # Flatten past states to match Lua's (bsize, input_dim)
        this_flat = this_past.reshape(B, self.input_dim)                      # (B, input_dim)
        context_flat = context_past.reshape(B, num_context, self.input_dim)   # (B, C, input_dim)

        # Encode this & context
        this_encoded = self.this_encoder(this_flat)                           # (B, rnn_dim/2)
        context_flat_2d = context_flat.reshape(B * num_context, self.input_dim)
        context_encoded_2d = self.context_encoder(context_flat_2d)            # (B*C, rnn_dim/2)
        context_encoded = context_encoded_2d.reshape(B, num_context, -1)      # (B, C, rnn_dim/2)

        # Concatenate encoder outputs → pair representation
        this_encoded_expanded = this_encoded.unsqueeze(1).expand(B, num_context, -1)
        pair_encoded = torch.cat([this_encoded_expanded, context_encoded], dim=-1)  # (B, C, rnn_dim)

        # Apply neighbor mask (equivalent to Lua's apply_mask with bias=False)
        if context_mask is not None:
            mask = context_mask.to(pair_encoded.dtype).unsqueeze(-1)          # (B, C, 1)
            pair_encoded = pair_encoded * mask

        # Pairwise core MLP per context
        pair_encoded_2d = pair_encoded.reshape(B * num_context, self.rnn_dim)
        pair_core_out_2d = self.pair_core(pair_encoded_2d)                    # (B*C, rnn_dim)
        pair_core_out = pair_core_out_2d.reshape(B, num_context, self.rnn_dim)

        # Aggregate over neighbors: sum (CAddTable)
        pairwise_sum = pair_core_out.sum(dim=1)                               # (B, rnn_dim)

        # Decoder with identity skip
        decoder_in = torch.cat([pairwise_sum, this_flat], dim=-1)             # (B, rnn_dim + input_dim)
        decoder_out_flat = self.decoder(decoder_in)                           # (B, out_dim)

        pred_future = decoder_out_flat.reshape(B, self.num_future, self.object_dim)
        return pred_future
