"""
Small GRU sequence model: given a window of past frames, predicts the
next frame's landmark vector. Used both for training (teacher forcing)
and generation (autoregressive rollout).

Sized to comfortably fit a 4-6GB laptop GPU (RTX 3050 class) — a few
hundred thousand parameters, not millions.
"""

import torch
import torch.nn as nn

from pose_vector import VECTOR_SIZE


class GestureRNN(nn.Module):
    def __init__(self, input_size: int = VECTOR_SIZE, hidden_size: int = 256, num_layers: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.out = nn.Linear(hidden_size, input_size)

    def forward(self, x, hidden=None):
        """
        x: (batch, seq_len, input_size)
        returns: predictions (batch, seq_len, input_size), final hidden state
        """
        out, hidden = self.gru(x, hidden)
        preds = self.out(out)
        return preds, hidden

    @torch.no_grad()
    def generate(self, seed: torch.Tensor, n_frames: int):
        """
        seed: (1, seed_len, input_size) — a short real sequence to start from
        Returns: (n_frames, input_size) generated continuation
        """
        self.eval()
        hidden = None
        # warm up hidden state on the seed
        preds, hidden = self.forward(seed, hidden)
        current = preds[:, -1:, :]  # last predicted frame, shape (1,1,input_size)

        generated = []
        for _ in range(n_frames):
            pred, hidden = self.forward(current, hidden)
            current = pred
            generated.append(pred.squeeze(0).squeeze(0).cpu())

        return torch.stack(generated)
