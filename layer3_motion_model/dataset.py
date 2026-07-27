"""
Loads pose.json files from Layer 2 and builds sliding-window training
sequences for the motion model.
"""

import glob
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from pose_vector import frame_to_vector, VECTOR_SIZE


def load_sequences(pose_json_dir: str):
    """Load every *.json file in a directory as one continuous frame
    sequence each (frames within a file are assumed temporally ordered)."""
    paths = sorted(glob.glob(os.path.join(pose_json_dir, "*.json")))
    if not paths:
        raise FileNotFoundError(
            f"No .json pose files found in {pose_json_dir}. "
            "Run Layer 2's extract_pose.py first."
        )

    sequences = []
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        vectors = [frame_to_vector(frame) for frame in data["frames"]]
        sequences.append(np.stack(vectors))  # (n_frames, VECTOR_SIZE)
        print(f"Loaded {path}: {len(vectors)} frames")
    return sequences


class GestureWindowDataset(Dataset):
    """
    Each sample is (input_window, target_window):
      input_window:  frames [t, t+window_len)
      target_window: frames [t+1, t+window_len+1)   (next-frame-shifted)
    This trains the model for autoregressive next-frame prediction.
    """

    def __init__(self, sequences, window_len: int = 30):
        self.window_len = window_len
        self.samples = []
        for seq in sequences:
            if len(seq) < window_len + 1:
                continue  # too short to make a window from
            for start in range(0, len(seq) - window_len - 1):
                self.samples.append(seq[start : start + window_len + 1])

        if not self.samples:
            raise ValueError(
                f"No windows could be built with window_len={window_len}. "
                "Your source clips are shorter than the window — either "
                "record longer clips or lower --window-len."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        chunk = self.samples[idx]  # (window_len+1, VECTOR_SIZE)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y
