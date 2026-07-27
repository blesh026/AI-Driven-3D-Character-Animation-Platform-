"""
Skeleton structure + a bone-length consistency loss.

Problem this fixes: a plain coordinate-regression model (predicting raw
x/y/z per joint) has no built-in notion that a real skeleton's bone
segments (e.g. each finger bone) stay a FIXED length as a person moves —
only the joint angles change. Without that constraint, generated hands
can look "stretchy" or non-human, since the model is free to warp
segment lengths frame to frame.

This adds a loss term that penalizes bone length CHANGING between
consecutive frames, which pushes the model toward physically consistent
(rigid-segment) motion instead of warping.
"""

import torch

from pose_vector import N_POSE, N_HAND

# Pose connections use LOCAL indices matching pose_vector's UPPER_BODY_INDICES
# order: [11,12,13,14,15,16,17,18,19,20,21,22,23,24] -> local positions 0-13
POSE_CONNECTIONS = [
    (0, 1),          # shoulders
    (0, 2), (2, 4),  # left arm: shoulder-elbow-wrist
    (1, 3), (3, 5),  # right arm: shoulder-elbow-wrist
    (0, 12), (1, 13), (12, 13),  # torso
    (4, 6), (4, 8), (4, 10),   # left wrist to pinky/index/thumb base
    (5, 7), (5, 9), (5, 11),   # right wrist to pinky/index/thumb base
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # index
    (5, 9), (9, 10), (10, 11), (11, 12),    # middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm base
]

LEFT_HAND_OFFSET = N_POSE                  # joints 14-34 in the flat 56-joint layout
RIGHT_HAND_OFFSET = N_POSE + N_HAND        # joints 35-55

ALL_CONNECTIONS = (
    POSE_CONNECTIONS
    + [(a + LEFT_HAND_OFFSET, b + LEFT_HAND_OFFSET) for a, b in HAND_CONNECTIONS]
    + [(a + RIGHT_HAND_OFFSET, b + RIGHT_HAND_OFFSET) for a, b in HAND_CONNECTIONS]
)

TOTAL_JOINTS = N_POSE + N_HAND + N_HAND  # 56


def bone_lengths(vec_seq: torch.Tensor, connections=ALL_CONNECTIONS) -> torch.Tensor:
    """
    vec_seq: (batch, seq_len, VECTOR_SIZE) flat joint vectors
    Returns: (batch, seq_len, num_connections) — the length of each bone
    at every timestep.
    """
    batch, seq_len, _ = vec_seq.shape
    joints = vec_seq.view(batch, seq_len, TOTAL_JOINTS, 3)
    lengths = []
    for a, b in connections:
        diff = joints[:, :, a, :] - joints[:, :, b, :]
        lengths.append(torch.norm(diff, dim=-1))
    return torch.stack(lengths, dim=-1)


def bone_length_consistency_loss(pred_seq: torch.Tensor, connections=ALL_CONNECTIONS) -> torch.Tensor:
    """
    Penalizes bone length CHANGING between consecutive predicted frames.
    Real skeleton segments don't stretch — this pushes generated motion
    toward that same rigidity instead of warping.
    """
    lengths = bone_lengths(pred_seq, connections)  # (batch, seq_len, n_conn)
    frame_to_frame_diff = lengths[:, 1:, :] - lengths[:, :-1, :]
    return (frame_to_frame_diff ** 2).mean()
