"""
Shared vector encoding for pose+hand landmark frames.

A frame from Layer 2's extract_pose.py has:
  pose:       33 landmarks (or None) — full MediaPipe body
  left_hand:  21 landmarks (or None)
  right_hand: 21 landmarks (or None)
each landmark has x, y, z.

For a talking/gesture avatar we only care about the UPPER body — legs are
usually out of frame on a webcam and MediaPipe still guesses positions for
them anyway, which just injects noise. So we keep only:
  shoulders (11,12), elbows (13,14), wrists (15,16),
  pinky/index/thumb base (17-22), hips (23,24) for torso stability.
That's 14 of the 33 pose points. Missing hands are zero-filled — the model
learns to treat all-zero segments as "hand not raised".

Total vector size = (14 + 21 + 21) * 3 = 168
"""

import numpy as np

# Original MediaPipe pose indices we keep, in this fixed order.
UPPER_BODY_INDICES = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
N_POSE = len(UPPER_BODY_INDICES)  # 14
N_HAND = 21
VECTOR_SIZE = (N_POSE + N_HAND + N_HAND) * 3


def _pose_to_flat(landmarks):
    if landmarks is None:
        return [0.0] * (N_POSE * 3)
    flat = []
    for idx in UPPER_BODY_INDICES:
        lm = landmarks[idx]
        flat.extend([lm["x"], lm["y"], lm["z"]])
    return flat


def _hand_to_flat(landmarks, expected_n):
    if landmarks is None:
        return [0.0] * (expected_n * 3)
    flat = []
    for lm in landmarks[:expected_n]:
        flat.extend([lm["x"], lm["y"], lm["z"]])
    while len(flat) < expected_n * 3:
        flat.append(0.0)
    return flat


def frame_to_vector(frame: dict) -> np.ndarray:
    vec = []
    vec.extend(_pose_to_flat(frame.get("pose")))
    vec.extend(_hand_to_flat(frame.get("left_hand"), N_HAND))
    vec.extend(_hand_to_flat(frame.get("right_hand"), N_HAND))
    return np.array(vec, dtype=np.float32)


def vector_to_frame(vec: np.ndarray) -> dict:
    """Inverse of frame_to_vector. Note: 'pose' here is the 14-point
    upper-body-only subset, NOT the full 33-point MediaPipe layout —
    use visualize_pose.py's matching UPPER_BODY connection map, not the
    original 33-point one, when rendering this."""
    vec = vec.reshape(-1)
    idx = 0

    def take(n):
        nonlocal idx
        chunk = vec[idx : idx + n * 3].reshape(n, 3)
        idx += n * 3
        return [{"x": float(x), "y": float(y), "z": float(z)} for x, y, z in chunk]

    pose = take(N_POSE)
    left_hand = take(N_HAND)
    right_hand = take(N_HAND)
    return {"pose": pose, "left_hand": left_hand, "right_hand": right_hand}
