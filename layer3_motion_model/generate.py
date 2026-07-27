"""
Layer 3: Generate a new gesture sequence from a trained model.

Usage:
    python generate.py --checkpoint checkpoints/gesture_model.pt \
        --seed-file ../layer2_pose_extraction/output/clip1_pose.json \
        --n-frames 90 --out output/generated.json
"""

import argparse
import json
import os

import torch

from dataset import load_sequences
from model import GestureRNN
from pose_vector import vector_to_frame


def generate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)
    model = GestureRNN(hidden_size=ckpt["hidden_size"], num_layers=ckpt["num_layers"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    seed_dir = os.path.dirname(args.seed_file)
    seed_filename = os.path.basename(args.seed_file)
    sequences = load_sequences(seed_dir)
    # find the matching sequence by re-loading just the requested file
    import glob

    matching = [p for p in sorted(glob.glob(os.path.join(seed_dir, "*.json"))) if os.path.basename(p) == seed_filename]
    if not matching:
        raise FileNotFoundError(f"{args.seed_file} not found")

    seed_idx = sorted(glob.glob(os.path.join(seed_dir, "*.json"))).index(matching[0])
    seed_seq = sequences[seed_idx][: args.seed_len]  # (seed_len, VECTOR_SIZE)

    seed_tensor = torch.from_numpy(seed_seq).unsqueeze(0).to(device)  # (1, seed_len, dim)
    generated = model.generate(seed_tensor, n_frames=args.n_frames)  # (n_frames, dim)

    frames = [vector_to_frame(vec.numpy()) for vec in generated]
    for i, frame in enumerate(frames):
        frame["frame"] = i
        frame["timestamp_sec"] = round(i / args.fps, 3)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload = {
        "source": f"generated from {args.checkpoint} seeded by {args.seed_file}",
        "fps": args.fps,
        "frames_sampled": len(frames),
        "landmark_format": "normalized (0-1) image coordinates, x/y/z",
        "frames": frames,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f)

    print(f"Generated {len(frames)} frames -> {args.out}")


def main():
    parser = argparse.ArgumentParser(description="Layer 3: generate a gesture sequence")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed-file", required=True, help="A pose.json file from Layer 2 to seed generation")
    parser.add_argument("--seed-len", type=int, default=30, help="How many seed frames to use")
    parser.add_argument("--n-frames", type=int, default=90, help="How many frames to generate")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--out", default="output/generated.json")
    args = parser.parse_args()
    generate(args)


if __name__ == "__main__":
    main()
