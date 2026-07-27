"""
Layer 3: Train a GRU motion model on your Layer 2 pose data.

Usage:
    python train.py --pose-dir ../layer2_pose_extraction/output --epochs 50

Runs on GPU automatically if available (RTX 3050 etc.), falls back to CPU.
"""

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import load_sequences, GestureWindowDataset
from model import GestureRNN
from skeleton import bone_length_consistency_loss


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    sequences = load_sequences(args.pose_dir)
    dataset = GestureWindowDataset(sequences, window_len=args.window_len)
    print(f"Built {len(dataset)} training windows")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = GestureRNN(hidden_size=args.hidden_size, num_layers=args.num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    # mixed precision helps a lot on 4-6GB GPUs like the RTX 3050
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(os.path.dirname(args.checkpoint) or ".", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_position_loss = 0.0
        total_bone_loss = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=use_amp):
                preds, _ = model(x)
                position_loss = loss_fn(preds, y)
                bone_loss = bone_length_consistency_loss(preds)
                loss = position_loss + args.bone_weight * bone_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * x.size(0)
            total_position_loss += position_loss.item() * x.size(0)
            total_bone_loss += bone_loss.item() * x.size(0)

        avg_loss = total_loss / len(dataset)
        avg_pos = total_position_loss / len(dataset)
        avg_bone = total_bone_loss / len(dataset)
        if epoch % max(1, args.epochs // 20) == 0 or epoch == args.epochs:
            print(f"Epoch {epoch}/{args.epochs} - total: {avg_loss:.6f}  position: {avg_pos:.6f}  bone: {avg_bone:.6f}")

    torch.save(
        {
            "model_state": model.state_dict(),
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "window_len": args.window_len,
        },
        args.checkpoint,
    )
    print(f"\nSaved checkpoint to {args.checkpoint}")


def main():
    parser = argparse.ArgumentParser(description="Layer 3: train gesture motion model")
    parser.add_argument("--pose-dir", required=True, help="Directory of pose.json files from Layer 2")
    parser.add_argument("--checkpoint", default="checkpoints/gesture_model.pt")
    parser.add_argument("--window-len", type=int, default=30, help="Frames per training window")
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--bone-weight",
        type=float,
        default=0.5,
        help="Weight for bone-length consistency loss (prevents stretchy/warping hands). "
        "Raise if hands still look unnatural, lower if motion looks too stiff.",
    )
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
