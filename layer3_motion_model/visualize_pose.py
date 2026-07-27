"""
Quick visual sanity check: renders a pose.json (from Layer 2 or Layer 3's
generate.py) as an animated stick-figure GIF, so you can eyeball whether
the motion looks like plausible human movement before touching Blender.

Usage:
    python visualize_pose.py --json output/generated.json --out output/preview.gif
"""

import argparse
import json

import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Standard MediaPipe body landmark connections for RAW Layer 2 output
# (full 33-point pose, as extract_pose.py saves it). Face landmarks (0-10)
# are intentionally skipped — not needed for gesture review and just add
# visual clutter as unconnected dots.
POSE_CONNECTIONS_FULL33 = [
    (11, 12),  # shoulders
    (11, 13), (13, 15),  # left arm: shoulder-elbow-wrist
    (12, 14), (14, 16),  # right arm: shoulder-elbow-wrist
    (15, 17), (15, 19), (15, 21),  # left wrist to pinky/index/thumb base
    (16, 18), (16, 20), (16, 22),  # right wrist to pinky/index/thumb base
    (11, 23), (12, 24), (23, 24),  # torso
    (23, 25), (25, 27),  # left leg
    (24, 26), (26, 28),  # right leg
]

FACE_INDICES = set(range(0, 11))  # skip these when scattering raw33 points

# Connections for the reduced 14-point upper-body-only format that Layer 3's
# generate.py produces (see pose_vector.py UPPER_BODY_INDICES). No legs —
# by design, since webcam footage rarely has legs in frame anyway.
# Local order: [11,12,13,14,15,16,17,18,19,20,21,22,23,24] -> positions 0-13
POSE_CONNECTIONS_UPPER14 = [
    (0, 1),          # shoulders (11-12)
    (0, 2), (2, 4),  # left arm: shoulder-elbow-wrist (11-13-15)
    (1, 3), (3, 5),  # right arm: shoulder-elbow-wrist (12-14-16)
    (0, 12), (1, 13), (12, 13),  # torso: shoulders to hips, hip line
    (4, 6), (4, 8), (4, 10),   # left wrist to pinky/index/thumb base
    (5, 7), (5, 9), (5, 11),   # right wrist to pinky/index/thumb base
]

# Standard MediaPipe hand landmark connections (21 points)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (5, 9), (9, 10), (10, 11), (11, 12),   # middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                # palm base
]


def extract_xy(landmarks):
    if not landmarks:
        return None, None
    xs = [lm["x"] for lm in landmarks]
    ys = [1.0 - lm["y"] for lm in landmarks]  # flip y: image coords -> plot coords
    return xs, ys


def draw_frame(ax, frame):
    ax.clear()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")

    pose_xs, pose_ys = extract_xy(frame.get("pose"))
    if pose_xs:
        # auto-detect: 33 points = raw Layer 2 output, 14 = Layer 3 generated
        is_full33 = len(pose_xs) >= 33
        pose_connections = POSE_CONNECTIONS_FULL33 if is_full33 else POSE_CONNECTIONS_UPPER14

        if is_full33:
            plot_xs = [x for i, x in enumerate(pose_xs) if i not in FACE_INDICES]
            plot_ys = [y for i, y in enumerate(pose_ys) if i not in FACE_INDICES]
        else:
            plot_xs, plot_ys = pose_xs, pose_ys

        ax.scatter(plot_xs, plot_ys, c="dodgerblue", s=15, zorder=3)
        for a, b in pose_connections:
            if a < len(pose_xs) and b < len(pose_xs):
                ax.plot([pose_xs[a], pose_xs[b]], [pose_ys[a], pose_ys[b]], c="dodgerblue", linewidth=2)

    for hand_key, color in [("left_hand", "orangered"), ("right_hand", "seagreen")]:
        hxs, hys = extract_xy(frame.get(hand_key))
        if hxs:
            ax.scatter(hxs, hys, c=color, s=8, zorder=3)
            for a, b in HAND_CONNECTIONS:
                if a < len(hxs) and b < len(hxs):
                    ax.plot([hxs[a], hxs[b]], [hys[a], hys[b]], c=color, linewidth=1)


def main():
    parser = argparse.ArgumentParser(description="Visualize a pose.json as an animated stick figure")
    parser.add_argument("--json", required=True, help="Path to a pose.json (from Layer 2 or generate.py)")
    parser.add_argument("--out", default="output/preview.gif")
    parser.add_argument("--max-frames", type=int, default=150, help="Cap frames to keep GIF size reasonable")
    parser.add_argument("--fps", type=int, default=15, help="Playback fps for the GIF")
    args = parser.parse_args()

    with open(args.json) as f:
        data = json.load(f)

    frames = data["frames"][: args.max_frames]
    if not frames:
        raise ValueError("No frames found in the given json file.")

    fig, ax = plt.subplots(figsize=(5, 5))

    def update(i):
        draw_frame(ax, frames[i])
        ax.set_title(f"frame {i+1}/{len(frames)}", fontsize=9)

    anim = animation.FuncAnimation(fig, update, frames=len(frames), interval=1000 / args.fps)

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    anim.save(args.out, writer="pillow", fps=args.fps)
    plt.close(fig)

    print(f"Saved {len(frames)}-frame animation to {args.out}")
    print("Open that file in any image viewer / browser to watch it play.")


if __name__ == "__main__":
    main()
