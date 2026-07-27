"""
Layer 2: Pose + hand extraction from reference video.

Turns a video of a speaker into a sequence of 3D landmark coordinates
(body pose + both hands, per frame) saved as a .json file. This is the
raw material Layer 3 will use to fine-tune a motion model on
communication style (gesture timing, emphasis, hand shapes).

Usage:
    python extract_pose.py --video path/to/clip.mp4 --out output/clip_pose.json
"""

import argparse
import json
import os

import cv2
import mediapipe as mp

mp_holistic = mp.solutions.holistic


def landmarks_to_list(landmark_list):
    """Convert a MediaPipe landmark set to a plain list of dicts, or None."""
    if landmark_list is None:
        return None
    return [
        {"x": lm.x, "y": lm.y, "z": lm.z, "visibility": getattr(lm, "visibility", None)}
        for lm in landmark_list.landmark
    ]


def extract_video(video_path: str, out_path: str, sample_every_n: int = 1):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frames_data = []
    frame_idx = 0
    detected_count = 0

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
    ) as holistic:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % sample_every_n == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(rgb)

                pose = landmarks_to_list(results.pose_landmarks)
                left_hand = landmarks_to_list(results.left_hand_landmarks)
                right_hand = landmarks_to_list(results.right_hand_landmarks)

                if pose is not None:
                    detected_count += 1

                frames_data.append(
                    {
                        "frame": frame_idx,
                        "timestamp_sec": round(frame_idx / fps, 3),
                        "pose": pose,
                        "left_hand": left_hand,
                        "right_hand": right_hand,
                    }
                )

            frame_idx += 1

    cap.release()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    payload = {
        "source_video": os.path.basename(video_path),
        "fps": fps,
        "total_frames_in_video": total_frames,
        "frames_sampled": len(frames_data),
        "frames_with_pose_detected": detected_count,
        "landmark_format": "normalized (0-1) image coordinates, x/y/z/visibility",
        "frames": frames_data,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f)

    detection_rate = (detected_count / len(frames_data) * 100) if frames_data else 0
    print(
        f"Processed {len(frames_data)} sampled frames from {video_path}\n"
        f"Pose detected in {detected_count} frames ({detection_rate:.0f}%)\n"
        f"Saved to {out_path}"
    )
    if detection_rate < 50 and frames_data:
        print(
            "Warning: pose detected in less than half the frames. "
            "Check that the speaker is clearly visible / well lit in the source clip."
        )


def main():
    parser = argparse.ArgumentParser(description="Layer 2: extract pose + hand landmarks from a video")
    parser.add_argument("--video", required=True, help="Path to input video (mp4, mov, etc.)")
    parser.add_argument("--out", default="output/pose_data.json", help="Path to save extracted landmarks")
    parser.add_argument(
        "--sample-every-n",
        type=int,
        default=1,
        help="Process every Nth frame (use 2 or 3 to speed up long videos)",
    )
    args = parser.parse_args()
    extract_video(args.video, args.out, args.sample_every_n)


if __name__ == "__main__":
    main()
