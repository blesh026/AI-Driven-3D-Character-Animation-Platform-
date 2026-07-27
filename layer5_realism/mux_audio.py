"""
Combines the silent video rendered by Blender with your voice audio track
into one final video file.

IMPORTANT: run this in a regular terminal/Command Prompt, NOT inside
Blender's Scripting tab — this is plain Python using a bundled ffmpeg,
nothing Blender-specific.

Setup (one time):
    pip install imageio-ffmpeg

Usage:
    python mux_audio.py
"""

import subprocess
import os
import imageio_ffmpeg

# ---- EDIT THESE THREE PATHS ----
VIDEO_PATH = r"C:\Users\Lenovo\Desktop\coding\ai avtar\avatar_project\avatar_project\layer5_realism\output\final_video_silent0001-1743_L.mp4"
AUDIO_PATH = r"C:\Users\Lenovo\Desktop\coding\ai avtar\avatar_project\avatar_project\layer5_realism\varun_7dd37733.wav"
OUTPUT_PATH = r"C:\Users\Lenovo\Desktop\coding\ai avtar\avatar_project\avatar_project\layer5_realism\output\final_video_2.mp4"
# ----------------------------------


def main():
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}\nRun the Blender render script first.")
    if not os.path.exists(AUDIO_PATH):
        raise FileNotFoundError(f"Audio not found: {AUDIO_PATH}\nCheck AUDIO_PATH matches your actual file.")

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    cmd = [
        ffmpeg_exe, "-y",
        "-i", VIDEO_PATH,
        "-i", AUDIO_PATH,
        "-c:v", "copy",       # don't re-encode video, just repackage — fast, no quality loss
        "-c:a", "aac",
        "-shortest",           # trim to whichever of video/audio is shorter, avoids trailing silence/freeze
        OUTPUT_PATH,
    ]

    print("Combining video + audio...")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print("ffmpeg failed. Error output:")
        print(result.stderr[-2000:])  # last part of the error, usually the useful bit
        raise RuntimeError("Muxing failed — see error above.")

    print(f"DONE. Final video with audio saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
