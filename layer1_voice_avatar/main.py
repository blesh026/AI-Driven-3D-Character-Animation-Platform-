"""
Layer 1 demo: text -> audio file.

Run today (no API key needed):
    python main.py

Once you have an ElevenLabs key:
    export ELEVENLABS_API_KEY="your_key_here"
    python main.py --real --voice-id YOUR_VOICE_ID
"""

import argparse
import os

from tts_engine import get_engine


def main():
    parser = argparse.ArgumentParser(description="Layer 1: voice generation")
    parser.add_argument(
        "--real",
        action="store_true",
        help="Use ElevenLabs instead of the local stub (needs API key).",
    )
    parser.add_argument(
        "--voice-id",
        default="",
        help="ElevenLabs voice ID (find one at elevenlabs.io/voice-library).",
    )
    parser.add_argument(
        "--text",
        default=(
            "Hello, this is a test of the avatar voice pipeline. "
            "Once this sounds right, the next layer adds gestures and motion."
        ),
        help="Text to synthesize.",
    )
    args = parser.parse_args()

    os.makedirs("output", exist_ok=True)
    out_path = os.path.join("output", "voice_sample.wav")

    engine = get_engine(use_real=args.real, voice_id=args.voice_id)
    result_path = engine.synthesize(args.text, out_path)

    print(f"\nDone. Audio saved to: {result_path}")
    if not args.real:
        print(
            "\nThis is placeholder audio (a tone, not real speech) — it's here "
            "so the rest of your pipeline (timing, file handoff, sync engine) "
            "has something to run against today.\n"
            "Once you sign up at elevenlabs.io and get an API key, run:\n"
            '  export ELEVENLABS_API_KEY="your_key_here"\n'
            "  python main.py --real --voice-id <voice_id>\n"
        )


if __name__ == "__main__":
    main()
