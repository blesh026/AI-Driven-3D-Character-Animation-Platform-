"""
Layer 1: Voice engine abstraction.

Two backends:
  - ElevenLabsTTS   -> real, natural voice (needs API key, sign up at elevenlabs.io)
  - LocalStubTTS    -> no key needed, lets you test the pipeline plumbing today

Swap is one line: change which class you instantiate in main.py.
"""

import os
import wave
import struct
import math
from abc import ABC, abstractmethod

try:
    import requests
except ImportError:
    requests = None


class TTSEngine(ABC):
    @abstractmethod
    def synthesize(self, text: str, out_path: str) -> str:
        """Convert text to an audio file, return the file path."""
        raise NotImplementedError


class ElevenLabsTTS(TTSEngine):
    """Real neural voice via ElevenLabs API. Requires ELEVENLABS_API_KEY."""

    BASE_URL = "https://api.elevenlabs.io/v1/text-to-speech"

    def __init__(self, voice_id: str, api_key: str | None = None):
        self.voice_id = voice_id
        self.api_key = api_key or os.environ.get("ELEVENLABS_API_KEY")
        if not self.api_key:
            raise ValueError(
                "No ElevenLabs API key found. Set ELEVENLABS_API_KEY env var "
                "or pass api_key= explicitly."
            )
        if requests is None:
            raise ImportError("Install 'requests' first: pip install requests")

    def synthesize(self, text: str, out_path: str) -> str:
        url = f"{self.BASE_URL}/{self.voice_id}"
        headers = {
            "xi-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        with open(out_path, "wb") as f:
            f.write(resp.content)
        return out_path


class LocalStubTTS(TTSEngine):
    """
    No API key, no internet needed. Generates a placeholder tone-beep .wav
    scaled to roughly match how long the real speech would be, so you can
    test the rest of the pipeline (timing, sync engine, file handoffs)
    before your ElevenLabs key is ready.
    """

    def synthesize(self, text: str, out_path: str) -> str:
        words = max(len(text.split()), 1)
        duration_sec = words / 2.5  # ~150 wpm speaking rate estimate
        sample_rate = 22050
        n_samples = int(duration_sec * sample_rate)
        freq = 220.0

        with wave.open(out_path, "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            for i in range(n_samples):
                t = i / sample_rate
                # gentle envelope so it's not a harsh constant tone
                envelope = 0.3 * (1 - abs((t / duration_sec) * 2 - 1))
                sample = envelope * math.sin(2 * math.pi * freq * t)
                wf.writeframes(struct.pack("<h", int(sample * 32767)))

        print(
            f"[LocalStubTTS] Wrote {duration_sec:.1f}s placeholder audio "
            f"for {words} words -> {out_path}"
        )
        return out_path


def get_engine(use_real: bool = False, voice_id: str = "") -> TTSEngine:
    """Factory: flips between real and stub backend with one flag."""
    if use_real:
        return ElevenLabsTTS(voice_id=voice_id)
    return LocalStubTTS()
