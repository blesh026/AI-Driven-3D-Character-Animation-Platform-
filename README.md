# AI Avatar Content Pipeline

An end-to-end pipeline that turns a script and a voice into a rendered video of a 3D avatar speaking and gesturing naturally in a custom studio scene — built from scratch as a learning project spanning ML, computer vision, and 3D graphics.

## What this does

Give it a script and a voice, and it produces a finished video of an animated 3D avatar:
**voice generation → audio-driven gesture generation → 3D character animation → studio scene → rendered video with synced audio.**

## Pipeline overview

```
Layer 1 — Voice
  Text-to-speech via ElevenLabs, with a local offline fallback for testing
  without an API key.

Layer 2 — Pose Extraction
  MediaPipe-based extraction of body/hand landmarks from self-recorded
  reference video, building a personal gesture dataset.

Layer 3 — Custom Motion Model (experimental)
  A GRU-based sequence model trained from scratch on the extracted
  landmark data, with a bone-length consistency loss to reduce
  unnatural stretching in generated motion. Fully self-contained and
  trainable on a single consumer laptop GPU (RTX 3050, 6GB).

Layer 4 — Retargeting (superseded, see note below)
  Blender Python scripts to retarget generated motion onto a rigged
  3D character (Mixamo), including automated bone-name resolution to
  handle Blender's import-numbering quirks. Built for the custom
  Layer 3 model's output — bypassed once EMAGE was integrated, since
  EMAGE's SMPL-X output loads directly via the official SMPL-X Blender
  add-on, with no custom retargeting step needed. Not a separate
  project folder; documented here as part of the technical journey.


Layer 5 — Realism & Production
  - Swapped in EMAGE (CVPR 2024) — a pretrained, audio-driven, full-body
    + face co-speech gesture model — after validating it produced
    substantially more natural motion than the from-scratch model above.
  - SMPL-X body with skin-realistic shading (subsurface scattering).
  - Simple clothing via Surface Deform binding (follows animation
    without full cloth simulation).
  - Custom-built studio backdrop: wall, floor, shelf with props, warm
    practical lighting, and a cool "window glow" for visual contrast.
  - Full animation rendering (EEVEE, with motion blur) via Blender's
    command-line background mode for stability.
  - Audio muxing via a separate ffmpeg-based script.
```

## Why a pretrained model was swapped in partway through

The custom Layer 3 model was trained on only a few minutes of self-recorded
footage — enough to prove the pipeline end-to-end, but not enough data to
produce highly natural motion. EMAGE, trained on ~76 hours of professional
audio-motion capture data, produced clearly better results in a side-by-side
comparison. Rather than over-invest in scaling up personal data collection
and training compute, the project pivoted to use EMAGE for production
quality while keeping the custom pipeline as a documented, working
from-scratch alternative.

## Tech stack

- **Voice**: ElevenLabs API
- **Pose extraction**: MediaPipe (pinned to a legacy version for API compatibility)
- **Custom motion model**: PyTorch (GRU + custom bone-length loss)
- **Pretrained motion**: EMAGE (PantoMatrix), SMPL-X body format
- **3D & rendering**: Blender 5.x (Python scripting API), EEVEE
- **Audio/video muxing**: ffmpeg (via imageio-ffmpeg)
- **Compute**: trained/run on a single RTX 3050 (6GB) laptop GPU; EMAGE inference run on free Google Colab GPU

## Key engineering challenges solved

- Diagnosed and fixed a MediaPipe API version break (legacy `Holistic` API removed in newer releases)
- Fixed exploding/washed-out lighting from unrealistic light energy values
- Solved Blender bone-name drift across repeated FBX imports with suffix-flexible name resolution
- Adapted to a Blender 5.0 API breaking change requiring `media_type` to be set before FFmpeg output becomes valid
- Diagnosed GPU-related freezes traced to live "Rendered" viewport mode with duplicate heavy objects, and to accidentally-enabled Cycles instead of EEVEE — resolved by rendering via command-line background mode instead of the interactive GUI
- Fixed a stereoscopic/anaglyph rendering bug from an unintentionally-enabled Multi-View setting
- Built a bone-length consistency loss to reduce "stretchy" unnatural hand motion in the custom model's output

## Setup & usage

Each layer folder contains its own README with exact setup and run instructions. High-level flow:

1. `layer1_voice_avatar/` — generate voice audio
2. `layer2_pose_extraction/` — extract pose data from your own reference clips (only needed for the custom model path)
3. `layer3_motion_model/` — train/generate custom motion (optional — see note above on EMAGE)
4. `layer4_retargeting/` — retarget motion onto a rigged avatar in Blender
5. `layer5_realism/` — studio scene, clothing, realistic shading, final render + audio mux

## Credits

- [EMAGE / PantoMatrix](https://github.com/PantoMatrix/PantoMatrix) — pretrained audio-driven gesture generation
- [SMPL-X](https://smpl-x.is.tue.mpg.de/) — body model and Blender add-on
- [Mixamo](https://www.mixamo.com/) — rigged character and reference animations
- [MediaPipe](https://github.com/google-ai-edge/mediapipe) — pose/hand landmark extraction
- [ElevenLabs](https://elevenlabs.io/) — voice synthesis

## License / usage note

Built as a personal learning project. EMAGE, SMPL-X, and Mixamo each have their own licensing terms for the underlying models/assets — check their respective sites before commercial use.

## Project output
https://github.com/user-attachments/assets/8bc88240-e5ae-401d-8aa8-9fa4be2d6610

