"""
Renders the FULL animation (all frames) to a silent video file.

Audio is intentionally NOT added here — Blender 5.0's video-editor Python
API for adding sound strips changed recently and is unstable even in
Blender's own bug tracker as of this writing. Instead, run
mux_audio.py (separate, regular Python script, not run inside Blender)
afterward to combine this silent video with your voice track using a
more reliable tool.

USAGE:
  1. Edit OUTPUT_VIDEO_PATH below to wherever you want the silent video saved
  2. Scripting tab -> paste this in -> Run Script
  3. This WILL take a while (rendering all 860 frames, not just one) —
     watch the System Console for progress, don't touch the viewport
     while it runs
"""

import bpy
import os

# ---- EDIT THIS PATH ----
OUTPUT_VIDEO_PATH = r"C:\Users\Lenovo\Desktop\coding\ai avtar\avatar_project\avatar_project\layer5_realism\output\final_video_silent.mp4"
# --------------------------


def setup_render_settings():
    scene = bpy.context.scene
    # Blender 5.0+ requires media_type to be set to 'VIDEO' before FFMPEG
    # becomes a valid file_format option — without this line it raises
    # "enum FFMPEG not found" even though FFMPEG output is fully supported.
    scene.render.image_settings.media_type = "VIDEO"
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.filepath = OUTPUT_VIDEO_PATH

    # Make sure we're on EEVEE, not Cycles — Cycles is a full path-tracer
    # and is dramatically heavier, especially with subsurface scattering
    # skin material in the scene. This is very likely what caused a
    # previous freeze when Cycles got set by mistake.
    if scene.render.engine not in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        print(f"WARNING: engine was '{scene.render.engine}', switching to EEVEE")
        scene.render.engine = "BLENDER_EEVEE_NEXT"

    # Lower samples than the viewport default — reduces render time/load
    # substantially with minimal visible quality loss for this kind of scene.
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 32

    out_dir = os.path.dirname(OUTPUT_VIDEO_PATH)
    os.makedirs(out_dir, exist_ok=True)

    print(f"Render output set to {OUTPUT_VIDEO_PATH}")
    print(f"Render engine: {scene.render.engine}")
    print(f"Rendering frames {scene.frame_start} to {scene.frame_end}")


def main():
    setup_render_settings()
    print("Starting full animation render — this may take several minutes depending on frame count and GPU.")
    bpy.ops.render.render(animation=True)
    print(f"DONE. Silent video saved to: {OUTPUT_VIDEO_PATH}")
    print("Next: run mux_audio.py (in a regular terminal, NOT inside Blender) to add your voice track.")


main()

