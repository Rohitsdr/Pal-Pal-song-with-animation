# Pal Pal — Traditional 2D Animated Music Video

A frame-by-frame traditional 2D animated music video (`1280x720`, `24 fps`, `57.17s` / `1,372 frames`) rendered in Python (Pillow + NumPy + FFmpeg) and synced to the uploaded `0:57` audio track.

## Traditional Animation Specs
- **Timeline & Frame Rate:** `24 fps`
  - **On Twos (`12 drawings/s`):** Character acting, slow 4-drawing eye blink, 16-drawing melancholic walk cycle with 2-frame delayed coat/hair secondary action, mirror wash, and turn-away movement.
  - **On Ones (`24 drawings/s`):** 24-frame foreground rain cel loop, cold-air breath mist & swirling ink washes, multi-plane camera pans & pull-back, rooftop 8-drawing wind loop, and smoke-dissolve particles.
- **Color Palette:** Deep indigo, charcoal grey, muted violet, faint blue neon rim light, and warm sodium-vapor amber.
- **Medium Aesthetic:** Rough multi-pass pencil/ink linework with hand-drawn line boil, cold-press watercolor paper grain, and multi-plane parallax layers.

## Files
- [traditional_animation_music_video.mp4](traditional_animation_music_video.mp4) — Final rendered 720p 24fps MP4 with synced audio
- [adapted_animation_script.md](adapted_animation_script.md) — Time-synced 6-scene traditional animation production script
- [render_animation.py](render_animation.py) — Multi-plane traditional animation renderer & FFmpeg encoder
- [keyframes_preview/](keyframes_preview/) — Sample rendered keyframes across all 6 scenes
- [requirements.txt](requirements.txt) — Python dependencies

## Reproducing the Render
```bash
pip install -r requirements.txt
python render_animation.py
```
