"""Traditional 2D Animation Renderer for 0:57 Punjabi Audio Track.

Produces a 1280x720 24fps MP4 animated "on twos" (12 drawings/s) for character
acting and "on ones" (24 drawings/s) for rain, mist, wind, camera pans, and
watercolor/ink washes, using a multi-plane painted layer pipeline.
"""

from __future__ import annotations

import math
import os
import subprocess
import time
from dataclasses import dataclass

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

WIDTH, HEIGHT = 1280, 720
FPS = 24
TOTAL_FRAMES = 1372  # 57.168s at 24fps

_LOCAL_AUDIO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio.mp3")
_FALLBACK_AUDIO = (
    r"C:\Users\rohit\.gemini\antigravity\brain\df9323db-2ec3-4ba5-aeaa-84b00ba355dc"
    r"\.user_uploaded\uploaded_media_1796830139219.mp3"
)
AUDIO_PATH = _LOCAL_AUDIO if os.path.exists(_LOCAL_AUDIO) else _FALLBACK_AUDIO
OUTPUT_MP4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "traditional_animation_music_video.mp4")
PREVIEW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keyframes_preview")

# Core color palette
INDIGO_DEEP = (11, 15, 38)
INDIGO_MID = (24, 31, 68)
CHARCOAL = (24, 26, 34)
CHARCOAL_MID = (44, 47, 58)
VIOLET_MUTE = (72, 52, 102)
VIOLET_PALE = (122, 92, 148)
AMBER_LAMP = (242, 159, 56)
AMBER_DAWN = (232, 132, 68)
NEON_BLUE = (84, 174, 255)
NEON_VIOLET = (168, 96, 224)
CHALK_WHITE = (238, 236, 232)
INK_BLACK = (12, 13, 18)


@dataclass(frozen=True)
class LyricCue:
    start_f: int
    end_f: int
    text: str
    style: str = "chalk"  # 'chalk' or 'sky_brush'


LYRICS: list[LyricCue] = [
    LyricCue(8, 106, "Tera mera afsana poora hoya na jaana…", "chalk"),
    LyricCue(110, 212, "Hovaan band kamre vich kalla, phir vi disda ae parshavaan…", "chalk"),
    LyricCue(218, 322, "Saare puchde ne mainu kyon main gallan nahi karda…", "chalk"),
    LyricCue(326, 434, "Kinne sohne ne chehre ethe dil kyon nahi ae bharda…", "chalk"),
    LyricCue(450, 548, "Je na deedaar hoya…", "chalk"),
    LyricCue(554, 654, "Ohna chir din nahi oh chadhda…", "chalk"),
    LyricCue(664, 756, "Dil kare dildariyaan…", "chalk"),
    LyricCue(762, 872, "Bina gallan saariyaan naal lad'da…", "chalk"),
    LyricCue(880, 988, "Jiddan rang milde ne\nuddan hi aapan mil jaana", "sky_brush"),
    LyricCue(992, 1100, "Jiddan phul khilde ne\nuddan hi dohan khil jaana", "sky_brush"),
    LyricCue(1104, 1208, "Jiddan rang milde ne\nuddan hi aapan mil jaana", "sky_brush"),
    LyricCue(1214, 1318, "Jiddan phul khilde ne\nuddan hi dohan khil jaana", "sky_brush"),
]


def load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for name in candidates:
        path = os.path.join(r"C:\Windows\Fonts", name)
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_CHALK = load_font(["Inkfree.ttf", "segoepr.ttf", "segoesc.ttf"], 30)
FONT_CHALK_SM = load_font(["Inkfree.ttf", "segoepr.ttf"], 24)
FONT_BRUSH = load_font(["MISTRAL.TTF", "BRUSHSCI.TTF", "segoeprb.ttf"], 58)


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * clamp01(t)


def lerp_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = clamp01(t)
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def analyze_audio_energy() -> tuple[np.ndarray, np.ndarray]:
    """Return per-frame normalized RMS and bass energy arrays for 24fps sync."""
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    p = subprocess.run(
        [ff, "-i", AUDIO_PATH, "-f", "f32le", "-ac", "1", "-ar", "22050", "-v", "error", "pipe:1"],
        capture_output=True,
        check=True,
    )
    samples = np.frombuffer(p.stdout, dtype=np.float32)
    sr = 22050
    hop = sr // FPS
    rms_list, bass_list = [], []
    freqs = np.fft.rfftfreq(2048, 1.0 / sr)
    bass_mask = (freqs >= 35) & (freqs <= 150)
    win = np.hanning(hop)
    for i in range(TOTAL_FRAMES):
        s0 = i * hop
        seg = samples[s0 : s0 + hop]
        if len(seg) < hop:
            seg = np.pad(seg, (0, hop - len(seg)))
        rms_list.append(float(np.sqrt(np.mean(seg ** 2))))
        spec = np.abs(np.fft.rfft(seg * win, n=2048))
        bass_list.append(float(np.mean(spec[bass_mask])))
    rms = np.array(rms_list, dtype=np.float32)
    bass = np.array(bass_list, dtype=np.float32)
    rms /= max(float(rms.max()), 1e-6)
    bass /= max(float(bass.max()), 1e-6)
    return rms, bass


def make_paper_grain(w: int, h: int) -> np.ndarray:
    """Create cold-press watercolor paper grain multiplier around ~0.94-1.03."""
    rng = np.random.default_rng(42)
    coarse = rng.normal(0.0, 1.0, (h // 8, w // 8)).astype(np.float32)
    coarse_img = Image.fromarray(((coarse * 0.15 + 0.5).clip(0, 1) * 255).astype(np.uint8))
    coarse_img = coarse_img.resize((w, h), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(3))
    fine = rng.normal(0.0, 0.022, (h, w)).astype(np.float32)
    c_arr = (np.asarray(coarse_img, dtype=np.float32) / 255.0 - 0.5) * 0.10
    grain = (0.985 + c_arr + fine).clip(0.88, 1.04)
    return grain[:, :, None]


_BLOOM_CACHE: dict[tuple[int, int], np.ndarray] = {}


def make_vertical_gradient(w: int, h: int, stops: list[tuple[float, tuple[int, int, int]]]) -> Image.Image:
    """Paint smooth vertical watercolor gradient with subtle horizontal wash mottling."""
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    rgb = np.zeros((h, 1, 3), dtype=np.float32)
    for idx in range(len(stops) - 1):
        p0, c0 = stops[idx]
        p1, c1 = stops[idx + 1]
        mask = (y >= p0) & (y <= p1)
        local_t = np.where(mask, (y - p0) / max(p1 - p0, 1e-5), 0.0)
        for ch in range(3):
            rgb[:, :, ch] += np.where(mask, c0[ch] + (c1[ch] - c0[ch]) * local_t, 0.0)
    rgb = np.broadcast_to(rgb, (h, w, 3)).copy()
    if (w, h) not in _BLOOM_CACHE:
        rng = np.random.default_rng(101)
        bloom = rng.normal(0, 12, (h // 16, w // 16, 3)).astype(np.float32)
        bloom_img = Image.fromarray(np.clip(bloom + 128, 0, 255).astype(np.uint8)).resize(
            (w, h), Image.Resampling.BICUBIC
        ).filter(ImageFilter.GaussianBlur(14))
        _BLOOM_CACHE[(w, h)] = (np.asarray(bloom_img, dtype=np.float32) - 128.0) * 0.65
    rgb += _BLOOM_CACHE[(w, h)]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def sketch_line(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    color: tuple[int, ...],
    width: int = 2,
    rng: np.random.Generator | None = None,
    jitter: float = 1.4,
    passes: int = 2,
) -> None:
    """Draw multi-stroke rough pencil/ink linework."""
    if len(pts) < 2:
        return
    if rng is None:
        draw.line(pts, fill=color, width=width, joint="curve")
        return
    for p in range(passes):
        j_pts = [
            (x + float(rng.uniform(-jitter, jitter)), y + float(rng.uniform(-jitter, jitter)))
            for x, y in pts
        ]
        w_p = max(1, width - (1 if p > 0 and width > 1 else 0))
        draw.line(j_pts, fill=color, width=w_p, joint="curve")


def smooth_curve(pts: list[tuple[float, float]], closed: bool = True, steps: int = 4) -> list[tuple[float, float]]:
    """Subdivide polygon/polyline points with Catmull-Rom splines for organic curves."""
    n = len(pts)
    if n < 3:
        return pts
    out: list[tuple[float, float]] = []
    count = n if closed else n - 1
    for i in range(count):
        p0 = pts[(i - 1) % n] if closed else pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n] if closed else pts[min(n - 1, i + 2)]
        for s in range(steps):
            t = s / steps
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, y))
    if not closed:
        out.append(pts[-1])
    return out


def sketch_polygon(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    fill: tuple[int, ...] | None,
    outline: tuple[int, ...] | None,
    width: int = 2,
    rng: np.random.Generator | None = None,
    jitter: float = 1.5,
) -> None:
    """Fill shape cleanly and add rough hand-drawn ink outline passes."""
    if fill is not None:
        draw.polygon(pts, fill=fill)
    if outline is not None:
        closed = pts + [pts[0]]
        sketch_line(draw, closed, outline, width=width, rng=rng, jitter=jitter, passes=2)


def add_glow_circle(
    layer: Image.Image,
    cx: float,
    cy: float,
    radius: float,
    color: tuple[int, int, int],
    alpha: int,
    blur: float = 24.0,
) -> None:
    """Paint soft radial light bloom onto an RGBA layer."""
    tmp = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    d.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(*color, alpha))
    tmp = tmp.filter(ImageFilter.GaussianBlur(blur))
    layer.alpha_composite(tmp)


def make_rain_cels(num_cels: int = 24) -> list[Image.Image]:
    """Pre-render a 24-frame loop of transparent diagonal rain-streak cels (on ones)."""
    cels = []
    rng = np.random.default_rng(777)
    drops = [
        (
            float(rng.uniform(0, WIDTH)),
            float(rng.uniform(0, HEIGHT)),
            float(rng.uniform(22, 68)),
            int(rng.integers(75, 165)),
            float(rng.uniform(1.0, 2.2)),
        )
        for _ in range(175)
    ]
    for f in range(num_cels):
        t = f / num_cels
        img = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        for x0, y0, length, alpha, spd in drops:
            dy = (y0 + t * HEIGHT * round(spd)) % (HEIGHT + 90) - 45
            dx = (x0 - t * 90 * round(spd)) % (WIDTH + 60) - 30
            d.line(
                [(dx, dy), (dx - length * 0.16, dy + length)],
                fill=(185, 212, 245, alpha),
                width=1 if length < 42 else 2,
            )
        cels.append(img)
    return cels


# ---------------------------------------------------------------------------
# Pre-painted multi-plane scene assets
# ---------------------------------------------------------------------------

def build_scene1_layers() -> tuple[Image.Image, Image.Image, Image.Image]:
    """Scene 1: Bedroom window interior + distant night skyline."""
    sky = make_vertical_gradient(
        WIDTH,
        HEIGHT,
        [(0.0, (9, 12, 32)), (0.55, (20, 26, 58)), (1.0, (42, 34, 68))],
    ).convert("RGBA")
    d_sky = ImageDraw.Draw(sky)
    # Distant silhouette buildings + glowing sodium-amber streetlamps through window
    rng = np.random.default_rng(12)
    bx = 360
    while bx < 1260:
        bw = int(rng.integers(48, 105))
        bh = int(rng.integers(140, 320))
        d_sky.rectangle((bx, HEIGHT - bh, bx + bw, HEIGHT), fill=(15, 18, 38, 255))
        for wy in range(HEIGHT - bh + 22, HEIGHT - 40, 26):
            for wx in range(bx + 12, bx + bw - 12, 22):
                if rng.random() < 0.24:
                    col = (*AMBER_LAMP, 160) if rng.random() < 0.65 else (*NEON_BLUE, 125)
                    d_sky.rectangle((wx, wy, wx + 8, wy + 12), fill=col)
        bx += bw + int(rng.integers(4, 16))
    # Distant sodium-vapor lamps outside
    for lx, ly in [(540, 530), (760, 555), (990, 520), (1140, 545)]:
        add_glow_circle(sky, lx, ly, 42, AMBER_LAMP, 125, blur=22)
        d_sky.ellipse((lx - 5, ly - 5, lx + 5, ly + 5), fill=(255, 215, 130, 230))
    sky = sky.filter(ImageFilter.GaussianBlur(1.5))

    # Midground: Dim watercolor bedroom wall + window frame + curtains
    room = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    dr = ImageDraw.Draw(room)
    # Interior walls framing window (window opening x: 420..1220, y: 40..610)
    wall_col = (18, 20, 32, 255)
    dr.rectangle((0, 0, 420, HEIGHT), fill=wall_col)
    dr.rectangle((420, 0, WIDTH, 48), fill=wall_col)
    dr.rectangle((1210, 0, WIDTH, HEIGHT), fill=wall_col)
    dr.rectangle((420, 600, WIDTH, HEIGHT), fill=(22, 24, 38, 255))
    # Subtle blue neon light bounce on sill and window frame
    add_glow_circle(room, 600, 330, 290, NEON_BLUE, 38, blur=65)
    # Window muntins & sill (rough ink outline)
    sill = [(390, 598), (1225, 598), (1225, 628), (390, 628)]
    sketch_polygon(dr, sill, fill=(32, 36, 54, 255), outline=INK_BLACK, width=3, rng=rng)
    for mx in [815, 420, 1210]:
        sketch_line(dr, [(mx, 48), (mx, 600)], (28, 30, 44, 255), width=10, rng=rng, passes=1)
        sketch_line(dr, [(mx, 48), (mx, 600)], INK_BLACK, width=2, rng=rng)
    sketch_line(dr, [(420, 325), (1210, 325)], (28, 30, 44, 255), width=8, rng=rng, passes=1)
    # Draped curtain on right
    curtain = [(1090, 30), (1280, 30), (1280, 720), (1140, 720), (1165, 420), (1110, 210)]
    sketch_polygon(dr, curtain, fill=(26, 22, 46, 245), outline=INK_BLACK, width=3, rng=rng)

    # Glass specular sheen layer
    glass = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glass)
    dg.polygon([(460, 60), (620, 60), (490, 590), (430, 590)], fill=(120, 175, 255, 16))
    dg.polygon([(850, 60), (960, 60), (835, 590), (775, 590)], fill=(120, 175, 255, 12))
    return sky, room, glass


def build_scene2_pan_layers() -> tuple[Image.Image, Image.Image, Image.Image]:
    """Scene 2: Wide multi-plane continuous pan layers for the wet city boulevard."""
    pan_w_far = 1920
    pan_w_mid = 2880
    pan_w_fg = 3600

    # Far skyline
    far = make_vertical_gradient(
        pan_w_far,
        HEIGHT,
        [(0.0, (10, 13, 35)), (0.48, (28, 25, 62)), (0.72, (48, 36, 76)), (1.0, (18, 20, 34))],
    ).convert("RGBA")
    df = ImageDraw.Draw(far)
    rng = np.random.default_rng(202)
    x = 0
    while x < pan_w_far:
        w = int(rng.integers(70, 145))
        h = int(rng.integers(150, 310))
        df.rectangle((x, 470 - h, x + w, 470), fill=(19, 22, 44, 255))
        x += w + int(rng.integers(6, 22))
    far = far.filter(ImageFilter.GaussianBlur(1.5))

    # Midground wet boulevard + buildings + neon signs + sodium-vapor streetlamps
    mid = Image.new("RGBA", (pan_w_mid, HEIGHT), (0, 0, 0, 0))
    dm = ImageDraw.Draw(mid)
    # Wet asphalt road & sidewalk
    dm.rectangle((0, 455, pan_w_mid, 505), fill=(32, 34, 48, 255))  # sidewalk
    dm.rectangle((0, 505, pan_w_mid, HEIGHT), fill=(18, 20, 32, 255))  # wet street
    sketch_line(dm, [(0, 505), (pan_w_mid, 505)], (62, 66, 86, 200), width=2)
    # Shopfronts & blurred neon signs
    sx = 40
    while sx < pan_w_mid - 160:
        sw = int(rng.integers(150, 260))
        sh = int(rng.integers(210, 340))
        dm.rectangle((sx, 455 - sh, sx + sw, 455), fill=(24, 25, 38, 245), outline=INK_BLACK, width=2)
        # Neon sign
        sign_col = NEON_BLUE if rng.random() < 0.5 else NEON_VIOLET
        ny = int(rng.integers(220, 360))
        add_glow_circle(mid, sx + sw * 0.5, ny, 55, sign_col, 70, blur=26)
        dm.rectangle((sx + 25, ny - 14, sx + sw - 25, ny + 14), outline=(*sign_col, 210), width=3)
        # Pavement puddle reflection under shop/lamp
        dm.ellipse((sx + 10, 535, sx + sw - 20, 620), fill=(28, 32, 54, 150))
        sx += sw + int(rng.integers(24, 70))

    # Sodium-vapor streetlamps along boulevard
    for lx in range(180, pan_w_mid, 380):
        dm.line([(lx, 175), (lx, 495)], fill=(20, 22, 32, 255), width=7)
        dm.line([(lx, 178), (lx + 42, 172)], fill=(20, 22, 32, 255), width=5)
        add_glow_circle(mid, lx + 42, 176, 88, AMBER_LAMP, 120, blur=36)
        dm.ellipse((lx + 34, 170, lx + 50, 184), fill=(255, 224, 150, 245))
        # Warm puddle shimmer directly below streetlamp
        add_glow_circle(mid, lx + 30, 585, 78, AMBER_LAMP, 65, blur=28)

    # Foreground dark passing posts/trees for multi-plane parallax
    fg = Image.new("RGBA", (pan_w_fg, HEIGHT), (0, 0, 0, 0))
    dfg = ImageDraw.Draw(fg)
    for px in range(420, pan_w_fg, 760):
        dfg.rectangle((px, 0, px + 26, HEIGHT), fill=(10, 11, 18, 225))
    fg = fg.filter(ImageFilter.GaussianBlur(2.5))
    return far, mid, fg


def build_scene4_mirror_bg() -> Image.Image:
    """Scene 4: Cramped dark room with cracked wall mirror frame."""
    bg = make_vertical_gradient(
        WIDTH,
        HEIGHT,
        [(0.0, (16, 16, 26)), (0.5, (28, 26, 40)), (1.0, (14, 14, 22))],
    ).convert("RGBA")
    d = ImageDraw.Draw(bg)
    # Gritty vertical wallpaper streaks
    rng = np.random.default_rng(404)
    for x in range(0, WIDTH, 48):
        d.line([(x, 0), (x, HEIGHT)], fill=(12, 12, 20, 90), width=2)
    # Mirror outer frame (x: 420..920, y: 75..615)
    sketch_polygon(
        d,
        [(405, 60), (935, 60), (935, 630), (405, 630)],
        fill=(34, 30, 44, 255),
        outline=INK_BLACK,
        width=4,
        rng=rng,
    )
    # Mirror glass interior
    d.rectangle((428, 84, 912, 606), fill=(26, 32, 54, 255))
    return bg


def build_scene5_rooftop_layers() -> tuple[Image.Image, Image.Image, Image.Image]:
    """Scene 5: High-angle panoramic rooftop overlooking glowing city horizon."""
    # Far sky + dawn-potential horizon base
    sky = make_vertical_gradient(
        WIDTH,
        HEIGHT,
        [(0.0, (9, 12, 34)), (0.45, (28, 28, 66)), (0.75, (64, 44, 92)), (1.0, (24, 22, 42))],
    ).convert("RGBA")
    # Sprawling glowing city horizon below y=360
    city = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    dc = ImageDraw.Draw(city)
    rng = np.random.default_rng(505)
    # Distant grid of amber & violet city lights
    for layer_idx, (y_base, h_max, col_b) in enumerate(
        [(395, 95, (24, 24, 48, 255)), (455, 115, (18, 20, 38, 255)), (530, 125, (14, 15, 28, 255))]
    ):
        x = 0
        while x < WIDTH:
            bw = int(rng.integers(26, 72))
            bh = int(rng.integers(28, h_max))
            dc.rectangle((x, y_base - bh, x + bw, HEIGHT), fill=col_b)
            # Scattered distant lights
            for _ in range(int(bw * bh / 260)):
                lx = int(rng.integers(x + 3, x + bw - 3))
                ly = int(rng.integers(y_base - bh + 6, y_base + 45))
                if ly < HEIGHT - 15:
                    lcol = AMBER_LAMP if rng.random() < 0.72 else NEON_BLUE
                    dc.rectangle((lx, ly, lx + 3, ly + 3), fill=(*lcol, int(rng.integers(120, 235))))
            x += bw + int(rng.integers(2, 10))
    # City horizon amber atmospheric glow
    add_glow_circle(city, WIDTH * 0.5, 450, 320, AMBER_LAMP, 55, blur=95)

    # Rooftop ledge & railing foreground plane
    roof = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    dr = ImageDraw.Draw(roof)
    # Concrete rooftop floor sloping slightly for high-angle perspective
    sketch_polygon(
        dr,
        [(0, 505), (WIDTH, 540), (WIDTH, HEIGHT), (0, HEIGHT)],
        fill=(22, 24, 34, 255),
        outline=INK_BLACK,
        width=3,
        rng=rng,
    )
    # Railing bars along ledge
    sketch_line(dr, [(0, 445), (WIDTH, 480)], (36, 38, 52, 255), width=7, rng=rng, passes=1)
    sketch_line(dr, [(0, 445), (WIDTH, 480)], INK_BLACK, width=2, rng=rng)
    sketch_line(dr, [(0, 478), (WIDTH, 513)], (30, 32, 46, 255), width=4, rng=rng, passes=1)
    for rx in range(60, WIDTH, 145):
        ry_top = 445 + (rx / WIDTH) * 35
        sketch_line(dr, [(rx, ry_top), (rx, ry_top + 64)], (34, 36, 50, 255), width=6, rng=rng, passes=1)
        sketch_line(dr, [(rx, ry_top), (rx, ry_top + 64)], INK_BLACK, width=2, rng=rng)
    return sky, city, roof


def make_fog_band(w: int, h: int, seed: int, alpha_max: int) -> Image.Image:
    """Create tileable hand-painted mist strip for multi-plane drifting fog."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for _ in range(56):
        cx = float(rng.uniform(0, w))
        cy = float(rng.uniform(h * 0.2, h * 0.85))
        rx = float(rng.uniform(110, 290))
        ry = float(rng.uniform(28, 72))
        a = int(rng.integers(24, alpha_max))
        col = lerp_rgb((142, 138, 188), (218, 220, 238), float(rng.random()))
        d.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(*col, a))
        if cx + rx > w:
            d.ellipse((cx - w - rx, cy - ry, cx - w + rx, cy + ry), fill=(*col, a))
        if cx - rx < 0:
            d.ellipse((cx + w - rx, cy - ry, cx + w + rx, cy + ry), fill=(*col, a))
    return img.filter(ImageFilter.GaussianBlur(26))


# ---------------------------------------------------------------------------
# Character drawing routines (on twos unless noted)
# ---------------------------------------------------------------------------

def draw_scene1_character(
    canvas: Image.Image, char_step: int, f: int
) -> None:
    """Close-up by window: held cel, 4-drawing slow blink, subtle sigh shoulders."""
    rng = np.random.default_rng(1000 + char_step * 31)
    # Slow breathing cycle (quantized on twos via char_step)
    breath = math.sin(char_step * (2 * math.pi / 36.0))
    dy = breath * 4.0

    # Blink every ~64 character steps (4 drawings: half, closed, closed, half)
    b_mod = char_step % 64
    eye_open = 1.0
    if b_mod == 48 or b_mod == 51:
        eye_open = 0.38
    elif b_mod in (49, 50):
        eye_open = 0.04

    layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    # Shoulders & dark collar (lower left foreground, facing right toward window)
    shoulders = smooth_curve(
        [
            (45, 720),
            (115, 535 + dy),
            (235, 488 + dy * 1.1),
            (375, 505 + dy),
            (465, 578 + dy * 0.8),
            (515, 720),
        ],
        closed=False,
        steps=4,
    ) + [(45, 720)]
    sketch_polygon(d, shoulders, fill=(18, 20, 30, 255), outline=INK_BLACK, width=3, rng=rng)
    # Blue neon rim along right shoulder facing the window
    sketch_line(
        d,
        smooth_curve([(375, 505 + dy), (462, 576 + dy * 0.8), (510, 718)], closed=False, steps=4),
        (*NEON_BLUE, 175),
        width=4,
        rng=rng,
    )

    # Neck
    neck = [(242, 415 + dy * 0.5), (324, 415 + dy * 0.5), (334, 515 + dy), (235, 515 + dy)]
    sketch_polygon(d, neck, fill=(36, 36, 52, 255), outline=INK_BLACK, width=2, rng=rng)

    # Head in 3/4 profile facing right toward rain-streaked glass
    head = smooth_curve(
        [
            (206, 315 + dy * 0.4),
            (218, 222 + dy * 0.4),
            (285, 192 + dy * 0.4),
            (360, 214 + dy * 0.4),
            (388, 282 + dy * 0.4),
            (402, 328 + dy * 0.4),  # nose tip
            (388, 362 + dy * 0.4),  # lips
            (376, 418 + dy * 0.4),  # chin
            (312, 444 + dy * 0.4),  # jaw
            (234, 408 + dy * 0.4),
        ],
        closed=True,
        steps=4,
    )
    # Base charcoal shadow face
    sketch_polygon(d, head, fill=(32, 34, 48, 255), outline=INK_BLACK, width=3, rng=rng)
    # Faint blue neon half-lit right side of face
    lit_half = smooth_curve(
        [
            (314, 204 + dy * 0.4),
            (360, 214 + dy * 0.4),
            (388, 282 + dy * 0.4),
            (402, 328 + dy * 0.4),
            (388, 362 + dy * 0.4),
            (376, 418 + dy * 0.4),
            (318, 440 + dy * 0.4),
            (322, 325 + dy * 0.4),
        ],
        closed=True,
        steps=3,
    )
    sketch_polygon(d, lit_half, fill=(58, 92, 138, 225), outline=None, rng=rng)
    sketch_line(
        d,
        smooth_curve(
            [(360, 214 + dy * 0.4), (388, 282 + dy * 0.4), (402, 328 + dy * 0.4), (388, 362 + dy * 0.4), (376, 418 + dy * 0.4)],
            closed=False,
            steps=3,
        ),
        (*NEON_BLUE, 215),
        width=3,
        rng=rng,
    )

    # Messy dark hair
    hair = smooth_curve(
        [
            (188, 328 + dy * 0.4),
            (178, 238 + dy * 0.4),
            (225, 175 + dy * 0.4),
            (312, 165 + dy * 0.4),
            (380, 198 + dy * 0.4),
            (356, 224 + dy * 0.4),
            (326, 216 + dy * 0.4),
            (308, 256 + dy * 0.4),
            (274, 244 + dy * 0.4),
            (252, 315 + dy * 0.4),
        ],
        closed=True,
        steps=3,
    )
    sketch_polygon(d, hair, fill=(14, 15, 24, 255), outline=INK_BLACK, width=3, rng=rng)

    # Eye (blink animated cleanly over 4 drawings)
    ex, ey = 344, 294 + dy * 0.4
    eh = max(1.0, 8.5 * eye_open)
    if eye_open > 0.15:
        d.ellipse((ex - 16, ey - eh, ex + 16, ey + eh), fill=(215, 228, 245, 235), outline=INK_BLACK, width=2)
        d.ellipse((ex - 5, ey - min(5, eh), ex + 7, ey + min(5, eh)), fill=(18, 22, 38, 255))
        d.ellipse((ex + 1, ey - 2, ex + 4, ey + 1), fill=(235, 245, 255, 230))
    else:
        sketch_line(d, [(ex - 16, ey + 2), (ex + 16, ey + 2)], INK_BLACK, width=3, rng=rng)
    # Brow
    sketch_line(d, [(ex - 20, ey - 17), (ex + 16, ey - 13)], INK_BLACK, width=3, rng=rng)

    canvas.alpha_composite(layer)


def draw_walking_figure(
    layer: Image.Image,
    cx: float,
    feet_y: float,
    cycle_idx: int,
    trail_idx: int,
    scale: float = 1.0,
    rng_seed: int = 2000,
    inverted: bool = False,
    wavy_t: float = 0.0,
) -> None:
    """Draw 16-drawing melancholic walk cycle with 2-frame delayed secondary coat/hair sway."""
    rng = np.random.default_rng(rng_seed + cycle_idx * 47)
    ph = (cycle_idx / 16.0) * 2.0 * math.pi
    ph_sec = (trail_idx / 16.0) * 2.0 * math.pi  # 2 frames behind for secondary action

    bob = abs(math.sin(ph)) * -7.0 * scale
    stride_a = math.sin(ph) * 28.0 * scale
    stride_b = math.sin(ph + math.pi) * 28.0 * scale
    lift_a = max(0.0, -math.cos(ph)) * 12.0 * scale
    lift_b = max(0.0, -math.cos(ph + math.pi)) * 12.0 * scale

    d = ImageDraw.Draw(layer)
    dir_sign = -1.0 if inverted else 1.0

    def pt(dx: float, dy_up: float) -> tuple[float, float]:
        wx = 0.0
        if inverted:
            wx = math.sin(wavy_t * 6.5 + dy_up * 0.09) * 5.5
        return (cx + dx * scale + wx, feet_y - dir_sign * (dy_up * scale - bob))

    body_col = (14, 16, 26, 130) if inverted else (18, 20, 30, 255)
    coat_col = (24, 26, 40, 125) if inverted else (28, 30, 44, 255)
    outline_col = (18, 22, 38, 130) if inverted else INK_BLACK

    # Legs (walking left -> right)
    hip = pt(-2, 108)
    foot_b = pt(stride_b, lift_b)
    knee_b = pt(stride_b * 0.55 + 6, 56 + lift_b * 0.5)
    sketch_line(d, [hip, knee_b, foot_b], body_col, width=max(2, int(13 * scale)), rng=rng, passes=1)

    foot_a = pt(stride_a, lift_a)
    knee_a = pt(stride_a * 0.55 + 8, 56 + lift_a * 0.5)
    sketch_line(d, [hip, knee_a, foot_a], body_col, width=max(2, int(14 * scale)), rng=rng, passes=1)

    # Oversized coat with secondary-action tail sway 2 frames behind footsteps
    tail_sway = math.sin(ph_sec) * 14.0 - 16.0
    coat_pts = [
        pt(-16, 212),
        pt(14, 214),
        pt(22, 138),
        pt(26 + tail_sway * 0.3, 86),
        pt(-28 + tail_sway, 82),
        pt(-24, 152),
    ]
    sketch_polygon(d, coat_pts, fill=coat_col, outline=outline_col, width=2, rng=rng)

    # Hands tucked into coat pocket, slightly hunched shoulders
    sketch_line(d, [pt(4, 198), pt(16, 148), pt(10, 128)], outline_col, width=2, rng=rng)

    # Head slightly bowed + hair trailing 2 frames behind
    head_c = pt(8, 240)
    r_h = 22 * scale
    d.ellipse((head_c[0] - r_h, head_c[1] - r_h, head_c[0] + r_h, head_c[1] + r_h), fill=body_col, outline=outline_col, width=2)

    if not inverted:
        # Stylized white skull-inspired face paint on front half of face
        skull = [
            pt(10, 252),
            pt(27, 244),
            pt(28, 224),
            pt(14, 218),
            pt(8, 232),
        ]
        sketch_polygon(d, skull, fill=(228, 226, 232, 238), outline=INK_BLACK, width=1, rng=rng)
        # Hollow dark eye socket & stylized jaw lines
        ex, ey = pt(20, 240)
        d.ellipse((ex - 4 * scale, ey - 3 * scale, ex + 4 * scale, ey + 4 * scale), fill=INK_BLACK)
        sketch_line(d, [pt(16, 225), pt(26, 224)], INK_BLACK, width=1, rng=rng)
        # Sodium-amber rim highlight on top of hair/coat
        sketch_line(d, [pt(-14, 258), pt(12, 262), pt(26, 246)], (*AMBER_LAMP, 140), width=2, rng=rng)

    # Hair locks swaying 2 frames behind
    hair_sway = math.sin(ph_sec - 0.6) * 10.0 - 12.0
    hair = [
        pt(-10, 258),
        pt(14, 260),
        pt(-6, 244),
        pt(-22 + hair_sway, 234),
        pt(-16 + hair_sway * 0.6, 250),
    ]
    sketch_polygon(d, hair, fill=body_col, outline=outline_col, width=2, rng=rng)


# ---------------------------------------------------------------------------
# Individual Scene Renderers
# ---------------------------------------------------------------------------

def render_scene1(f: int, assets: dict) -> Image.Image:
    """Scene 1 (0..215): Held cel inside bedroom, 4-drawing blink, 24-frame rain cel on glass."""
    sky, room, glass = assets["s1"]
    frame = sky.copy()
    frame.alpha_composite(assets["rain"][f % 24])
    frame.alpha_composite(glass)
    frame.alpha_composite(room)
    draw_scene1_character(frame, f // 2, f)
    return frame


def render_scene2(f: int, assets: dict) -> Image.Image:
    """Scene 2 (216..443): Multi-plane boulevard pan, 16-drawing walk cycle, puddle reflection."""
    lf = f - 216
    far, mid, fg = assets["s2"]
    frame = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 255))

    # Multi-plane pans on ones
    x_far = int((lf * 1.1) % (far.width - WIDTH))
    x_mid = int((lf * 4.2) % (mid.width - WIDTH))
    x_fg = int((lf * 7.5) % (fg.width - WIDTH))

    frame.paste(far.crop((x_far, 0, x_far + WIDTH, HEIGHT)), (0, 0))
    frame.alpha_composite(mid.crop((x_mid, 0, x_mid + WIDTH, HEIGHT)))

    # Character walks left-to-right slowly across screen while camera tracks him
    char_x = 460 + (lf / 228.0) * 260
    feet_y = 515

    # Puddle reflection below him (inverted + wavy linework)
    refl_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    cycle_idx = (f // 2) % 16
    trail_idx = (max(0, f - 2) // 2) % 16
    draw_walking_figure(
        refl_layer,
        char_x,
        feet_y + 18,
        cycle_idx,
        trail_idx,
        scale=1.08,
        rng_seed=2200,
        inverted=True,
        wavy_t=lf / 24.0,
    )
    frame.alpha_composite(refl_layer.filter(ImageFilter.GaussianBlur(1.2)))

    # Main character layer (on twos)
    char_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw_walking_figure(
        char_layer,
        char_x,
        feet_y,
        cycle_idx,
        trail_idx,
        scale=1.08,
        rng_seed=2000,
        inverted=False,
    )
    frame.alpha_composite(char_layer)

    # Cold-air breath mist (on ones)
    mist = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    dm = ImageDraw.Draw(mist)
    for k in range(5):
        age = ((lf + k * 7) % 35) / 35.0
        mx = char_x + 28 - age * 36 + math.sin(lf * 0.2 + k) * 5
        my = feet_y - 245 - age * 46
        mr = 7 + age * 26
        ma = int((1.0 - age) * 95)
        dm.ellipse((mx - mr, my - mr * 0.7, mx + mr, my + mr * 0.7), fill=(220, 230, 245, ma))
    frame.alpha_composite(mist.filter(ImageFilter.GaussianBlur(8)))

    frame.alpha_composite(assets["rain"][f % 24])
    frame.alpha_composite(fg.crop((x_fg, 0, x_fg + WIDTH, HEIGHT)))
    return frame


def render_scene3(f: int, assets: dict) -> Image.Image:
    """Scene 3 (444..659): Swirling indigo/violet ink washes, breath morph -> woman -> ash, eye zoom."""
    lf = f - 444
    dur = 216.0
    t = lf / dur
    frame = make_vertical_gradient(
        WIDTH,
        HEIGHT,
        [(0.0, (12, 16, 44)), (0.5, (48, 34, 82)), (1.0, (16, 18, 40))],
    ).convert("RGBA")

    # Swirling watercolor ink wash ribbons (on ones)
    wash = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    dw = ImageDraw.Draw(wash)
    for idx in range(7):
        col = VIOLET_MUTE if idx % 2 == 0 else INDIGO_MID
        pts = []
        for x in range(-40, WIDTH + 80, 80):
            y = (
                HEIGHT * (0.2 + idx * 0.1)
                + math.sin(x * 0.006 + lf * 0.045 + idx) * 75
                + math.cos(x * 0.011 - lf * 0.03) * 35
            )
            pts.append((x, y))
        dw.line(pts, fill=(*col, 110), width=64, joint="curve")
    frame.alpha_composite(wash.filter(ImageFilter.GaussianBlur(26)))

    # Phase A (0..0.32): Expanding breath mist fills screen -> Phase B (0.25..0.72): Woman silhouette turning & dissolving -> Phase C (0.72..1.0): Zoom into eye
    if t < 0.74:
        # Soft breath mist on its own heavily diffused layer
        mist_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        d_mist = ImageDraw.Draw(mist_layer)
        mist_scale = clamp01(t / 0.36)
        mist_fade = 1.0 - clamp01((t - 0.34) / 0.36)
        if mist_fade > 0.01:
            for k in range(16):
                ang = k * (2 * math.pi / 16) + lf * 0.018
                rad = (35 + k * 14) * (0.25 + mist_scale * 2.1)
                mx = WIDTH * 0.5 + math.cos(ang) * rad * 1.35
                my = HEIGHT * 0.52 + math.sin(ang) * rad * 0.85
                mr = 55 + mist_scale * 135
                d_mist.ellipse((mx - mr, my - mr * 0.72, mx + mr, my + mr * 0.72), fill=(215, 218, 238, int(92 * mist_fade)))
            frame.alpha_composite(mist_layer.filter(ImageFilter.GaussianBlur(34)))

        morph = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        dm = ImageDraw.Draw(morph)
        # Woman silhouette emerging from mist & turning away (on twos)
        w_alpha = int(230 * clamp01((t - 0.16) / 0.16) * (1.0 - clamp01((t - 0.55) / 0.19)))
        if w_alpha > 4:
            cs = f // 2
            rng = np.random.default_rng(3000 + cs * 19)
            turn = clamp01((t - 0.22) / 0.45)
            cx = WIDTH * 0.52 + turn * 42
            cy = HEIGHT * 0.56
            # Sculpted curved silhouette of woman turning away
            dress = smooth_curve(
                [
                    (cx - 58, cy + 215),
                    (cx - 32, cy + 70),
                    (cx - 20, cy + 12),
                    (cx - 34, cy - 36),
                    (cx - 12, cy - 48),
                    (cx + 14 - turn * 8, cy - 46),
                    (cx + 30 - turn * 14, cy - 28),
                    (cx + 22, cy + 14),
                    (cx + 46, cy + 85),
                    (cx + 78, cy + 215),
                ],
                closed=True,
                steps=4,
            )
            sketch_polygon(dm, dress, fill=(224, 220, 238, w_alpha), outline=(*VIOLET_PALE, w_alpha), width=2, rng=rng)
            # Neck + turned head
            dm.rectangle((cx - 8, cy - 64, cx + 8, cy - 42), fill=(224, 220, 238, w_alpha))
            dm.ellipse((cx - 24, cy - 108, cx + 22, cy - 58), fill=(224, 220, 238, w_alpha))
            # Flowing wind-swept hair ribbons
            for h_i in range(6):
                hy = cy - 96 + h_i * 9
                pts_h = smooth_curve(
                    [
                        (cx - 8, hy),
                        (cx - 48 - turn * 25, hy + math.sin(lf * 0.14 + h_i) * 10),
                        (cx - 105 - turn * 55, hy + 16 + math.cos(lf * 0.12 + h_i) * 16),
                        (cx - 155 - turn * 70, hy + 28 + math.sin(lf * 0.10 + h_i) * 18),
                    ],
                    closed=False,
                    steps=3,
                )
                dm.line(pts_h, fill=(210, 206, 232, int(w_alpha * 0.72)), width=4, joint="curve")

        # Drifting autumn leaves / ash particles (on ones)
        rng_p = np.random.default_rng(333)
        p_vis = clamp01((t - 0.30) / 0.18)
        if p_vis > 0.01:
            for p_i in range(70):
                px0 = WIDTH * 0.48 + float(rng_p.uniform(-110, 110))
                py0 = HEIGHT * 0.48 + float(rng_p.uniform(-160, 160))
                drift = max(0.0, t - 0.28) * float(rng_p.uniform(340, 800))
                px = px0 + drift * 0.95
                py = py0 - drift * 0.28 + math.sin(lf * 0.16 + p_i) * 18
                pa = int(215 * p_vis * (1.0 - clamp01((t - 0.60) / 0.14)))
                lcol = AMBER_DAWN if p_i % 3 == 0 else (200, 194, 216)
                dm.ellipse((px - 5, py - 2, px + 5, py + 2), fill=(*lcol, pa))

        frame.alpha_composite(morph.filter(ImageFilter.GaussianBlur(1.5)))

    # Phase C (0.65..1.0): Slow zoom into character's eye as scene darkens
    if t >= 0.62:
        zt = clamp01((t - 0.62) / 0.38)
        eye_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        de = ImageDraw.Draw(eye_layer)
        scale = 0.6 + zt * 2.1
        ex, ey = WIDTH * 0.5, HEIGHT * 0.5
        rx, ry = 135 * scale, 52 * scale
        ea = int(245 * clamp01(zt * 2.2) * (1.0 - clamp01((zt - 0.78) / 0.22)))
        de.ellipse((ex - rx, ey - ry, ex + rx, ey + ry), fill=(210, 220, 238, ea), outline=(*INK_BLACK, ea), width=4)
        ir = 48 * scale
        de.ellipse((ex - ir, ey - ir, ex + ir, ey + ir), fill=(32, 40, 74, ea))
        pr = 20 * scale
        de.ellipse((ex - pr, ey - pr, ex + pr, ey + pr), fill=(8, 9, 16, ea))
        # Tiny sodium-amber reflection glint inside eye
        de.ellipse((ex + ir * 0.32, ey - ir * 0.32, ex + ir * 0.52, ey - ir * 0.12), fill=(*AMBER_LAMP, ea))
        # Darken outer vignette
        dark_overlay = Image.new("RGBA", (WIDTH, HEIGHT), (6, 7, 14, int(220 * zt)))
        frame.alpha_composite(dark_overlay)
        frame.alpha_composite(eye_layer)

    return frame


def draw_charcoal_flash(idx: int, sub_f: int) -> Image.Image:
    """Rotoscoped-style rough charcoal pencil sketch flashes (6 frames each)."""
    img = Image.new("RGBA", (WIDTH, HEIGHT), (226, 222, 214, 255))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(4500 + (sub_f // 2) * 17 + idx * 100)

    # Expressive diagonal charcoal hatch shading along edges
    for _ in range(36):
        x0 = float(rng.uniform(0, WIDTH))
        y0 = float(rng.uniform(0, HEIGHT))
        d.line(
            [(x0, y0), (x0 + float(rng.uniform(-90, 90)), y0 + float(rng.uniform(-35, 35)))],
            fill=(40, 40, 48, 26),
            width=3,
        )

    ink = (22, 22, 28, 245)
    sketch_type = idx % 3
    if sketch_type == 0:
        # Empty passenger seat in rainy car interior
        seat = smooth_curve([(435, 680), (485, 425), (518, 175), (675, 165), (712, 415), (795, 680)], closed=False, steps=3)
        sketch_line(d, seat, ink, width=5, rng=rng, jitter=4.2, passes=3)
        sketch_line(d, [(510, 430), (728, 430)], ink, width=4, rng=rng, jitter=3.5, passes=2)
        sketch_line(d, [(545, 172), (555, 118), (645, 115), (652, 168)], ink, width=4, rng=rng, jitter=3.0, passes=2)
        sketch_line(d, [(120, 140), (1140, 110), (1220, 490)], ink, width=3, rng=rng, jitter=3.0, passes=2)
    elif sketch_type == 1:
        # Ringing phone vibrating with curved sound shockwaves
        vib = (-1 if sub_f % 2 == 0 else 1) * 8
        phone = [(545 + vib, 180), (735 + vib, 180), (735 + vib, 535), (545 + vib, 535), (545 + vib, 180)]
        sketch_line(d, phone, ink, width=6, rng=rng, jitter=4.0, passes=3)
        sketch_line(d, [(568 + vib, 218), (712 + vib, 218), (712 + vib, 478), (568 + vib, 478), (568 + vib, 218)], ink, width=3, rng=rng, jitter=3.0, passes=2)
        for arc in range(3):
            off = 28 + arc * 26
            sketch_line(d, smooth_curve([(520 - off, 250), (498 - off, 355), (520 - off, 460)], closed=False, steps=3), ink, width=4, rng=rng, jitter=2.8, passes=2)
            sketch_line(d, smooth_curve([(760 + off, 250), (782 + off, 355), (760 + off, 460)], closed=False, steps=3), ink, width=4, rng=rng, jitter=2.8, passes=2)
    else:
        # Two hands reaching out across empty space
        sketch_line(d, smooth_curve([(110, 435), (360, 388), (510, 360), (572, 342)], closed=False, steps=3), ink, width=6, rng=rng, jitter=4.0, passes=3)
        for fy in [-18, -4, 10, 24]:
            sketch_line(d, [(510, 370 + fy * 0.5), (582, 355 + fy)], ink, width=3, rng=rng, jitter=2.5, passes=2)
        sketch_line(d, smooth_curve([(1170, 415), (920, 372), (770, 355), (702, 342)], closed=False, steps=3), ink, width=6, rng=rng, jitter=4.0, passes=3)
        for fy in [-18, -4, 10, 24]:
            sketch_line(d, [(770, 365 + fy * 0.5), (692, 355 + fy)], ink, width=3, rng=rng, jitter=2.5, passes=2)

    return img


def render_scene4(f: int, assets: dict, rms: np.ndarray) -> Image.Image:
    """Scene 4 (660..878): Cracked mirror + face paint washing away + 6-frame charcoal flashes."""
    lf = f - 660
    # Bridge climax charcoal flashes from 768..878 (every 18 frames, flash 6 frames of charcoal sketch)
    if f >= 768 and (f - 768) % 18 < 6:
        flash_idx = (f - 768) // 18
        return draw_charcoal_flash(flash_idx, (f - 768) % 6)

    bg = assets["s4"].copy()
    d = ImageDraw.Draw(bg)
    cs = f // 2
    rng = np.random.default_rng(4000 + cs * 23)

    # Flickering overhead sodium-amber bulb
    flicker = 0.65 + 0.35 * math.sin(f * 0.9) * math.cos(f * 0.37) + float(rms[f]) * 0.25
    add_glow_circle(bg, 670, 38, 180, AMBER_LAMP, int(clamp01(flicker) * 95), blur=55)

    # Reflection inside mirror (x: 428..912, y: 84..606)
    wash_t = clamp01(lf / 130.0)  # face paint washes away revealing tired human expression
    refl = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    dr = ImageDraw.Draw(refl)
    # Reflection shoulders, neck & face connected seamlessly
    refl_shoulders = smooth_curve([(498, 606), (558, 462), (625, 432), (715, 432), (782, 462), (842, 606)], closed=False, steps=3) + [(498, 606)]
    sketch_polygon(dr, refl_shoulders, fill=(22, 24, 36, 255), outline=INK_BLACK, width=3, rng=rng)
    sketch_polygon(dr, [(634, 375), (706, 375), (716, 445), (624, 445)], fill=(102, 84, 86, 235), outline=INK_BLACK, width=2, rng=rng)
    # Face oval
    dr.ellipse((595, 195, 745, 395), fill=(118, 98, 100, 238), outline=INK_BLACK, width=3)
    # Remaining skull paint fading downward as rain streaks wash it off
    paint_alpha = int(230 * (1.0 - wash_t))
    if paint_alpha > 8:
        paint_top = 205 + wash_t * 110
        dr.ellipse((604, paint_top, 736, 385), fill=(226, 224, 230, paint_alpha))
    # Tired human eyes & dark under-eye circles
    for ex in [636, 704]:
        dr.arc((ex - 16, 278, ex + 16, 298), 0, 180, fill=(38, 32, 48, 220), width=2)
        dr.ellipse((ex - 12, 266, ex + 12, 282), fill=(225, 228, 235, 230), outline=INK_BLACK, width=2)
        dr.ellipse((ex - 5, 269, ex + 5, 279), fill=INK_BLACK)
        sketch_line(dr, [(ex - 16, 255), (ex + 15, 259)], INK_BLACK, width=3, rng=rng)
    # Tired downward mouth
    sketch_line(dr, [(648, 355), (670, 351), (692, 356)], INK_BLACK, width=2, rng=rng)
    # Hair
    sketch_polygon(dr, [(585, 265), (595, 185), (675, 165), (755, 192), (752, 262), (710, 225), (630, 228)], fill=(14, 15, 22, 255), outline=INK_BLACK, width=2, rng=rng)

    # Vertical water streaks washing down mirror surface (on ones)
    for k in range(18):
        sx = 460 + k * 24
        sy = ((lf * 9 + k * 47) % 500) + 84
        dr.line([(sx, sy), (sx, min(604, sy + 42))], fill=(140, 175, 220, 95), width=2)

    bg.alpha_composite(refl)

    # Cracked mirror ink lines across glass
    crack_c = (670, 315)
    for ang in [0.2, 0.9, 1.7, 2.5, 3.4, 4.2, 5.1]:
        p1 = crack_c
        p2 = (crack_c[0] + math.cos(ang) * 95, crack_c[1] + math.sin(ang) * 95)
        p3 = (p2[0] + math.cos(ang + 0.25) * 145, p2[1] + math.sin(ang + 0.25) * 145)
        d.line([p1, p2, p3], fill=(205, 215, 235, 170), width=2)
        d.line([p1, p2, p3], fill=INK_BLACK, width=1)

    # Over-the-shoulder foreground dark silhouette (left-bottom)
    ots = smooth_curve([(0, HEIGHT), (82, 435), (220, 345), (358, 428), (425, 720)], closed=False, steps=4) + [(0, HEIGHT)]
    sketch_polygon(d, ots, fill=(10, 11, 18, 255), outline=INK_BLACK, width=3, rng=rng)
    d.ellipse((125, 152, 315, 362), fill=(10, 11, 18, 255))
    return bg


def draw_rooftop_wind_character(
    canvas: Image.Image, cx: float, feet_y: float, f: int, scale: float = 1.0, alpha_mul: float = 1.0
) -> None:
    """Scene 5/6 wide silhouette on rooftop: intense 8-drawing wind loop ON ONES."""
    wind_idx = f % 8  # rapid 8-drawing loop on ones!
    ph = (wind_idx / 8.0) * 2.0 * math.pi
    rng = np.random.default_rng(5200 + wind_idx * 41)
    layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    a = int(255 * clamp01(alpha_mul))
    col = (12, 13, 22, a)
    rim = (*AMBER_LAMP, int(150 * alpha_mul))

    def p(dx: float, dy_up: float) -> tuple[float, float]:
        return (cx + dx * scale, feet_y - dy_up * scale)

    # Legs planted against wind
    sketch_line(d, [p(-10, 0), p(-6, 95)], col, width=max(2, int(11 * scale)), rng=rng, passes=1)
    sketch_line(d, [p(12, 0), p(8, 95)], col, width=max(2, int(11 * scale)), rng=rng, passes=1)

    # Whipping oversized coat tails (smooth curved cloth ribbons on ones)
    fl1 = math.sin(ph) * 24.0
    fl2 = math.cos(ph + 0.8) * 32.0
    coat = smooth_curve(
        [
            p(-17, 178),
            p(16, 178),
            p(34 + fl1 * 0.5, 130),
            p(64 + fl1, 84),
            p(94 + fl2, 42),
            p(36 + fl1 * 0.4, 48),
            p(-16, 86),
        ],
        closed=True,
        steps=4,
    )
    sketch_polygon(d, coat, fill=col, outline=(8, 9, 16, a), width=2, rng=rng)
    # Neck + Head + whipping curved hair strands
    d.rectangle((p(-8, 194)[0], p(-8, 194)[1], p(8, 172)[0], p(8, 172)[1]), fill=col)
    hc = p(0, 202)
    r = 16 * scale
    d.ellipse((hc[0] - r, hc[1] - r, hc[0] + r, hc[1] + r), fill=col)
    for hi in range(4):
        hy = 212 - hi * 5
        whip = math.sin(ph + hi * 0.95) * 14
        pts_h = smooth_curve([p(0, hy), p(24, hy + whip * 0.45), p(58, hy + whip)], closed=False, steps=3)
        sketch_line(d, pts_h, col, width=max(2, int(3.5 * scale)), rng=rng)
    # Warm horizon rim highlight
    sketch_line(d, [p(-14, 212), p(-17, 178), p(-16, 90)], rim, width=2, rng=rng)
    canvas.alpha_composite(layer)


def render_sky_brush_lyrics(frame: Image.Image, f: int) -> None:
    """Render bold brush-ink typography across sky behind foreground fog/railing."""
    for cue in LYRICS:
        if cue.style != "sky_brush" or not (cue.start_f <= f <= cue.end_f):
            continue
        fade_in = clamp01((f - cue.start_f) / 10.0)
        fade_out = clamp01((cue.end_f - f) / 14.0)
        alpha = fade_in * fade_out
        txt_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        dt = ImageDraw.Draw(txt_layer)
        lines = cue.text.split("\n")
        for idx, line in enumerate(lines):
            y = 105 + idx * 68
            # Subtle charcoal ink shadow + pale chalk/amber brush ink
            dt.text((WIDTH // 2 + 3, y + 3), line, font=FONT_BRUSH, fill=(10, 10, 18, int(195 * alpha)), anchor="mm")
            dt.text((WIDTH // 2, y), line, font=FONT_BRUSH, fill=(242, 234, 224, int(235 * alpha)), anchor="mm")
        # Smoke dissolve scatter during last 14 frames of each chorus line
        if cue.end_f - f < 16:
            dissolve_t = (16 - (cue.end_f - f)) / 16.0
            rng = np.random.default_rng(6000 + f)
            for _ in range(int(75 * dissolve_t)):
                px = float(rng.uniform(280, 1000))
                py = float(rng.uniform(85, 210)) - dissolve_t * 45
                dt.ellipse((px - 5, py - 3, px + 5, py + 3), fill=(235, 228, 222, int(120 * (1 - dissolve_t))))
            txt_layer = txt_layer.filter(ImageFilter.GaussianBlur(dissolve_t * 4.5))
        frame.alpha_composite(txt_layer)


def render_scene5(f: int, assets: dict, bass: np.ndarray) -> Image.Image:
    """Scene 5 (879..1211): Foggy rooftop, sky brush lyrics, 8-drawing wind, impact frame at 893."""
    sky, city, roof = assets["s5"]
    fog_far, fog_near = assets["fog"]
    lf = f - 879

    # Beat-reactive subtle camera breath
    kick_push = max(0.0, float(bass[f]) - 0.55) * 6.0

    frame = sky.copy()
    frame.alpha_composite(city)

    # Sky brush typography behind the fog & silhouette
    render_sky_brush_lyrics(frame, f)

    # Far drifting fog plane (on ones)
    fx1 = int((lf * 5.0) % fog_far.width)
    f_band1 = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    w1 = min(WIDTH, fog_far.width - fx1)
    f_band1.paste(fog_far.crop((fx1, 0, fx1 + w1, fog_far.height)), (0, 190))
    if w1 < WIDTH:
        f_band1.paste(fog_far.crop((0, 0, WIDTH - w1, fog_far.height)), (w1, 190))
    frame.alpha_composite(f_band1)

    # Rooftop & railing
    frame.alpha_composite(roof)

    # Silhouette standing at rooftop edge (rapid 8-drawing loop on ones)
    draw_rooftop_wind_character(frame, WIDTH * 0.44, 535 + kick_push * 0.4, f, scale=1.18)

    # Near foreground fog rolling fast (on ones)
    fx2 = int((lf * 11.0) % fog_near.width)
    f_band2 = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    w2 = min(WIDTH, fog_near.width - fx2)
    f_band2.paste(fog_near.crop((fx2, 0, fx2 + w2, fog_near.height)), (0, 340))
    if w2 < WIDTH:
        f_band2.paste(fog_near.crop((0, 0, WIDTH - w2, fog_near.height)), (w2, 340))
    frame.alpha_composite(f_band2)
    frame.alpha_composite(assets["rain"][f % 24])

    # IMPACT FRAME: exact bass drop at frame 893 (37.21s) -> 1 single frame stark B&W ink!
    if f == 893:
        impact = Image.new("RGBA", (WIDTH, HEIGHT), (248, 248, 245, 255))
        di = ImageDraw.Draw(impact)
        # Stark black ink skyline & rooftop silhouette
        di.polygon([(0, 505), (WIDTH, 540), (WIDTH, HEIGHT), (0, HEIGHT)], fill=(10, 10, 12, 255))
        di.line([(0, 445), (WIDTH, 480)], fill=(10, 10, 12, 255), width=7)
        di.line([(0, 478), (WIDTH, 513)], fill=(10, 10, 12, 255), width=4)
        for rx in range(60, WIDTH, 145):
            ry_top = 445 + (rx / WIDTH) * 35
            di.line([(rx, ry_top), (rx, ry_top + 64)], fill=(10, 10, 12, 255), width=6)
        # Stark black figure silhouette & radial ink shocklines
        draw_rooftop_wind_character(impact, WIDTH * 0.44, 535, f, scale=1.22)
        for ang in range(0, 360, 10):
            rad = math.radians(ang)
            di.line(
                [
                    (WIDTH * 0.44 + math.cos(rad) * 125, 405 + math.sin(rad) * 125),
                    (WIDTH * 0.44 + math.cos(rad) * 860, 405 + math.sin(rad) * 860),
                ],
                fill=(10, 10, 12, 235),
                width=3 if ang % 20 == 0 else 1,
            )
        # Stark ink chorus typography
        for idx, line in enumerate(["Jiddan rang milde ne", "uddan hi aapan mil jaana"]):
            di.text((WIDTH // 2, 105 + idx * 68), line, font=FONT_BRUSH, fill=(10, 10, 12, 255), anchor="mm")
        return impact

    return frame


def render_scene6(f: int, assets: dict) -> Image.Image:
    """Scene 6 (1212..1371): Dawn transition, pull-back walk away, last raindrop, fade to black ink."""
    lf = f - 1212
    dur = TOTAL_FRAMES - 1212
    t = lf / max(1, dur - 1)
    _, city, roof = assets["s5"]
    fog_far, _ = assets["fog"]

    # Sky transitions smoothly from deep indigo -> pale violet -> muted dawn orange/amber
    dawn_t = clamp01(t / 0.72)
    top_col = lerp_rgb((12, 16, 44), (34, 28, 66), dawn_t)
    mid_col = lerp_rgb((46, 36, 82), (126, 86, 134), dawn_t)
    hor_col = lerp_rgb((68, 48, 92), (224, 134, 72), dawn_t)
    sky = make_vertical_gradient(WIDTH, HEIGHT, [(0.0, top_col), (0.52, mid_col), (0.82, hor_col), (1.0, (24, 20, 36))]).convert("RGBA")

    frame = sky
    frame.alpha_composite(city)
    render_sky_brush_lyrics(frame, f)

    # Clearing fog
    fog_alpha = int(255 * (1.0 - clamp01(t / 0.65)))
    if fog_alpha > 8:
        fx = int((lf * 4.5) % fog_far.width)
        w1 = min(WIDTH, fog_far.width - fx)
        band = Image.new("RGBA", (WIDTH, fog_far.height), (0, 0, 0, 0))
        band.paste(fog_far.crop((fx, 0, fx + w1, fog_far.height)), (0, 0))
        if w1 < WIDTH:
            band.paste(fog_far.crop((0, 0, WIDTH - w1, fog_far.height)), (w1, 0))
        a_ch = band.split()[3].point(lambda p: int(p * (fog_alpha / 255.0)))
        band.putalpha(a_ch)
        frame.paste(band, (0, 230), band)

    frame.alpha_composite(roof)

    # Rooftop exit door silhouette on right
    dr = ImageDraw.Draw(frame)
    dr.rectangle((1065, 365, 1165, 535), fill=(16, 16, 26, 255), outline=INK_BLACK, width=3)

    # Character turns away and walks on twos toward rooftop door (0..0.68), blending into shadow
    if t < 0.68:
        walk_t = clamp01(t / 0.65)
        char_x = lerp(WIDTH * 0.44, 1085, walk_t)
        char_y = lerp(535, 535, walk_t)
        char_scale = lerp(1.18, 0.76, walk_t)
        fade_into_shadow = 1.0 - clamp01((walk_t - 0.65) / 0.35)
        # Quantize character step on twos
        draw_rooftop_wind_character(frame, char_x, char_y, (f // 2) * 2, scale=char_scale, alpha_mul=fade_into_shadow)

    # Pull-back camera move (1.08x zoomed-in -> 1.00x full-bleed wide, zero border!)
    pull = clamp01(t / 0.7)
    zoom_in = 1.0 + (1.0 - pull) * 0.08
    if zoom_in > 1.001:
        cw, ch = int(WIDTH / zoom_in), int(HEIGHT / zoom_in)
        x0 = (WIDTH - cw) // 2
        y0 = (HEIGHT - ch) // 2
        frame = frame.crop((x0, y0, x0 + cw, y0 + ch)).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)

    # Hold on empty railing as last drop of rain falls off edge (f: 1320..1358)
    if f >= 1318:
        dt = ImageDraw.Draw(frame)
        drop_x = 562
        if f < 1336:
            # Drop swells on railing edge
            r = 2.0 + ((f - 1318) / 18.0) * 3.5
            dt.ellipse((drop_x - r, 463 - r, drop_x + r, 463 + r * 1.4), fill=(215, 232, 255, 230))
        elif f < 1358:
            # Drop detaches and falls with gravity
            fall_t = (f - 1336) / 22.0
            dy = 465 + (fall_t ** 2) * 255
            dt.ellipse((drop_x - 3, dy - 7, drop_x + 3, dy + 4), fill=(215, 232, 255, int(230 * (1 - fall_t * 0.4))))

    # Fade to black ink over final 16 frames
    if f >= TOTAL_FRAMES - 18:
        fade_blk = clamp01((f - (TOTAL_FRAMES - 18)) / 17.0)
        blk = Image.new("RGBA", (WIDTH, HEIGHT), (*INK_BLACK, int(255 * fade_blk)))
        frame.alpha_composite(blk)

    return frame


def render_chalk_lyrics(frame: Image.Image, f: int, dark_ink: bool = False) -> None:
    """Render soft hand-lettered chalk-style lyrics at bottom left."""
    for cue in LYRICS:
        if cue.style != "chalk" or not (cue.start_f <= f <= cue.end_f):
            continue
        fade_in = clamp01((f - cue.start_f) / 12.0)
        fade_out = clamp01((cue.end_f - f) / 12.0)
        alpha = fade_in * fade_out
        layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        if not dark_ink:
            d.rectangle((42, HEIGHT - 96, 860, HEIGHT - 34), fill=(10, 12, 24, int(95 * alpha)))
            layer = layer.filter(ImageFilter.GaussianBlur(10))
        d2 = ImageDraw.Draw(layer)
        if dark_ink:
            d2.text((64, HEIGHT - 84), cue.text, font=FONT_CHALK, fill=(22, 22, 28, int(245 * alpha)))
        else:
            d2.text((66, HEIGHT - 82), cue.text, font=FONT_CHALK, fill=(10, 10, 18, int(190 * alpha)))
            d2.text((64, HEIGHT - 84), cue.text, font=FONT_CHALK, fill=(*CHALK_WHITE, int(240 * alpha)))
        frame.alpha_composite(layer)


def main() -> None:
    t0 = time.time()
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    print("Analyzing audio RMS & bass envelope...")
    rms, bass = analyze_audio_energy()

    print("Painting multi-plane scene layers & 24-frame rain cels...")
    paper_grain = make_paper_grain(WIDTH, HEIGHT)
    assets = {
        "s1": build_scene1_layers(),
        "s2": build_scene2_pan_layers(),
        "s4": build_scene4_mirror_bg(),
        "s5": build_scene5_rooftop_layers(),
        "fog": (make_fog_band(1920, 340, 511, 58), make_fog_band(2400, 340, 512, 72)),
        "rain": make_rain_cels(24),
    }

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ff,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-i",
        AUDIO_PATH,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        OUTPUT_MP4,
    ]
    ffmpeg_log = r"c:\Users\rohit\Music\New folder\ffmpeg_encode.log"
    with open(ffmpeg_log, "w", encoding="utf-8") as err_f:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err_f)
        assert proc.stdin is not None

        preview_frames = {45, 300, 520, 710, 788, 893, 945, 1345}

        for f in range(TOTAL_FRAMES):
            if f < 216:
                frame = render_scene1(f, assets)
            elif f < 444:
                frame = render_scene2(f, assets)
            elif f < 660:
                frame = render_scene3(f, assets)
            elif f < 879:
                frame = render_scene4(f, assets, rms)
            elif f < 1212:
                frame = render_scene5(f, assets, bass)
            else:
                frame = render_scene6(f, assets)

            # Skip chalk overlay on stark impact frame 893
            is_charcoal_flash = (768 <= f < 879) and ((f - 768) % 18 < 6)
            if f != 893:
                render_chalk_lyrics(frame, f, dark_ink=is_charcoal_flash)

            # Apply cold-press watercolor paper grain (except stark B&W impact frame)
            rgb = frame.convert("RGB")
            if f != 893:
                arr = np.asarray(rgb, dtype=np.float32) * paper_grain
                out_bytes = np.clip(arr, 0, 255).astype(np.uint8).tobytes()
                if f in preview_frames:
                    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(
                        os.path.join(PREVIEW_DIR, f"frame_{f:04d}.png")
                    )
            else:
                out_bytes = rgb.tobytes()
                rgb.save(os.path.join(PREVIEW_DIR, f"frame_{f:04d}_impact.png"))

            proc.stdin.write(out_bytes)
            if f % 120 == 0 or f == TOTAL_FRAMES - 1:
                elapsed = time.time() - t0
                print(f"Rendered frame {f + 1}/{TOTAL_FRAMES} ({elapsed:.1f}s)", flush=True)

        proc.stdin.close()
        ret = proc.wait()
    if ret != 0:
        with open(ffmpeg_log, "r", encoding="utf-8", errors="replace") as err_f:
            stderr_data = err_f.read()
        raise RuntimeError(f"FFmpeg failed with exit code {ret}:\n{stderr_data}")
    print(f"Done! Saved MP4 to {OUTPUT_MP4} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
