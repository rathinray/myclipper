"""How a wide video is laid out in the 1080x1920 frame.

A layout is a small dict the page sends (all positions are fractions of the source frame, so the
same layout fits any source resolution):

    {"mode": "center", "x": 0.5}                    crop a 9:16 strip; x = where its centre sits
    {"mode": "fit"}                                  whole frame, blurred copy behind it
    {"mode": "facecam_top" | "facecam_bottom",
     "cam":  {"x": .., "y": .., "w": .., "h": ..},  the facecam region
     "main": {"x": .., "y": .., "w": .., "h": ..},  the main region (gameplay, slides, ...)
     "split": 0.35}                                  the facecam's share of the height
    {"mode": "follow"}                               a 9:16 strip that follows the speaker's face
    {"mode": "custom", "box": {x, y, w, h},          exactly that area, uncut, over a blurred copy;
     "pos": 0.75}                                    pos = where it sits, 0 top .. 1 bottom
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

OUT_W, OUT_H = 1080, 1920
MODES = ("center", "fit", "facecam_top", "facecam_bottom", "follow", "custom")
SHARPEN = "unsharp=5:5:0.5:5:5:0"
FOLLOW_FPS = 4          # face samples per second
FOLLOW_STEP = 0.1       # seconds between crop moves
CUSTOM_POS = 0.75       # a selected area sits low in the clip by default
MAX_PAN = 0.4           # fastest pan: 40% of the frame width per second


def _even(v: float) -> int:
    return max(2, int(round(v / 2)) * 2)


def _frac(v, lo=0.0, hi=1.0, default=0.5) -> float:
    try:
        return min(hi, max(lo, float(v)))
    except (TypeError, ValueError):
        return default


def _box(b, default) -> dict:
    """A region as fractions; repaired to stay inside the frame and at least 5% big."""
    b = b if isinstance(b, dict) else {}
    w = _frac(b.get("w"), 0.05, 1.0, default["w"])
    h = _frac(b.get("h"), 0.05, 1.0, default["h"])
    x = _frac(b.get("x"), 0.0, 1.0 - w, default["x"])
    y = _frac(b.get("y"), 0.0, 1.0 - h, default["y"])
    return {"x": x, "y": y, "w": w, "h": h}


def clean(layout) -> dict:
    """Validate a layout from the page; anything unknown falls back to a centred crop."""
    layout = layout if isinstance(layout, dict) else {}
    mode = layout.get("mode") if layout.get("mode") in MODES else "center"
    out = {"mode": mode}
    if mode == "center":
        out["x"] = _frac(layout.get("x"), 0.0, 1.0, 0.5)
    if mode == "custom":
        out["box"] = _box(layout.get("box"), {"x": 0.25, "y": 0.1, "w": 0.5, "h": 0.8})
        out["pos"] = _frac(layout.get("pos"), 0.0, 1.0, CUSTOM_POS)
    if mode.startswith("facecam"):
        out["cam"] = _box(layout.get("cam"), {"x": 0.70, "y": 0.0, "w": 0.30, "h": 0.30})
        out["main"] = _box(layout.get("main"), {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0})
        out["split"] = _frac(layout.get("split"), 0.2, 0.6, 0.35)
    return out


def _px(b: dict, w: int, h: int) -> tuple[int, int, int, int]:
    """Region fractions to an even-sized pixel crop (w, h, x, y)."""
    cw, ch = _even(b["w"] * w), _even(b["h"] * h)
    cw, ch = min(cw, w - w % 2), min(ch, h - h % 2)
    x = min(max(0, int(b["x"] * w)), w - cw)
    y = min(max(0, int(b["y"] * h)), h - ch)
    return cw, ch, x, y


def strip(w: int, h: int) -> tuple[int, int]:
    """Width and height of the tallest 9:16 strip that fits the source."""
    cw = min(w - w % 2, _even(h * 9 / 16))
    ch = min(h - h % 2, _even(cw * 16 / 9))
    return cw, ch


def filter_graph(layout: dict, w: int, h: int, ass_name: str, follow_cmds: str | None = None) -> str:
    """The -filter_complex graph from input 0's video to [v], captions burned in last."""
    layout = clean(layout)
    mode = layout["mode"]
    tail = f"{SHARPEN},setsar=1,ass={ass_name}[v]"
    scale = f"scale={OUT_W}:{OUT_H}:flags=lanczos"

    if mode in ("center", "follow"):
        cw, ch = strip(w, h)
        if mode == "center" or not follow_cmds:
            xc = layout.get("x", 0.5) * w
            x = int(min(max(0, xc - cw / 2), w - cw))
            return f"[0:v]crop={cw}:{ch}:{x}:{(h - ch) // 2},{scale},{tail}"
        x0 = (w - cw) // 2
        return f"[0:v]sendcmd=f={follow_cmds},crop={cw}:{ch}:{x0}:{(h - ch) // 2},{scale},{tail}"

    if mode == "custom":
        # exactly the selected area, whole, over a blurred copy of it; `pos` puts it from top (0) to bottom (1)
        cw, ch, x, y = _px(layout["box"], w, h)
        return (f"[0:v]crop={cw}:{ch}:{x}:{y},split=2[a][b];"
                f"[a]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,crop={OUT_W}:{OUT_H},"
                f"gblur=sigma=40,eq=brightness=-0.08[bg];"
                f"[b]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease:flags=lanczos[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)*{layout['pos']:.3f},{tail}")

    if mode == "fit":
        return (f"[0:v]split=2[a][b];"
                f"[a]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,crop={OUT_W}:{OUT_H},"
                f"gblur=sigma=40,eq=brightness=-0.08[bg];"
                f"[b]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease:flags=lanczos[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2,{tail}")

    top_h = _even(OUT_H * layout["split"])
    bot_h = OUT_H - top_h
    cam_h, main_h = (top_h, bot_h) if mode == "facecam_top" else (bot_h, top_h)

    def part(b, ph, label):
        cw, ch, x, y = _px(b, w, h)
        return (f"[{label}]crop={cw}:{ch}:{x}:{y},"
                f"scale={OUT_W}:{ph}:force_original_aspect_ratio=increase:flags=lanczos,crop={OUT_W}:{ph}[{label}o]")

    order = "[co][mo]" if mode == "facecam_top" else "[mo][co]"
    return (f"[0:v]split=2[c][m];{part(layout['cam'], cam_h, 'c')};{part(layout['main'], main_h, 'm')};"
            f"{order}vstack=inputs=2,{tail}")


# --------------------------------------------------------------------------- find the facecam

def find_facecam(image_path) -> dict | None:
    """Where the streamer's face is on a preview frame: {cx, cy, fw, fh} as fractions, or None.
    A facecam sits near an edge or corner, so faces closer to the frame's edges win over faces
    in the middle (which are usually people in the game or the video itself)."""
    import cv2

    img = cv2.imread(str(image_path))
    if img is None:
        return None
    h, w = img.shape[:2]
    gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    front, side = _detectors()
    min_side = max(20, h // 20)
    faces = list(front.detectMultiScale(gray, 1.08, 6, minSize=(min_side, min_side)))
    if not faces:
        faces = list(side.detectMultiScale(gray, 1.08, 6, minSize=(min_side, min_side)))
    if not faces:
        return None

    def edge_score(f):
        x, y, fw, fh = f
        cx, cy = (x + fw / 2) / w, (y + fh / 2) / h
        return min(cx, 1 - cx) + min(cy, 1 - cy)  # small near a corner

    x, y, fw, fh = min(faces, key=edge_score)
    return {"cx": float((x + fw / 2) / w), "cy": float((y + fh / 2) / h), "fw": float(fw / w), "fh": float(fh / h)}


# --------------------------------------------------------------------------- follow the speaker

def _detectors():
    import cv2

    base = cv2.data.haarcascades
    return (cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml"),
            cv2.CascadeClassifier(base + "haarcascade_profileface.xml"))


def face_centres(frames: list[np.ndarray]) -> list[float | None]:
    """Horizontal centre (fraction of the width) of the biggest face in each frame, or None."""
    import cv2

    front, side = _detectors()
    out = []
    for img in frames:
        gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        min_side = max(24, gray.shape[0] // 12)
        faces = list(front.detectMultiScale(gray, 1.1, 5, minSize=(min_side, min_side)))
        if not faces:
            faces = list(side.detectMultiScale(gray, 1.1, 5, minSize=(min_side, min_side)))
            flipped = side.detectMultiScale(cv2.flip(gray, 1), 1.1, 5, minSize=(min_side, min_side))
            faces += [(gray.shape[1] - x - fw, y, fw, fh) for (x, y, fw, fh) in flipped]
        if faces:
            x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            out.append((x + fw / 2) / gray.shape[1])
        else:
            out.append(None)
    return out


def sample_frames(src, start: float, end: float, w: int, h: int, user_agent: str = "",
                  width: int = 480) -> list[np.ndarray]:
    """Small BGR frames from [start, end] at FOLLOW_FPS, read with ffmpeg (local file or stream address)."""
    remote = isinstance(src, str) and src.startswith(("http://", "https://"))
    out_h = _even(width * h / w)
    cmd = ["ffmpeg", "-v", "error"]
    if remote and user_agent:
        cmd += ["-user_agent", user_agent]
    cmd += ["-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", src if remote else str(Path(src).resolve()),
            "-an", "-vf", f"fps={FOLLOW_FPS},scale={width}:{out_h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("could not read frames for speaker tracking: " + r.stderr.decode(errors="replace")[-300:])
    size = width * out_h * 3
    n = len(r.stdout) // size
    return list(np.frombuffer(r.stdout[: n * size], dtype=np.uint8).reshape(n, out_h, width, 3))


def smooth_track(centres: list[float | None], duration: float, crop_frac: float) -> list[tuple[float, float]]:
    """(time, centre) every FOLLOW_STEP seconds: gaps held, small moves ignored, pans eased."""
    if not centres or all(c is None for c in centres):
        return [(0.0, 0.5)]
    first = next(c for c in centres if c is not None)
    held, last = [], first
    for c in centres:
        last = c if c is not None else last
        held.append(last)
    # median over ~1.5 s kills single wrong detections
    k = max(1, int(FOLLOW_FPS * 1.5))
    med = [float(np.median(held[max(0, i - k // 2): i + k // 2 + 1])) for i in range(len(held))]
    # keep the strip still while the face stays inside its middle part (dead zone)
    zone = crop_frac * 0.18
    target, targets = med[0], []
    for c in med:
        if abs(c - target) > zone:
            target = c
        targets.append(target)
    # ease toward the target: a pan takes about a second, never a jump
    times = np.arange(0.0, max(duration, FOLLOW_STEP), FOLLOW_STEP)
    samples = np.interp(times, np.arange(len(targets)) / FOLLOW_FPS, targets)
    # eased, and never faster than MAX_PAN of the frame width a second, so a move reads as a pan, not a jump
    pos, out, alpha = samples[0], [], 1 - np.exp(-FOLLOW_STEP / 0.35)
    cap = MAX_PAN * FOLLOW_STEP
    for t, s in zip(times, samples):
        pos += float(np.clip((s - pos) * alpha, -cap, cap))
        out.append((round(float(t), 2), float(pos)))
    return out


def write_follow_cmds(track: list[tuple[float, float]], w: int, h: int, path: Path) -> Path:
    """sendcmd file that moves the crop's x along the track."""
    cw, _ = strip(w, h)
    lines, last = [], None
    for t, c in track:
        x = int(min(max(0, c * w - cw / 2), w - cw))
        if x != last:
            lines.append(f"{t:.2f} crop x {x};")
            last = x
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def follow_track(src, start: float, end: float, w: int, h: int, user_agent: str = "") -> list[tuple[float, float]]:
    frames = sample_frames(src, start, end, w, h, user_agent)
    return smooth_track(face_centres(frames), end - start, strip(w, h)[0] / w)
