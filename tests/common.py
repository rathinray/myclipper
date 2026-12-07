"""Shared helpers for the MyClipper tests (no network needed)."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import clipper  # noqa: E402

TMP = Path(tempfile.gettempdir()) / "myclipper-tests"
TMP.mkdir(exist_ok=True)

FILLER = ("today we talk about the plan and how it works for most people in the city. "
          "it takes a few steps and some patience to get it right every single time. ").split()


def make_video(path: Path, duration=90, loud=None, size="1280x720") -> Path:
    """testsrc2 picture plus a sine tone. `loud=(a, b)` makes that stretch 20x louder."""
    if path.exists():
        return path
    vol = f"volume='if(between(t,{loud[0]},{loud[1]}),1.0,0.05)':eval=frame" if loud else "volume=0.3"
    subprocess.run(["ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=25:duration={duration}",
                    "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={duration}",
                    "-af", vol, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


def make_words(duration, per_sec=2.0, extra=None):
    """Evenly spaced filler words; `extra` = {time: "word"} overrides the word nearest that time."""
    words, i, t = [], 0, 0.25
    while t < duration - 0.5:
        words.append({"w": FILLER[i % len(FILLER)], "s": round(t, 2), "e": round(t + 0.45, 2)})
        i += 1
        t += 1 / per_sec
    for at, w in (extra or {}).items():
        j = min(range(len(words)), key=lambda k: abs(words[k]["s"] - at))
        words[j]["w"] = w
    return words


def words_to_json3(words, path: Path) -> Path:
    """Write words as an auto-caption style json3 file: one event per ~4 s with per-word offsets."""
    events, group = [], []
    for w in words:
        if group and w["s"] - group[0]["s"] >= 4:
            events.append(group)
            group = []
        group.append(w)
    if group:
        events.append(group)
    out = {"events": []}
    for g in events:
        start = int(g[0]["s"] * 1000)
        out["events"].append({
            "tStartMs": start, "dDurationMs": int(g[-1]["e"] * 1000) - start,
            "segs": [{"utf8": (" " if k else "") + w["w"], "tOffsetMs": int(w["s"] * 1000) - start}
                     for k, w in enumerate(g)],
        })
        out["events"].append({"tStartMs": start, "dDurationMs": 10, "aAppend": 1, "segs": [{"utf8": "\n"}]})
    path.write_text(json.dumps(out), encoding="utf-8")
    return path


def stub_download(video: Path, caps: Path | None, title="Test video"):
    """Replacement for clipper.download that copies local files instead of using the network."""
    def fake(url, workdir, log=None, progress=None):
        workdir.mkdir(parents=True, exist_ok=True)
        v = workdir / "source.mp4"
        shutil.copy(video, v)
        c = None
        if caps:
            c = workdir / "source.en.json3"
            shutil.copy(caps, c)
        return v.resolve(), c.resolve() if c else None, title
    return fake


def probe(path: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_type,codec_name,width,height:format=duration",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def is_playable(path: Path) -> bool:
    """Valid mp4 with an H.264 1080x1920 stream that decodes all the way through."""
    info = probe(path)
    v = [s for s in info["streams"] if s["codec_type"] == "video"]
    if not v or v[0]["codec_name"] != "h264" or (v[0]["width"], v[0]["height"]) != (1080, 1920):
        return False
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
                       capture_output=True, text=True)
    return r.returncode == 0 and not r.stderr.strip() and float(info["format"]["duration"]) > 1


def frame(path: Path, t: float, vf: str | None = None) -> np.ndarray:
    """One RGB frame as a numpy array (height, width, 3)."""
    cmd = ["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(path)]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    info = probe(path)
    v = [s for s in info["streams"] if s["codec_type"] == "video"][0]
    if vf:
        w, h = 1080, 1920
    else:
        w, h = v["width"], v["height"]
    return np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
