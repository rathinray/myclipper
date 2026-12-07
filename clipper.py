"""MyClipper pipeline: video link -> transcript -> best moments -> vertical captioned clips.

No web code lives here. The main entry point is `process()`.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

import hinglish


def _prefer_ipv4() -> None:
    """Try IPv4 addresses before IPv6 for every connection this process makes (yt-dlp, AI calls).
    On networks where IPv6 to YouTube silently times out, Python otherwise waits on IPv6 for minutes,
    while curl and browsers quickly fall back. IPv6 is still used if IPv4 fails."""
    import socket

    if getattr(socket.getaddrinfo, "_ipv4_first", False):
        return
    original = socket.getaddrinfo

    def getaddrinfo(*args, **kwargs):
        return sorted(original(*args, **kwargs), key=lambda a: a[0] != socket.AF_INET)

    getaddrinfo._ipv4_first = True
    socket.getaddrinfo = getaddrinfo


_prefer_ipv4()

HERE = Path(__file__).resolve().parent
KEYWORDS_FILE = HERE / "keywords.txt"
TURNWORDS_FILE = HERE / "turnwords.txt"
ENV_FILE = HERE / ".env"

# OpenAI-compatible chat endpoints. Tests may point these somewhere else.
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "llama-3.3-70b-versatile"),
    # "-latest" names follow Google's current model, so they keep working when old versions are retired
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "gemini-flash-latest"),
}
# tried in order when a model is retired, overloaded or hangs ("-latest" names follow Google's current models)
FALLBACK_MODELS = {"gemini": ("gemini-flash-latest", "gemini-flash-lite-latest")}
_llm_model = ""  # LLM_MODEL from .env for the running job ("" = the default above)
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_DEFAULT_MODEL = "llama3.2:3b"

WINDOW_WORDS = 3500
SENTENCE_END = (".", "!", "?", "।", "…")  # includes Devanagari danda and ellipsis
PAUSE_GAP = 0.6
SOUND_TAG = re.compile(r"\[[^\]]*\]|\((?:\s*[^\s()]+){1,3}\s*\)")  # [Music], (Laughter), (Audience cheers)
PUNCT_STRIP ="\"'`.,!?;:()[]{}<>-—–।…“”‘’*"


def _noop(*_a, **_k):
    pass


def ends_sentence(word: str) -> bool:
    return word.rstrip("\"')]}”’»").endswith(SENTENCE_END)


# --------------------------------------------------------------------------- settings

def load_env(path: Path | str | None = None) -> dict:
    """Read KEY=VALUE lines from .env. A missing file just means an empty config."""
    path = Path(path) if path else ENV_FILE
    env: dict = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def ai_provider(env: dict) -> str | None:
    """Which AI provider to use, or None for the local scorer."""
    provider = (env.get("LLM_PROVIDER") or "").strip().lower()
    key = (env.get("LLM_API_KEY") or "").strip()
    if provider == "ollama":
        return "ollama"
    if not provider and key:  # provider left blank: guess from the key shape
        provider = "groq" if key.startswith("gsk_") else "gemini" if key.startswith("AIza") else ""
    if provider in PROVIDERS and key:
        return provider
    return None


def mode_label(env: dict) -> str:
    p = ai_provider(env)
    return f"AI: {p}" if p else "Local scoring"


# --------------------------------------------------------------------------- helpers

# --------------------------------------------------------------------------- stopping a job

class Cancelled(Exception):
    """The user pressed Stop."""


_cancel = None  # the running job's stop event (one job runs at a time)
_ai_off = False  # set after the AI rejects the key, so later steps do not call it again


def stop_requested() -> bool:
    return _cancel is not None and _cancel.is_set()


def check_stop() -> None:
    if stop_requested():
        raise Cancelled("Stopped")


def run_progress(cmd: list, cwd, total: float, on_progress=_noop) -> None:
    """Run ffmpeg, reporting progress (0..1 of `total` seconds of output) and stopping it on Stop."""
    import threading

    cmd = [cmd[0], "-progress", "pipe:1", "-nostats"] + cmd[1:]
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    err: list[str] = []
    reader = threading.Thread(target=lambda: err.append(proc.stderr.read()), daemon=True)
    reader.start()
    best = 0.0  # progress only ever moves forward (ffmpeg's counters can step back a little)
    try:
        for line in proc.stdout:
            if stop_requested():
                proc.kill()
                raise Cancelled("Stopped")
            key, _, val = line.strip().partition("=")
            if key == "out_time_us" and val.isdigit() and total > 0:
                frac = min(0.99, int(val) / 1e6 / total)
                if frac > best:
                    best = frac
                    on_progress(frac)
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        reader.join(timeout=5)
    check_stop()
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {''.join(err).strip()[-800:]}")
    on_progress(1.0)


def run(cmd: list, cwd=None) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr.strip()[-800:]}")
    return r


def probe_duration(video: Path) -> float:
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(video)])
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def fmt_time(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 60)}:{t % 60:04.1f}"


# --------------------------------------------------------------------------- 1. download

# Quality presets: source height (the crop to 9:16 needs a tall source to stay sharp), encoder settings.
QUALITY = {
    "standard": {"height": 720, "preset": "veryfast", "crf": 21, "label": "Standard (720p source)"},
    "high": {"height": 1080, "preset": "medium", "crf": 18, "label": "High (1080p source)"},
    "best": {"height": 2160, "preset": "medium", "crf": 17, "label": "Best (up to 4K source)"},
}
DEFAULT_QUALITY = "high"


def video_format(quality: str = DEFAULT_QUALITY) -> str:
    h = QUALITY.get(quality, QUALITY[DEFAULT_QUALITY])["height"]
    return f"bv*[height<={h}]+ba/b[height<={h}]/b"


VIDEO_FORMAT = video_format()
# Small audio-only track: plenty for loudness scoring and Whisper, a fraction of the video size.
AUDIO_FORMAT = "ba[abr<=96]/wa/ba"
MEDIA_EXT = (".mp4", ".mkv", ".webm", ".mov", ".m4a", ".opus", ".ogg", ".mp3", ".aac")
SECTION_PAD = 1.0  # seconds of video fetched on each side of a clip
SECTIONS_MIN_DURATION = 15 * 60  # shorter videos: one full download beats several partial ones


class StillLive(RuntimeError):
    """The link is a stream that has not ended yet."""


def _file_size(name) -> int:
    try:
        return Path(name).stat().st_size
    except (OSError, TypeError):
        return 0


def _ydl_base(workdir: Path, stem: str, fmt: str, progress=_noop, stage="Downloading", span=(0, 29),
              track=_noop, label="Download") -> dict:
    """yt-dlp options. `track(item)` receives one dict per progress update of each file
    (key, label, done/total bytes, speed, status) so the page can list every download."""
    def hook(d):
        check_stop()
        status = d.get("status")
        fname = str(d.get("filename") or d.get("tmpfilename") or stem)
        info = d.get("info_dict") or {}
        if ".json3" in fname:  # e.g. audio.hi-orig.json3
            what = f"Captions ({Path(fname).name.split('.json3')[0].split('.')[-1]})"
        elif info.get("ext") == "json3":
            what = "Captions"
        elif fmt.startswith("bv*") and info.get("vcodec") in (None, "none") and info.get("acodec") not in (None, "none"):
            what = f"{label}: audio track"
        elif fmt.startswith("bv*") and info.get("acodec") == "none":
            what = f"{label}: video track{' ' + str(info['height']) + 'p' if info.get('height') else ''}"
        else:
            what = label
        done = d.get("downloaded_bytes") or 0
        total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
        if status == "finished":
            done = total = d.get("total_bytes") or _file_size(fname) or done
        track({"key": f"{stem}|{what}", "label": what, "done": int(done), "total": int(total or 0),
               "speed": d.get("speed") or 0, "status": "done" if status == "finished" else
               "error" if status == "error" else "downloading"})
        if status == "downloading" and total and not what.startswith("Captions"):
            lo, hi = span
            progress(stage, min(hi, lo + int((hi - lo) * done / total)))

    return {
        "format": fmt,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "outtmpl": str(workdir / f"{stem}.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": [hook],
    }


def video_info(url: str) -> dict:
    """Metadata for one video (no download). Refuses streams that are still live."""
    import yt_dlp

    with yt_dlp.YoutubeDL({"noplaylist": True, "quiet": True, "no_warnings": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    if info.get("_type") == "playlist":
        entries = [e for e in info.get("entries") or [] if e]
        if not entries:
            raise RuntimeError("That link is a playlist; please paste a single video link")
        info = entries[0]
    if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
        raise StillLive("This stream is still live (or has not started). Paste the link again after it ends.")
    return info


def _src(info: dict, url: str = "") -> str:
    return info.get("webpage_url") or info.get("original_url") or url


def _fetch(info: dict, opts: dict, log=_noop) -> None:
    """Download the video described by `info` with `opts`, adding one caption track if available
    (captions failing is not fatal). Links are extracted fresh each time: reusing the stored format
    URLs makes YouTube answer 403 for audio-only and partial downloads."""
    import yt_dlp

    src = _src(info)
    # Ask for one caption track only: requesting several often trips YouTube's rate limit.
    track = pick_caption_track(info)
    try:
        if not track:
            log("No en/hi/bn captions on this video")
            raise LookupError
        lang, auto = track
        log(f"Downloading {opts['_what']} with {'automatic' if auto else 'manual'} '{lang}' captions")
        with_caps = {**opts, "writesubtitles": not auto, "writeautomaticsub": auto,
                     "subtitleslangs": [lang], "subtitlesformat": "json3"}
        with yt_dlp.YoutubeDL({k: v for k, v in with_caps.items() if k != "_what"}) as ydl:
            ydl.extract_info(src, download=True)
    except Exception as e:
        if not isinstance(e, LookupError):
            log(f"Caption download failed ({str(e)[:150]}); retrying without captions")
        with yt_dlp.YoutubeDL({k: v for k, v in opts.items() if k != "_what"}) as ydl:
            ydl.extract_info(src, download=True)


def _found(workdir: Path, stem: str) -> tuple[Path | None, Path | None]:
    media = [p for p in workdir.glob(f"{stem}.*") if p.suffix.lower() in MEDIA_EXT]
    caps = next(iter(sorted(workdir.glob(f"{stem}.*.json3"))), None)
    best = next((p for p in media if p.suffix == ".mp4"), media[0] if media else None)
    return (best.resolve() if best else None), (caps.resolve() if caps else None)


def download(url: str, workdir: Path, log=_noop, progress=_noop, info: dict | None = None,
             track=_noop, quality: str = DEFAULT_QUALITY) -> tuple[Path, Path | None, str]:
    """Download the whole video (at the quality's height) plus YouTube json3 captions if available."""
    workdir.mkdir(parents=True, exist_ok=True)
    info = info or video_info(url)
    _fetch(info, {**_ydl_base(workdir, "source", video_format(quality), progress, track=track, label="Full video"),
                  "_what": "full video"}, log)
    video, caps = _found(workdir, "source")
    if not video:
        raise RuntimeError("Download finished but no video file was found")
    return video, caps, info.get("title") or "Video"


_full_download = download  # lets process() notice when tests swap in a stub


def has_audio_only(info: dict) -> bool:
    return any(f.get("vcodec") in (None, "none") and f.get("acodec") not in (None, "none")
               for f in info.get("formats") or [])


def download_audio(info: dict, workdir: Path, log=_noop, progress=_noop, track=_noop) -> tuple[Path, Path | None]:
    """Audio-only track plus captions: enough to find the moments without the video."""
    workdir.mkdir(parents=True, exist_ok=True)
    _fetch(info, {**_ydl_base(workdir, "audio", AUDIO_FORMAT, progress, track=track, label="Audio only"),
                  "_what": "audio only"}, log)
    audio, caps = _found(workdir, "audio")
    if not audio:
        raise RuntimeError("Audio download finished but no file was found")
    return audio, caps


def download_section(info: dict, start: float, end: float, workdir: Path, stem: str,
                     progress=_noop, span=(65, 99), track=_noop, label="Clip video",
                     quality: str = DEFAULT_QUALITY) -> Path:
    """Only [start, end] of the video, cut exactly (re-encoded at the cut, so timing is precise)."""
    import threading

    import yt_dlp
    from yt_dlp.utils import download_range_func

    workdir.mkdir(parents=True, exist_ok=True)
    key = f"{stem}|{label}"
    # FFmpeg does partial downloads and reports only when finished, so watch the file grow instead.
    stop = threading.Event()

    def watch():
        last, last_t = 0, time.time()
        while not stop.wait(1.0):
            size = sum(_file_size(p) for p in workdir.glob(f"{stem}.*"))
            now = time.time()
            track({"key": key, "label": label, "done": size, "total": 0,
                   "speed": max(0.0, (size - last) / max(now - last_t, 1e-3)), "status": "downloading"})
            last, last_t = size, now

    opts = {**_ydl_base(workdir, stem, video_format(quality), progress, "Fetching clip video", span),
            "download_ranges": download_range_func(None, [(start, end)]),
            "force_keyframes_at_cuts": True,
            # the exact cut is re-encoded; keep that intermediate near-lossless so only the render costs quality
            "external_downloader_args": {"ffmpeg_o": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "10"]}}
    track({"key": key, "label": label, "done": 0, "total": 0, "speed": 0, "status": "downloading"})
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.extract_info(_src(info), download=True)
    except Exception:
        stop.set()
        track({"key": key, "label": label, "done": sum(_file_size(p) for p in workdir.glob(f"{stem}.*")),
               "total": 0, "speed": 0, "status": "error"})
        raise
    finally:
        stop.set()
        watcher.join(timeout=2)
    video, _ = _found(workdir, stem)
    if video:
        size = _file_size(video)
        track({"key": key, "label": label, "done": size, "total": size, "speed": 0, "status": "done"})
    if not video:
        raise RuntimeError("Clip section download produced no file")
    got = probe_duration(video)
    if got < 0.9 * (end - start):
        raise RuntimeError(f"Clip section too short ({got:.1f}s of {end - start:.1f}s)")
    return video


def stream_urls(info: dict, quality: str = DEFAULT_QUALITY) -> dict:
    """Fresh direct addresses of the video and audio streams, so ffmpeg can read just the clip's
    seconds from the source (one encode, no intermediate file). Extracted fresh: stored ones expire."""
    import yt_dlp

    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True,
                           "format": video_format(quality)}) as ydl:
        fresh = ydl.extract_info(_src(info), download=False)
    parts = fresh.get("requested_formats") or [fresh]
    video = next((f for f in parts if f.get("vcodec") not in (None, "none")), None)
    audio = next((f for f in parts if f.get("acodec") not in (None, "none") and f is not video), None)
    if not video or not video.get("url"):
        raise RuntimeError("No direct video stream")
    headers = video.get("http_headers") or {}
    return {"video": video["url"], "audio": audio["url"] if audio else None, "height": video.get("height"),
            "size": (video["width"], video["height"]) if video.get("width") and video.get("height") else None,
            "vcodec": video.get("vcodec"), "user_agent": headers.get("User-Agent", "")}


CAPTION_LANGS = ("en", "hi", "bn")


def pick_caption_track(info: dict) -> tuple[str, bool] | None:
    """Best json3 caption track: manual en/hi/bn first, then the original-language auto track."""
    def ok(tracks):
        return any(t.get("ext") == "json3" for t in tracks or [])

    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    for lang in CAPTION_LANGS:
        for key in manual:
            if (key == lang or key.startswith(lang + "-")) and ok(manual[key]):
                return key, False
    for lang in CAPTION_LANGS:  # auto captions in the spoken language beat machine translations
        if ok(auto.get(f"{lang}-orig")):
            return f"{lang}-orig", True
    for lang in CAPTION_LANGS:
        if ok(auto.get(lang)):
            return lang, True
    return None


# --------------------------------------------------------------------------- 2. transcript

def parse_json3(path: Path | str) -> list[dict]:
    """YouTube json3 captions -> [{w, s, e}] words in seconds."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    words: list[dict] = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs or "tStartMs" not in ev:
            continue
        ev_start = ev["tStartMs"] / 1000
        ev_end = ev_start + ev.get("dDurationMs", 0) / 1000
        pieces = [(ev_start + s.get("tOffsetMs", 0) / 1000,
                   SOUND_TAG.sub(" ", (s.get("utf8") or "").replace("\n", " "))) for s in segs]
        for i, (p_start, text) in enumerate(pieces):
            tokens = text.split()
            if not tokens:
                continue
            p_end = pieces[i + 1][0] if i + 1 < len(pieces) else ev_end
            p_end = max(p_end, p_start + 0.2 * len(tokens))
            step = (p_end - p_start) / len(tokens)  # spread a whole line evenly over its span
            for j, tok in enumerate(tokens):
                words.append({"w": tok, "s": round(p_start + j * step, 3), "e": 0.0})
    words.sort(key=lambda w: w["s"])
    for i, w in enumerate(words):
        nxt = words[i + 1]["s"] if i + 1 < len(words) else w["s"] + 1.0
        w["e"] = round(min(max(nxt, w["s"] + 0.05), w["s"] + 1.0), 3)
    return words


def whisper_words(video: Path, model_name: str, duration: float, log=_noop, progress=_noop,
                  language: str | None = None) -> list[dict]:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from faster_whisper import WhisperModel

    log(f"Transcribing locally with Whisper '{model_name}' (first run downloads the model)")
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    # Decode with ffmpeg ourselves (16 kHz mono float) instead of relying on PyAV inside faster-whisper.
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    segments, _info = model.transcribe(audio, word_timestamps=True, vad_filter=True, language=language)
    words = []
    for seg in segments:
        check_stop()
        for w in seg.words or []:
            if w.word.strip():
                words.append({"w": w.word.strip(), "s": round(float(w.start), 3), "e": round(float(w.end), 3)})
        if duration:
            progress("Transcribing", 30 + int(25 * min(1.0, seg.end / duration)))
    return words


# --------------------------------------------------------------------------- 2b. subtitle language

SUB_LANGS = ("auto", "en", "hi", "hinglish")  # hinglish: Hindi words written in Roman letters
LANG_NAMES = {"en": "English", "hi": "Hindi"}


def spoken_language(info: dict | None) -> str | None:
    """The language people speak in the video, from YouTube's own hints."""
    if not info:
        return None
    for key in (info.get("automatic_captions") or {}):
        if key.endswith("-orig"):
            return key[:-5].split("-")[0]
    lang = info.get("language")
    return lang.split("-")[0] if lang else None


def caption_lang(path) -> str | None:
    """'audio.hi-orig.json3' -> 'hi'."""
    if not path:
        return None
    m = re.search(r"\.([a-zA-Z]{2,3})(?:-[\w-]+)?\.json3$", Path(path).name)
    return m.group(1).lower() if m else None


def fetch_captions(info: dict, lang: str, auto: bool, workdir: Path, log=_noop) -> Path | None:
    """Download one caption track only (no media)."""
    import yt_dlp

    workdir.mkdir(parents=True, exist_ok=True)
    opts = {"skip_download": True, "writesubtitles": not auto, "writeautomaticsub": auto,
            "subtitleslangs": [lang], "subtitlesformat": "json3", "quiet": True, "no_warnings": True,
            "noprogress": True, "noplaylist": True, "outtmpl": str(workdir / "subs.%(ext)s")}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.extract_info(_src(info), download=True)
    except Exception as e:
        log(f"Could not fetch {lang} captions ({str(e)[:120]})")
        return None
    found = sorted(workdir.glob("subs.*.json3"))
    return found[0] if found else None


def subtitle_source(info: dict | None, target: str | None, have: str | None, can_translate: bool) -> tuple:
    """How to get subtitles in `target`. Returns one of:
    ("same",)                   the transcript already is in that language
    ("captions", lang, auto)    a caption track of that language
    ("ai",)                     translate the clips' lines with the AI key
    ("none",)                   not available; keep the transcript's language"""
    if not target or target == have:
        return ("same",)
    if not info:
        return ("ai",) if can_translate else ("none",)
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}

    def has(d, key):
        return any(t.get("ext") == "json3" for t in d.get(key) or [])

    for key in manual:
        if (key == target or key.startswith(target + "-")) and has(manual, key):
            return ("captions", key, False)
    if has(auto, f"{target}-orig"):
        return ("captions", f"{target}-orig", True)
    if spoken_language(info) == target and has(auto, target):
        return ("captions", target, True)
    if can_translate:
        return ("ai",)
    if has(auto, target):  # YouTube's machine translation: free, rougher
        return ("captions", target, True)
    return ("none",)


def subtitle_lines(words: list[dict], max_words: int = 12, max_secs: float = 4.0) -> list[dict]:
    """Group words into short lines (sentence ends, pauses, or length) for translation."""
    lines, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if (nxt is None or ends_sentence(w["w"]) or len(cur) >= max_words
                or cur[-1]["e"] - cur[0]["s"] >= max_secs or nxt["s"] - w["e"] > PAUSE_GAP):
            lines.append({"s": cur[0]["s"], "e": cur[-1]["e"], "text": " ".join(x["w"] for x in cur)})
            cur = []
    return lines


def translate_lines(texts: list[str], target: str, env: dict, log=_noop) -> list[str] | None:
    """Translate caption lines with the configured AI, keeping one output line per input line."""
    provider = ai_provider(env)
    if not provider or _ai_off or not texts:
        return None
    lang = LANG_NAMES.get(target, target)
    script = " Write it in Devanagari script (not Roman letters)." if target == "hi" else ""
    numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))
    prompt = (f"Translate these {len(texts)} subtitle lines into natural spoken {lang}.{script} "
              f"Keep each line short and keep the meaning; keep names as they are. Reply with JSON only: "
              f'{{"lines": ["...", ...]}} with exactly {len(texts)} strings in the same order.\n\n{numbered}')
    try:
        if provider == "ollama":
            reply = call_ollama(env.get("OLLAMA_MODEL") or OLLAMA_DEFAULT_MODEL, prompt)
        else:
            reply = call_chat(provider, env["LLM_API_KEY"].strip(), prompt, log)
        data = parse_json_reply(reply)
        out = [str(x).strip() for x in data.get("lines", [])]
    except Exception as e:
        log(f"Translation failed ({str(e)[:120]})")
        return None
    if len(out) != len(texts):
        log(f"Translation returned {len(out)} lines for {len(texts)}; not used")
        return None
    return out


def translate_clip_words(words: list[dict], start: float, end: float, target: str, env: dict,
                         log=_noop) -> list[dict] | None:
    """The clip's words in `target`: each line translated, its words spread over the line's time."""
    inside = [w for w in words if start <= w["s"] < end]
    lines = subtitle_lines(inside)
    done = translate_lines([ln["text"] for ln in lines], target, env, log)
    if done is None:
        return None
    out = []
    for ln, text in zip(lines, done):
        toks = text.split()
        if not toks:
            continue
        step = max(0.05, (ln["e"] - ln["s"]) / len(toks))
        for j, tok in enumerate(toks):
            s = ln["s"] + j * step
            out.append({"w": tok, "s": round(s, 3), "e": round(min(ln["e"], s + step), 3)})
    return out


# --------------------------------------------------------------------------- 3a. AI moment picking

def transcript_lines(words: list[dict], every: float = 8.0) -> str:
    lines, cur, start = [], [], None
    for w in words:
        if start is None:
            start = w["s"]
        if w["s"] - start >= every and cur:
            lines.append(f"[{int(start)}] {' '.join(cur)}")
            cur, start = [], w["s"]
        cur.append(w["w"])
    if cur:
        lines.append(f"[{int(start)}] {' '.join(cur)}")
    return "\n".join(lines)


def build_prompt(title: str, lines: str, n: int, min_len: int, max_len: int) -> str:
    mid = (min_len + max_len) // 2
    return (
        f'Below is part of the transcript of a video titled "{title}". Each line starts with '
        f"[seconds from the start of the video]. It may be automatic captions: no punctuation, "
        f"mistakes, and Hindi or Hinglish mixed with English. That is fine.\n\n"
        f"Pick the {n} best moments for standalone vertical short clips: funny, surprising, emotional, "
        f"a reaction, a fight or argument, a twist, or a useful tip. Each one must make sense on its own "
        f"and be {min_len} to {max_len} seconds long. Use the [seconds] numbers for start and end. "
        f"Always return {n} moments: if none is perfect, return the best you can find.\n\n"
        f"For each moment write a short catchy title and a hook: one punchy line (at most 12 words) "
        f"that makes people stop scrolling. If the transcript is Hindi, write title and hook in Hinglish "
        f"(Hindi in Roman letters, like 'bhai ye kya ho gaya'). Score 1-100 for how likely it is to go viral.\n\n"
        "Reply with one JSON object only, like this example (numbers are just an example):\n"
        f'{{"clips": [{{"start": 125, "end": {125 + mid}, "title": "He lost the car again", '
        f'"hook": "Bhai ye kya ho gaya", "score": 82}}]}}\n\n'
        f"Transcript:\n{lines}"
    )


def parse_json_reply(text: str) -> dict:
    """The first JSON object in a model's reply, ignoring code fences and any text around it."""
    text = (text or "").strip()
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(text, i)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        i = text.find("{", i + 1)
    raise ValueError("no JSON object in the reply")


def _http_json(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _error_text(e: urllib.error.HTTPError) -> str:
    """The provider's own error message (e.g. 'model ... is no longer available'), short."""
    try:
        data = json.loads(e.read().decode("utf-8", "replace"))
        data = data[0] if isinstance(data, list) and data else data
        msg = (data.get("error") or {}).get("message") or ""
    except Exception:
        msg = ""
    return re.sub(r"\s+", " ", msg).strip()[:160]


def call_chat(provider: str, key: str, prompt: str, log=_noop, retries: int = 4) -> str:
    """One chat call. Rate limits (429) wait and retry. A busy or hanging model (5xx, timeout) is tried
    twice, then the next model in FALLBACK_MODELS; a retired model (404) goes straight to the next one.
    The model that works is kept for the rest of the job."""
    global _ai_off, _llm_model
    url, default = PROVIDERS[provider]
    first = _llm_model or default
    chain = [first] + [m for m in FALLBACK_MODELS.get(provider, ()) if m != first]
    body = {
        "model": first,
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "You choose the best moments of long videos for short clips. Reply with JSON only."},
            {"role": "user", "content": prompt},
        ],
    }
    last = ""
    for i, model in enumerate(chain):
        body["model"] = model
        if i:
            log(f"AI model '{chain[i - 1]}' failed ({last}); trying '{model}'")
        limited = busy = 0
        while True:
            try:
                data = _http_json(url, body, {"Authorization": f"Bearer {key}"}, timeout=120)
                if model != first:
                    _llm_model = model  # stay on the model that works for the rest of this job
                return data["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                why = _error_text(e)
                if e.code == 429 and limited < retries:
                    wait = 5 * 2 ** limited
                    try:
                        wait = max(wait, min(60, float(e.headers.get("Retry-After") or 0)))
                    except ValueError:
                        pass
                    limited += 1
                    log(f"AI rate limited, waiting {wait:.0f} s")
                    time.sleep(wait)
                    continue
                if e.code in (500, 502, 503) and busy < 1:
                    busy += 1
                    log(f"AI busy (HTTP {e.code}), waiting 5 s")
                    time.sleep(5)
                    continue
                if e.code in (401, 403):
                    _ai_off = True  # a wrong key stays wrong: no more AI calls in this job
                    raise RuntimeError(f"HTTP {e.code}") from None
                last = f"HTTP {e.code}" + (f": {why}" if why else "")
                if e.code == 429:
                    raise RuntimeError("rate limited too many times") from None
                break  # 404 (model retired) or still busy: next model
            except (TimeoutError, urllib.error.URLError) as e:
                if isinstance(e, urllib.error.URLError) and not isinstance(getattr(e, "reason", None), TimeoutError):
                    raise  # no network / host unreachable: another model will not help
                last = "no answer in 120 s"
                break
    if last.startswith("HTTP 404"):
        _ai_off = True  # no usable model for this key
    raise RuntimeError(last or "AI failed")


def ollama_up(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=timeout):
            return True
    except Exception:
        return False


def call_ollama(model: str, prompt: str) -> str:
    data = _http_json(f"{OLLAMA_URL}/api/generate",
                      {"model": model, "prompt": prompt, "stream": False, "format": "json",
                       "options": {"temperature": 0.3}}, {}, timeout=600)
    return data.get("response", "")


def parse_time(v) -> float:
    """Accept 83, 83.5, "83", "1:23" or "0:01:23"."""
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if ":" in s:
        total = 0.0
        for part in s.split(":"):
            total = total * 60 + float(part)
        return total
    return float(s)


def parse_clips_json(text: str) -> list[dict]:
    text = (text or "").strip()
    try:
        data = parse_json_reply(text)
    except ValueError:
        data = json.loads(text[text.index("["): text.rindex("]") + 1]) if "[" in text else {}
    clips = data.get("clips", []) if isinstance(data, dict) else data
    return [c for c in clips if isinstance(c, dict)]


def ai_candidates(words, title, provider, env, count, min_len, max_len, log=_noop) -> list[dict] | None:
    """Ask the AI for moments window by window. Returns None if every call failed."""
    if provider == "ollama" and not ollama_up():
        log("Ollama is not running")
        return None
    windows = [words[i:i + WINDOW_WORDS] for i in range(0, len(words), WINDOW_WORDS)]
    out, ok = [], 0
    for n, chunk in enumerate(windows, 1):
        prompt = build_prompt(title, transcript_lines(chunk), count, min_len, max_len)
        try:
            if provider == "ollama":
                reply = call_ollama(env.get("OLLAMA_MODEL") or OLLAMA_DEFAULT_MODEL, prompt)
            else:
                reply = call_chat(provider, env["LLM_API_KEY"].strip(), prompt, log)
            found = parse_clips_json(reply)
            ok += 1
            out.extend(found)
            log(f"AI window {n}/{len(windows)}: {len(found)} suggestions")
        except Exception as e:  # one bad window must not sink the job
            log(f"AI window {n}/{len(windows)} failed: {str(e)[:200]}")
            if _ai_off:  # wrong key or no such model: the other windows would fail the same way
                break
    return out if ok else None


# --------------------------------------------------------------------------- 3b. boundaries + validation

def boundaries(words: list[dict], sentences_only: bool = False) -> tuple[list[float], list[float]]:
    """Times where a sentence (or, unless sentences_only, a pause) starts / ends."""
    if not words:
        return [], []
    starts, ends = [words[0]["s"]], []
    for prev, cur in zip(words, words[1:]):
        if ends_sentence(prev["w"]) or (not sentences_only and cur["s"] - prev["e"] > PAUSE_GAP):
            ends.append(prev["e"])
            starts.append(cur["s"])
    ends.append(words[-1]["e"])
    return starts, ends


def _nearest(t: float, options: list[float], within: float) -> float | None:
    if not options:
        return None
    best = min(options, key=lambda o: abs(o - t))
    return best if abs(best - t) <= within else None


def _snap(t: float, sentence: list[float], pause: list[float], within: float = 5.0) -> float:
    """Nearest sentence boundary if one is close, else nearest pause, else leave as is."""
    for options in (sentence, pause):
        found = _nearest(t, options, within)
        if found is not None:
            return found
    return t


def choose(cands: list[dict], duration: float, count: int, min_len: float, max_len: float,
           words: list[dict] | None = None) -> list[dict]:
    """Clamp, snap to sentence boundaries, enforce lengths, drop overlaps, keep the best `count`."""
    sent_starts, sent_ends = boundaries(words or [], sentences_only=True)
    starts, ends = boundaries(words or [])
    clean = []
    for c in cands:
        try:
            s, e = parse_time(c.get("start")), parse_time(c.get("end"))
            score = float(c.get("score") or 0)
        except (TypeError, ValueError):
            continue
        s = _snap(s, sent_starts, starts)
        e = _snap(e, sent_ends, ends)
        s, e = max(0.0, s), min(duration, e)
        if e - s > max_len:  # cut at the last sentence (else pause) end that still fits, else hard cut
            for options in (sent_ends, ends, [s + max_len]):
                fits = [x for x in options if s + 0.8 * min_len <= x <= s + max_len]
                if fits:
                    e = fits[-1]
                    break
        if e - s < 0.8 * min_len:
            continue
        # round outwards so the first and last words stay inside the clip
        clean.append({"start": math.floor(s * 100) / 100, "end": math.ceil(e * 100) / 100, "score": score,
                      "title": str(c.get("title") or "").strip()[:120],
                      "hook": str(c.get("hook") or "").strip()[:300],
                      "kind": c.get("kind") or "", "cues": list(c.get("cues") or [])})
    clean.sort(key=lambda c: -c["score"])
    return sorted(_pick_varied(clean[:max(60, 8 * count)], count, words or []), key=lambda c: c["start"])


# Variety rules: after the best moment, the next ones should not say the same thing, be the same kind
# of moment, or sit right next to it. The penalties are small (local scores run 0..1), so a clearly
# better moment still wins; AI scores (0..100) are effectively unaffected.
SIMILAR_PENALTY = 0.20   # times the word overlap (0..1) with the most similar clip already picked
SAME_KIND_PENALTY = 0.06  # "action" vs "talk", from the local scorer
NEARBY_PENALTY = 0.05     # within NEARBY_SECS of a picked clip
NEARBY_SECS = 120


def _clip_tokens(words: list[dict], s: float, e: float) -> set:
    return {t for t in (w["w"].lower().strip(PUNCT_STRIP) for w in words if s <= w["s"] < e) if len(t) >= 3}


def _pick_varied(ranked: list[dict], count: int, words: list[dict]) -> list[dict]:
    """Greedy: each round take the non-overlapping candidate with the best score minus variety penalties."""
    tokens: dict[int, set] = {}

    def toks(i: int) -> set:
        if i not in tokens:
            tokens[i] = _clip_tokens(words, ranked[i]["start"], ranked[i]["end"]) if words else set()
        return tokens[i]

    picked: list[int] = []
    while len(picked) < count:
        best, best_merit = None, None
        for i, c in enumerate(ranked):
            if i in picked or any(not (c["end"] <= ranked[j]["start"] or c["start"] >= ranked[j]["end"])
                                  for j in picked):
                continue
            merit = c["score"]
            if picked:
                mine = toks(i)
                if mine:
                    merit -= SIMILAR_PENALTY * max(len(mine & toks(j)) / len(mine | toks(j)) if toks(j) else 0.0
                                                   for j in picked)
                if c["kind"] and any(ranked[j]["kind"] == c["kind"] for j in picked):
                    merit -= SAME_KIND_PENALTY
                if any(min(abs(c["start"] - ranked[j]["end"]), abs(ranked[j]["start"] - c["end"])) < NEARBY_SECS
                       for j in picked):
                    merit -= NEARBY_PENALTY
            if best_merit is None or merit > best_merit:
                best, best_merit = i, merit
        if best is None:
            break
        picked.append(best)
    return [ranked[i] for i in picked]


# --------------------------------------------------------------------------- 3c. local scorer

def load_keywords(path: Path = KEYWORDS_FILE) -> list[list[str]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip().lower()
        if line and not line.startswith("#"):
            out.append([t.strip(PUNCT_STRIP) for t in line.split() if t.strip(PUNCT_STRIP)])
    return [k for k in out if k]


def load_turnwords(path: Path = TURNWORDS_FILE) -> tuple[list[list[str]], list[list[str]]]:
    """(turn words, filler phrases) from turnwords.txt; filler lines start with '-'."""
    turn, filler = [], []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip().lower()
            if not line or line.startswith("#"):
                continue
            target = filler if line.startswith("-") else turn
            toks = [t.strip(PUNCT_STRIP) for t in line.lstrip("-").split() if t.strip(PUNCT_STRIP)]
            if toks:
                target.append(toks)
    return turn, filler


def _phrase_hits(words: list[dict], toks: list[str], phrases: list[list[str]], n: int) -> np.ndarray:
    """Per second: how many of `phrases` start there."""
    out = np.zeros(n)
    first: dict[str, list[list[str]]] = {}
    for ph in phrases:
        first.setdefault(ph[0], []).append(ph)
    for i, t in enumerate(toks):
        for ph in first.get(t, ()):
            if toks[i:i + len(ph)] == ph:
                out[min(n - 1, int(words[i]["s"]))] += 1
    return out


MOTION_FPS = 2            # frames looked at per second
MOTION_W, MOTION_H = 64, 36
CUT_MIN = 20.0            # a hard cut changes the average pixel by at least this much (0..255)
CUT_HIST = 0.5            # ... and the brightness mix by at least this much (0..2)
# the smallest plain-file H.264 video-only stream (about 40 MB an hour at 144p); HLS playlists are slower and bigger
MOTION_FORMAT = ("wv[height>=144][protocol=https][vcodec^=avc1]/wv[height>=144][protocol=https]"
                 "/wv[height>=144]/wv")


def motion_per_second(src, duration: float = 0.0, on_progress=_noop) -> tuple[np.ndarray, np.ndarray]:
    """(motion, cuts) per second, from tiny grey frames taken MOTION_FPS times a second.
    motion: average pixel change between neighbouring frames, leaving cuts out.
    cuts: hard scene cuts, where the picture and its brightness mix both change at once."""
    size = MOTION_W * MOTION_H
    cmd = ["ffmpeg", "-v", "error", "-i", str(src), "-an", "-sn",
           "-vf", f"fps={MOTION_FPS},scale={MOTION_W}:{MOTION_H},format=gray", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    diffs, hists, prev, prev_h, frames = [], [], None, None, 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if stop_requested():
                proc.kill()
                raise Cancelled("Stopped")
            if len(buf) < size:
                break
            cur = np.frombuffer(buf, dtype=np.uint8).astype(np.int16)
            hist = np.bincount(cur >> 4, minlength=16) / size  # brightness mix in 16 steps
            if prev is not None:
                diffs.append(float(np.mean(np.abs(cur - prev))))
                hists.append(float(np.abs(hist - prev_h).sum()))  # 0 = same mix, 2 = nothing shared
            prev, prev_h = cur, hist
            frames += 1
            if duration and frames % (60 * MOTION_FPS) == 0:
                on_progress(min(1.0, frames / MOTION_FPS / duration))
    finally:
        proc.stdout.close()
        proc.wait()
    n = max(1, math.ceil(frames / MOTION_FPS))
    motion, cuts, seen = np.zeros(n), np.zeros(n), np.zeros(n)
    d, hd = np.array(diffs), np.array(hists)
    if d.size:
        for i, x in enumerate(d):
            sec = min(n - 1, (i + 1) // MOTION_FPS)
            # a cut: the pixels change a lot AND the brightness mix changes a lot at the same moment
            # (a fast pan or a moving player changes pixels too, but keeps roughly the same mix),
            # and the mix change stands out from the frames on either side
            before = hd[i - 1] if i > 0 else 0.0
            after = hd[i + 1] if i + 1 < hd.size else 0.0
            if x >= CUT_MIN and hd[i] >= CUT_HIST and hd[i] > 2 * max(before, after):
                cuts[sec] += 1
            else:
                motion[sec] += x
                seen[sec] += 1
        motion = motion / np.maximum(seen, 1)
    return motion, cuts


def download_motion_video(info: dict, workdir: Path, progress=_noop, track=_noop) -> Path:
    """The smallest video-only stream, just to measure motion (audio-first jobs have no video yet)."""
    import yt_dlp

    workdir.mkdir(parents=True, exist_ok=True)
    opts = _ydl_base(workdir, "motion", MOTION_FORMAT, progress, "Finding moments", (58, 59), track,
                     "Low-res video (motion check)")
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.extract_info(_src(info), download=True)
    video, _ = _found(workdir, "motion")
    if not video:
        raise RuntimeError("no low-res video file")
    return video


def loudness_per_second(video: Path, rate: int = 8000, on_progress=_noop, duration: float = 0.0) -> np.ndarray:
    """Per-second RMS level in dBFS, decoded as mono 8 kHz (streams, so long videos are fine)."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(rate),
           "-f", "s16le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    levels = []
    try:
        while True:
            buf = proc.stdout.read(rate * 2)
            if stop_requested():
                proc.kill()
                raise Cancelled("Stopped")
            if duration and len(levels) % 60 == 0:
                on_progress(min(1.0, len(levels) / duration))
            if len(buf) < 2:
                break
            x = np.frombuffer(buf[: len(buf) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768
            levels.append(20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-6))
    finally:
        proc.stdout.close()
        proc.wait()
    return np.array(levels, dtype=np.float32)


def _norm(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return a
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    if hi - lo < 1e-9:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0, 1)


def _window_mean(per_sec: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    csum = np.concatenate([[0.0], np.cumsum(per_sec)])
    ends = np.minimum(starts + length, len(per_sec))
    return (csum[ends] - csum[starts]) / np.maximum(ends - starts, 1)


def _above_baseline(a: np.ndarray, span: int = 120) -> np.ndarray:
    """How far each second rises above the average of the `span` seconds before it."""
    n = len(a)
    csum = np.concatenate([[0.0], np.cumsum(a)])
    idx = np.arange(n)
    lo = np.maximum(0, idx - span)
    baseline = np.where(idx > lo, (csum[idx] - csum[lo]) / np.maximum(idx - lo, 1), a)
    return np.maximum(0, a - baseline)


def _fit(a, n: int, fill: float = 0.0) -> np.ndarray:
    out = np.full(n, fill, dtype=np.float64)
    a = np.asarray(a if a is not None else [], dtype=np.float64)[:n]
    out[: len(a)] = a
    return out


# How much each signal counts. Only the signals that exist for a video are used, re-scaled to add up to 1.
LOCAL_WEIGHTS = {"loud": 0.20, "loud jump": 0.10, "speech": 0.12, "excitement": 0.22, "turn words": 0.10,
                 "motion": 0.18, "scene cuts": 0.08}
NO_WORDS_WEIGHTS = {"loud": 0.45, "loud jump": 0.25, "motion": 0.22, "scene cuts": 0.08}
ACTION_SIGNALS = ("loud", "loud jump", "motion", "scene cuts")
FILLER_PENALTY = 0.15  # per filler phrase in the window (sponsor reads, "like and subscribe"), at most 0.45


def local_candidates(words: list[dict], loud_db: np.ndarray, duration: float,
                     min_len: float, max_len: float, keywords=None, motion=None, turnwords=None) -> list[dict]:
    """Score sliding windows on loudness, loudness jumps, speech density, excitement words, turn words
    (but / why / lekin ...: stories and twists), picture motion and scene cuts; filler is pushed down.
    `motion`: (motion, cuts) per second from motion_per_second, or None.
    Each window also gets a kind ("action" or "talk") and its strongest cues, for the variety rules."""
    n = max(int(np.ceil(duration)), len(loud_db), 1)
    loud = _fit(loud_db, n, -90.0)
    silent = (loud < max(-45.0, float(np.percentile(loud, 5)) + 3)).astype(float)

    per_sec = {"loud": loud, "loud jump": _above_baseline(loud)}
    filler = np.zeros(n)
    if words:
        kw = load_keywords() if keywords is None else keywords
        turn, fill = load_turnwords() if turnwords is None else turnwords
        toks = [w["w"].lower().strip(PUNCT_STRIP) for w in words]
        density, excite = np.zeros(n), np.zeros(n)
        for w in words:
            sec = min(n - 1, int(w["s"]))
            density[sec] += 1
            excite[sec] += 0.5 * (w["w"].count("!") + w["w"].count("?"))
        per_sec["speech"] = density
        per_sec["excitement"] = excite + _phrase_hits(words, toks, kw, n)
        per_sec["turn words"] = _phrase_hits(words, toks, turn, n)
        filler = _phrase_hits(words, toks, fill, n)
    if motion is not None:
        mo = _fit(motion[0], n)
        per_sec["motion"] = 0.5 * mo + 0.5 * _above_baseline(mo)  # busy, and busier than just before
        per_sec["scene cuts"] = _fit(motion[1], n)

    length = int(round((min_len + max_len) / 2))
    length = max(1, min(length, n))
    starts = np.arange(0, max(1, n - length + 1), 5)
    if starts[-1] != n - length and n - length > 0:
        starts = np.append(starts, n - length)

    table = NO_WORDS_WEIGHTS if not words else LOCAL_WEIGHTS
    weights = {k: v for k, v in table.items() if k in per_sec}
    total = sum(weights.values())
    parts = {k: _norm(_window_mean(per_sec[k], starts, length)) for k in weights}
    score = sum((weights[k] / total) * parts[k] for k in weights)
    w_silence = _window_mean(silent, starts, length)
    score = score - np.where(w_silence > 0.3, 0.3 + (w_silence - 0.3), 0)
    score = score - np.minimum(0.45, FILLER_PENALTY * _window_mean(filler, starts, length) * length)

    out = []
    for i, (s, sc) in enumerate(zip(starts, score)):
        strong = sorted(((parts[k][i], k) for k in parts), reverse=True)
        cues = [k for v, k in strong if v >= 0.6][:3]
        action = sum(weights[k] * parts[k][i] for k in parts if k in ACTION_SIGNALS)
        talk = sum(weights[k] * parts[k][i] for k in parts if k not in ACTION_SIGNALS)
        out.append({"start": float(s), "end": float(min(s + length, duration)), "score": float(sc),
                    "kind": "action" if action >= talk else "talk", "cues": cues})
    return out


def describe(clip: dict, words: list[dict], number: int) -> None:
    """Fill in title (first 6 words) and hook (first sentence) from the transcript."""
    inside = [w["w"] for w in words if clip["start"] <= w["s"] < clip["end"]]
    if not inside:
        clip["title"] = clip.get("title") or f"Clip {number}"
        clip.setdefault("hook", "")
        return
    if not clip.get("title"):
        clip["title"] = " ".join(inside[:6])
    if not clip.get("hook"):
        clip["hook"] = local_hook([w for w in words if clip["start"] <= w["s"] < clip["end"]], clip["start"])


HOOK_WORDS = 12


def local_hook(words: list[dict], start: float) -> str:
    """Without AI: the clip's strongest short line (3-12 words) as its hook. A line scores for questions,
    exclamations, excitement and turn words, and a little for coming early in the clip."""
    if not words:
        return ""
    lines, cur = [], []
    for prev, w in zip([None] + words[:-1], words):
        if cur and (len(cur) >= HOOK_WORDS or ends_sentence(prev["w"]) or w["s"] - prev["e"] > PAUSE_GAP):
            lines.append(cur)
            cur = []
        cur.append(w)
    if cur:
        lines.append(cur)
    excite = {" ".join(k) for k in load_keywords()}
    turn = {" ".join(k) for k in load_turnwords()[0]}

    def score(line):
        toks = [w["w"].lower().strip(PUNCT_STRIP) for w in line]
        text = " " + " ".join(toks) + " "
        sc = sum(2.0 for k in excite if f" {k} " in text) + sum(1.5 for k in turn if f" {k} " in text)
        sc += sum(1.5 * w["w"].count("?") + 1.0 * w["w"].count("!") for w in line)
        sc += 0.8 if line[0]["s"] - start < 10 else 0.0
        sc += 0.5 if 4 <= len(line) <= 10 else 0.0
        return sc if len(line) >= 3 else sc - 5

    best = max(lines, key=lambda ln: (score(ln), -ln[0]["s"]))
    return " ".join(w["w"] for w in best)


# --------------------------------------------------------------------------- timestamps you paste

TS_LEAD = 5.0  # timestamps posted by viewers are often a little late: start each clip this much earlier
MAX_LEAD = 15.0  # the page lets you choose 0..15 s
MAX_TIMESTAMPS = 50
_TS_LINE = re.compile(r"^\s*[\[(]?((?:\d{1,2}:)?\d{1,3}:\d{2})[\])]?\s*(?:[-–—:|•]+\s*)?(.*?)\s*$")


def parse_timestamps(text: str) -> list[dict]:
    """'1:11:54 - Dhoom Machaa Leyyy 🔥' -> {"t": 4314.0, "label": "Dhoom Machaa Leyyy 🔥"}, one per line."""
    out = []
    for line in (text or "").splitlines():
        m = _TS_LINE.match(line)
        if not m:
            continue
        secs = 0
        for part in m.group(1).split(":"):
            secs = secs * 60 + int(part)
        out.append({"t": float(secs), "label": m.group(2).strip()[:120]})
    return out


def timestamp_ranges(stamps: list[dict], duration: float, max_len: float,
                     lead: float = TS_LEAD) -> list[tuple[float, float]]:
    """The stretch of audio each timestamp clip may use (a little extra for the sentence end)."""
    return [(max(0.0, s["t"] - lead), min(duration, s["t"] - lead + max_len + 5)) for s in stamps
            if s["t"] < duration]


def timestamp_clips(stamps: list[dict], duration: float, min_len: float, max_len: float,
                    words: list[dict], lead: float = TS_LEAD) -> list[dict]:
    """One clip per timestamp: from `lead` seconds before it, `max_len` long, ending at a sentence end."""
    sent_starts, sent_ends = boundaries(words, sentences_only=True)
    _, ends = boundaries(words)
    clips = []
    for st in stamps:
        if st["t"] >= duration:
            continue
        start = max(0.0, st["t"] - lead)
        end = min(duration, start + max_len)
        if words:
            snapped = _snap(end, [e for e in sent_ends if e > start], [e for e in ends if e > start], 4.0)
            if max(5.0, 0.5 * min_len) <= snapped - start and snapped <= duration:
                end = snapped
        clips.append({"start": math.floor(start * 100) / 100, "end": math.ceil(end * 100) / 100,
                      "title": st["label"], "hook": "", "label": st["label"], "score": 0.0})
    return clips


def whisper_ranges(video: Path, ranges: list[tuple[float, float]], model_name: str, log=_noop,
                   progress=_noop, language: str | None = None) -> list[dict]:
    """Whisper on the given stretches only (timestamp clips): minutes of work instead of hours."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from faster_whisper import WhisperModel

    log(f"Transcribing only the {len(ranges)} timestamp parts with Whisper '{model_name}'")
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    words: list[dict] = []
    for n, (a, b) in enumerate(ranges, 1):
        check_stop()
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{a:.2f}", "-to", f"{b:.2f}", "-i", str(video),
                              "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
        segments, _ = model.transcribe(audio, word_timestamps=True, vad_filter=True, language=language)
        for seg in segments:
            check_stop()
            for w in seg.words or []:
                if w.word.strip():
                    words.append({"w": w.word.strip(), "s": round(a + float(w.start), 3), "e": round(a + float(w.end), 3)})
        progress("Transcribing", 30 + int(25 * n / len(ranges)))
    words.sort(key=lambda w: w["s"])
    return words


# --------------------------------------------------------------------------- titles and hashtags

_TAG_SKIP = {"with", "from", "this", "that", "your", "have", "will", "what", "when", "live", "stream", "video",
             "part", "full", "episode", "official", "promotions", "time", "only", "into", "about", "there"}


def offline_tags(video_title: str, uploader: str, hindi: bool) -> list[str]:
    """Hashtags without AI: the channel, the video title's main words, and the usual short-video tags."""
    tags = ["#shorts"]
    handle = re.sub(r"[^0-9A-Za-z]", "", uploader or "")
    if handle:
        tags.append("#" + handle)
    for w in re.findall(r"[A-Za-z][A-Za-z0-9]{3,}", video_title or ""):
        if w.lower() not in _TAG_SKIP:
            tags.append("#" + w.lower())
    tags += (["#hinglish"] if hindi else []) + ["#viral", "#trending"]
    seen, out = set(), []
    for t in tags:
        if t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out[:8]


def _clean_tags(tags) -> list[str]:
    out, seen = [], set()
    for t in tags if isinstance(tags, list) else []:
        t = "#" + re.sub(r"[^\w]", "", str(t).lstrip("#"))
        if len(t) > 2 and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out[:10]


def ai_titles(text: str, video_title: str, label: str, env: dict, log=_noop) -> dict | None:
    """A catchy English title, the same in Hinglish, and hashtags, from the clip's transcript."""
    provider = ai_provider(env)
    if not provider or _ai_off or not text.strip():
        return None
    hint = f' The creator labelled this moment "{label}".' if label else ""
    prompt = (f'This is the transcript of a short vertical clip cut from a video titled "{video_title}".{hint}\n\n'
              f"Transcript: {text[:1500]}\n\n"
              "Write a short, catchy title for the clip (at most 60 characters, no quotes) in two versions, "
              "and 5 to 8 relevant hashtags. Reply with JSON only:\n"
              '{"en": "<English title>", "hinglish": "<the same title in Hinglish: Hindi words written in '
              'Roman letters, casual, like kya haal hai bhai>", "hashtags": ["#...", "#..."]}')
    try:
        if provider == "ollama":
            reply = call_ollama(env.get("OLLAMA_MODEL") or OLLAMA_DEFAULT_MODEL, prompt)
        else:
            reply = call_chat(provider, env["LLM_API_KEY"].strip(), prompt, log)
        data = parse_json_reply(reply)
    except Exception as e:
        log(f"AI titles failed ({str(e)[:120]}); using offline titles")
        return None
    en = str(data.get("en") or "").strip().strip('"')[:100]
    hi = str(data.get("hinglish") or "").strip().strip('"')[:100]
    if hinglish.DEVANAGARI.search(hi):
        hi = " ".join(hinglish.to_hinglish(w) for w in hi.split())
    return {"en": en, "hinglish": hi, "tags": _clean_tags(data.get("hashtags"))}


def make_titles(clip_words: list[dict], label: str, video_title: str, uploader: str, spoken: str | None,
                env: dict, number: int, log=_noop, picked_title: str = "") -> dict:
    """Title choices for one clip: {"titles": {"label"?, "en"?, "hinglish"?}, "tags": [...], "choice": key}.
    Without AI: Hinglish from Hindi speech (offline), English from English speech; with AI: both."""
    text = " ".join(w["w"] for w in clip_words)
    hindi = spoken == "hi" or bool(hinglish.DEVANAGARI.search(text))
    titles: dict[str, str] = {}
    if label:
        titles["label"] = label
    first = [w["w"] for w in clip_words[:7]]
    if first:
        base = " ".join(first)
        if hinglish.DEVANAGARI.search(base):
            titles["hinglish"] = " ".join(hinglish.to_hinglish(w) for w in first)
        elif hindi:
            titles["hinglish"] = base
        else:
            titles["en"] = base
    tags = offline_tags(video_title, uploader, hindi)
    ai = ai_titles(text, video_title, label, env, log)
    if ai:
        titles.update({k: v for k, v in (("en", ai["en"]), ("hinglish", ai["hinglish"])) if v})
        if ai["tags"]:
            tags = ai["tags"] if any(t.lower() == "#shorts" for t in ai["tags"]) else ["#shorts"] + ai["tags"]
    if picked_title:  # written by the AI that chose this moment: keep it as the English title
        titles["en"] = picked_title
    for k in list(titles):
        titles[k] = titles[k][:1].upper() + titles[k][1:] if titles[k] else titles[k]
    if not titles:
        titles["en"] = f"Clip {number}"
    order = ["label", "hinglish", "en"] if hindi else ["label", "en", "hinglish"]
    choice = next(k for k in order if k in titles)
    return {"titles": titles, "tags": tags[:10], "choice": choice}


def add_hook_title(names: dict, hook: str) -> None:
    """Offer the clip's hook line as a title too, and use it by default unless you gave the clip a label."""
    text = " ".join((hook or "").split()).strip(" -,")
    if not text:
        return
    if hinglish.DEVANAGARI.search(text):  # titles are written in Roman letters, like the other choices
        text = " ".join(hinglish.to_hinglish(w) for w in text.split())
    text = text[:100]
    names["titles"]["hook"] = text[:1].upper() + text[1:]
    if "label" not in names["titles"]:
        names["choice"] = "hook"


# --------------------------------------------------------------------------- 4. render

def ass_time(t: float) -> str:
    cs = int(round(max(0.0, t) * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def clean_caption(text: str) -> str:
    return re.sub(r"[{}\\\r\n]", "", text).upper().strip()


def make_ass(words: list[dict], start: float, end: float, path: Path, style: dict | None = None) -> int:
    """Captions for one clip in the chosen template (captions.py)."""
    import captions

    return captions.make_ass(words, start, end, path, style)


def watermark_overlay(graph: str, ass_name: str, mark: dict, index: int) -> str:
    """Lay the watermark image (FFmpeg input `index`) over the framed video, under the captions.
    x / y follow the page's rule: 0 puts the mark against the margin on the left / top, 100 on the right / bottom."""
    import captions

    tail = f",ass={ass_name}[v]"
    assert graph.endswith(tail)
    m = captions.MARK_MARGIN
    fx, fy, mx, my = mark["x"] / 100, mark["y"] / 100, round(1080 * m), round(1920 * m)
    scale = f"scale={2 * round(1080 * mark['size'] / 200)}:-1:flags=lanczos," if mark["kind"] == "logo" else ""
    x = f"'max(0,{mx}+{fx:.3f}*(W-{2 * mx}-w))'"
    y = f"'max(0,{my}+{fy:.3f}*(H-{2 * my}-h))'"
    return (graph[:-len(tail)] + "[pre];"
            f"[{index}:v]{scale}format=rgba,colorchannelmixer=aa={mark['opacity'] / 100:.2f}[mark];"
            f"[pre][mark]overlay=x={x}:y={y}{tail}")


def _input(src, start: float, end: float, user_agent: str = "") -> list:
    """ffmpeg input options for a local file or a direct stream address, seeking to the clip."""
    remote = isinstance(src, str) and src.startswith(("http://", "https://"))
    opts = ["-ss", f"{start:.3f}", "-to", f"{end:.3f}"]
    if remote:
        opts = (["-user_agent", user_agent] if user_agent else []) + \
               ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"] + opts
    return opts + ["-i", src if remote else str(Path(src).resolve())]


def video_size(src, user_agent: str = "") -> tuple[int, int]:
    """Width and height of a local file or a stream address."""
    remote = isinstance(src, str) and src.startswith(("http://", "https://"))
    cmd = ["ffprobe", "-v", "error"] + (["-user_agent", user_agent] if remote and user_agent else [])
    cmd += ["-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0",
            src if remote else str(Path(src).resolve())]
    w, h = run(cmd).stdout.strip().split("\n")[0].split(",")[:2]
    return int(w), int(h)


def render_clip(video, words: list[dict], start: float, end: float, outdir: Path, name: str,
                offset: float = 0.0, audio=None, quality: str = DEFAULT_QUALITY, user_agent: str = "",
                layout: dict | None = None, size: tuple[int, int] | None = None, log=_noop,
                style: dict | None = None, on_progress=_noop, watermark: dict | None = None) -> Path:
    """`start`/`end` are times in the original video; `offset` is where `video` begins in it
    (0 for the full video or a direct stream, the section start for a downloaded section).
    `audio`: a separate audio source (a direct stream address) when the video stream has none.
    `layout`: how the frame is arranged (framing.py); `size`: the source's (width, height) if known.
    `watermark`: captions.clean_watermark's dict plus "path", the image file."""
    import captions
    import framing

    q = QUALITY.get(quality, QUALITY[DEFAULT_QUALITY])
    layout = framing.clean(layout)
    outdir = outdir.resolve()
    ass = outdir / f"{name}.ass"
    mark = captions.clean_watermark(watermark)
    mark_path = Path(watermark.get("path") or "") if mark else None
    make_ass(words, start, end, ass, style)
    out = outdir / f"{name}.mp4"
    w, h = size or video_size(video, user_agent)
    follow = None
    if layout["mode"] == "follow":
        try:
            track = framing.follow_track(video, start - offset, end - offset, w, h, user_agent)
            follow = framing.write_follow_cmds(track, w, h, outdir / f"{name}.follow.txt").name
        except Exception as e:  # no tracking is still a usable centred clip
            log(f"Speaker tracking failed ({str(e)[:120]}); using a centred crop")
    graph = framing.filter_graph(layout, w, h, ass.name, follow)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    cmd += _input(video, start - offset, end - offset, user_agent)
    if audio:
        cmd += _input(audio, start - offset, end - offset, user_agent)
    if mark_path and mark_path.is_file():
        cmd += ["-i", str(mark_path.resolve())]  # one still image; overlay keeps showing it
        graph = watermark_overlay(graph, ass.name, mark, 2 if audio else 1)
    cmd += ["-map", "[v]", "-map", "1:a:0" if audio else "0:a:0?"]
    cmd += ["-filter_complex", graph, "-c:v", "libx264", "-preset", q["preset"], "-crf", str(q["crf"]),
            "-profile:v", "high", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)]
    try:
        run_progress(cmd, str(outdir), end - start, on_progress)
    finally:
        if follow:
            (outdir / follow).unlink(missing_ok=True)
    return out


# --------------------------------------------------------------------------- main entry

def pick_moments(words, video, duration, title, env, count, min_len, max_len, log=_noop,
                 on_progress=_noop, motion=None) -> tuple[list[dict], str]:
    """Returns (clips, mode label). Never raises because of AI problems.
    `motion`: a function returning (motion, cuts) per second (or None); only called if local scoring runs."""
    provider = ai_provider(env)
    clips: list[dict] = []
    mode = "Local scoring"
    if provider and words:
        log(f"Asking AI ({provider}) for the best moments")
        cands = ai_candidates(words, title, provider, env, count, min_len, max_len, log)
        if cands:
            clips = choose(cands, duration, count, min_len, max_len, words)
        if clips:
            mode = f"AI: {provider}"
        else:
            log("AI gave no usable moments")
    if len(clips) < count:
        if not clips:
            log("Using local scoring (no AI key)" if not provider else "Using local scoring (AI unavailable)")
        else:
            log(f"Filling {count - len(clips)} more clip(s) with local scoring")
        loud = loudness_per_second(video, on_progress=lambda f: on_progress(0.4 * f), duration=duration)
        mo = motion(lambda f: on_progress(0.4 + 0.6 * f)) if motion else None
        local = local_candidates(words, loud, duration, min_len, max_len, motion=mo)
        taken = [{**c, "score": 1e9} for c in clips]  # keep AI picks first
        clips = choose(taken + local, duration, count, min_len, max_len, words)
        for c in clips:
            if c.get("score", 0) < 1e9 and c.get("cues"):
                log(f"{fmt_time(c['start'])}: {c['kind'] or 'moment'}, strongest cues: {', '.join(c['cues'])}")
    for i, c in enumerate(clips, 1):
        c["ai_title"] = bool(c.get("title"))  # only the AI's picks arrive with a title
        describe(c, words, i)
    return clips, mode


def save_result(outdir: Path, result: dict) -> None:
    """result.json is rewritten after every step, so My clips can show unfinished jobs too."""
    tmp = outdir / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, outdir / "result.json")


def process(url: str, outdir, count: int = 3, min_len: int = 25, max_len: int = 60,
            log=_noop, progress=_noop, env: dict | None = None, keep_source: bool = False,
            track=_noop, on_clip=_noop, quality: str = DEFAULT_QUALITY, layout: dict | None = None,
            sub_lang: str = "auto", style: dict | None = None, timestamps: list[dict] | None = None,
            cancel=None, render_progress=_noop, lead: float = TS_LEAD, motion: bool = True,
            watermark: dict | None = None) -> dict:
    """Make the clips. `timestamps`: [{"t", "label"}] to cut those moments instead of picking them.
    `cancel`: a threading.Event; setting it stops the job (raises Cancelled), keeping finished clips.
    `render_progress(i, n, frac, label)`: each clip's render progress.
    `lead`: timestamp clips start this many seconds before the mark. `motion`: also score picture motion
    and scene cuts when picking moments without timestamps. `watermark`: a text or logo mark on every clip."""
    global _cancel
    _cancel = cancel
    outdir = Path(outdir).resolve()
    try:
        return _process(url, outdir, count, min_len, max_len, log, progress, env, keep_source, track, on_clip,
                        quality, layout, sub_lang, style, timestamps or [], render_progress,
                        min(MAX_LEAD, max(0.0, float(lead))), motion, watermark)
    except Exception as e:
        # yt-dlp may wrap the stop in its own error: anything raised after Stop counts as stopped
        if not stop_requested():
            raise
        # keep finished clips; drop the half-made one and everything downloaded
        log("Stopped. Finished clips are kept.")
        shutil.rmtree(outdir / "work", ignore_errors=True)
        try:
            data = json.loads((outdir / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {"clips": []}
        keep = {c["file"] for c in data.get("clips", [])}
        for f in outdir.glob("clip_*"):
            if f.suffix in (".mp4", ".ass", ".txt") and f.with_suffix(".mp4").name not in keep:
                f.unlink(missing_ok=True)
        data["stopped"], data["complete"] = True, False
        save_result(outdir, data)
        raise e if isinstance(e, Cancelled) else Cancelled("Stopped") from e
    finally:
        global _ai_off, _llm_model
        _cancel, _ai_off, _llm_model = None, False, ""


def _process(url, outdir, count, min_len, max_len, log, progress, env, keep_source, track, on_clip,
             quality, layout, sub_lang, style, timestamps, render_progress, lead=TS_LEAD, motion=True,
             watermark=None) -> dict:
    global _ai_off, _llm_model
    _ai_off = False
    outdir = Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    env = load_env() if env is None else env
    _llm_model = (env.get("LLM_MODEL") or "").strip()
    work = outdir / "work"
    quality = quality if quality in QUALITY else DEFAULT_QUALITY
    result = {"source_title": "", "url": url, "mode": "", "clips": [], "planned": count,
              "created": time.strftime("%Y-%m-%d %H:%M:%S"), "complete": False, "quality": quality,
              "layout": layout}
    save_result(outdir, result)

    progress("Downloading", 0)
    # Fast path: audio + captions first, then only the chosen parts of the video.
    # Tests replace `download` with a local stub; then the stub is used directly.
    info, video = None, None
    if download is _full_download:
        log("Reading video info")
        info = video_info(url)  # StillLive / bad links stop here
        # Audio first for every length: clips are then read straight from the source at full quality.
        if has_audio_only(info):
            try:
                result["source_title"] = info.get("title") or ""
                save_result(outdir, result)
                video, caps = download_audio(info, work, log, progress, track=track)
                title = info.get("title") or "Video"
                log(f"Got audio only ({video.stat().st_size / 1e6:.0f} MB); video parts come later")
            except Exception as e:
                check_stop()
                log(f"Audio-only download failed ({str(e)[:150]}); downloading the full video instead")
                video = None
        else:
            log("This site has no separate audio track; downloading the full video")
    sections = video is not None  # True: `video` is just the audio track
    if not sections:
        log("Downloading full video")
        video, caps, title = (download(url, work, log, progress, info=info, track=track, quality=quality)
                              if download is _full_download else download(url, work, log, progress))
    duration = probe_duration(video)
    log(f"Got '{title}' ({fmt_time(duration)})")
    result["source_title"] = title
    save_result(outdir, result)
    if duration <= 0:
        raise RuntimeError("Could not read the video duration")

    check_stop()
    progress("Transcribing", 30)
    words: list[dict] = []
    if caps:
        try:
            words = parse_json3(caps)
            log(f"Using YouTube captions ({caps.name}, {len(words)} words)")
        except Exception as e:
            log(f"Could not read captions: {e}")
    spoken = spoken_language(info)
    sub_lang = sub_lang if sub_lang in SUB_LANGS else "auto"
    have = caption_lang(caps) if words else None
    if not words:
        model = env.get("WHISPER_MODEL") or "base"
        if spoken == "hi" and model in ("tiny", "base"):
            model = "small"  # the small models are weak at Hindi
            log("Hindi speech: using Whisper 'small' for better words")
        try:
            if timestamps:  # only the parts the timestamp clips use
                words = whisper_ranges(video, timestamp_ranges(timestamps, duration, max_len, lead), model, log,
                                       progress, language=spoken)
            else:
                words = whisper_words(video, model, duration, log, progress, language=spoken)
            have = spoken
            log(f"Whisper found {len(words)} words")
        except Exception as e:
            log(f"Whisper failed ({str(e)[:150]}); scoring on loudness only")
            words = []

    # Subtitles may be in another language than the transcript used to pick moments.
    roman = sub_lang == "hinglish"  # get Hindi subtitles as usual, then write them in Roman letters
    target = (spoken or have) if sub_lang == "auto" else ("hi" if roman else sub_lang)
    sub_words, plan = words, ("same",)
    if words and target:
        plan = subtitle_source(info, target, have, ai_provider(env) is not None)
        if plan[0] == "captions":
            path = fetch_captions(info, plan[1], plan[2], work / "subs", log)
            parsed = parse_json3(path) if path else []
            if parsed:
                sub_words = parsed
                log(f"Subtitles from {'automatic' if plan[2] else 'manual'} '{plan[1]}' captions")
            elif ai_provider(env):
                plan = ("ai",)
            else:
                plan = ("none",)
        if plan[0] == "ai":
            log(f"Subtitles will be translated to {LANG_NAMES.get(target, target)} with AI")
        elif plan[0] == "none":
            log(f"No {LANG_NAMES.get(target, target)} subtitles for this video (add an AI key to translate); "
                f"keeping the original language")
    result["subtitles"] = {"language": "hinglish" if roman else target, "source": plan[0]}
    if roman:
        log("Subtitles will be written in Roman letters (Hinglish)")

    check_stop()
    progress("Finding moments", 55)
    if timestamps:
        late = [st for st in timestamps if st["t"] >= duration]
        if late:
            log(f"{len(late)} timestamp(s) are past the end of the video ({fmt_time(duration)}) and are skipped")
        clips, mode = timestamp_clips(timestamps, duration, min_len, max_len, words, lead), "Your timestamps"
        for i, c in enumerate(clips, 1):
            describe(c, words, i)
        log(f"Making {len(clips)} clip(s) from your timestamps, each from {lead:g} s before the mark")
        if not clips:
            raise RuntimeError("None of the timestamps is inside the video")
    else:
        def measure_motion(on_progress):
            try:
                src = video
                if sections:  # we only have the audio: fetch the smallest video stream for this
                    log("Fetching a tiny low-res copy of the video to measure motion and scene cuts")
                    src = download_motion_video(info, work, progress, track)
                mo = motion_per_second(src, duration, on_progress)
                log(f"Motion measured: {int(mo[1].sum())} scene cuts found")
                return mo
            except Cancelled:
                raise
            except Exception as e:
                check_stop()
                log(f"Motion check skipped ({str(e)[:150]}); scoring on sound and words")
                return None

        clips, mode = pick_moments(words, video, duration, title, env, count, min_len, max_len, log,
                                   on_progress=lambda f: progress("Finding moments", 55 + int(9 * f)),
                                   motion=measure_motion if motion else None)
    if not clips:
        raise RuntimeError("Video is too short for the requested clip length")
    check_stop()
    result["mode"], result["planned"] = mode, len(clips)
    save_result(outdir, result)

    results = result["clips"]
    full_video = None  # only used if a section download fails
    streams = None     # direct stream addresses, fetched once and refreshed after a failure
    q_label = QUALITY.get(quality, QUALITY[DEFAULT_QUALITY])["label"]
    for i, c in enumerate(clips, 1):
        lo = 65 + int(35 * (i - 1) / len(clips))
        hi = 65 + int(35 * i / len(clips))
        name = f"clip_{i:02d}"
        out = None
        check_stop()

        def on_render(f, i=i, lo=lo, hi=hi, label=c.get("label") or c.get("title") or ""):
            progress("Rendering", lo + int((hi - lo) * f))
            render_progress(i, len(clips), f, label)

        render_progress(i, len(clips), 0.0, c.get("label") or c.get("title") or "")
        cw = sub_words
        if plan[0] == "ai":
            translated = translate_clip_words(words, c["start"], c["end"], target, env, log)
            if translated:
                cw = translated
            else:
                log(f"Clip {i}: translation unavailable; subtitles stay in the original language")
        if roman:
            cw = hinglish.convert_words(cw)
        if sections and full_video is None:
            # 1. straight from the source: only this clip's seconds are read, encoded once
            for attempt in (1, 2):
                try:
                    if streams is None or attempt == 2:
                        streams = stream_urls(info, quality)
                        log(f"Reading clips straight from the source at {streams['height']}p ({q_label})")
                    progress("Rendering", lo)
                    log(f"Rendering clip {i}/{len(clips)} ({fmt_time(c['start'])} - {fmt_time(c['end'])})")
                    out = render_clip(streams["video"], cw, c["start"], c["end"], outdir, name, 0.0,
                                      audio=streams["audio"], quality=quality, user_agent=streams["user_agent"],
                                      layout=layout, size=streams["size"], log=log, style=style, on_progress=on_render,
                                      watermark=watermark)
                    break
                except Cancelled:
                    raise
                except Exception as e:
                    reason = re.sub(r"https?://\S+", "<stream>", str(e)).strip()[-150:]
                    log(f"Direct read failed ({reason})" + ("; trying fresh links" if attempt == 1 else ""))
            # 2. a downloaded section of the clip
            if out is None:
                a = max(0.0, c["start"] - SECTION_PAD)
                b = min(duration, c["end"] + SECTION_PAD)
                log(f"Fetching video for clip {i}/{len(clips)} only ({fmt_time(a)} - {fmt_time(b)})")
                try:
                    src = download_section(info, a, b, work, f"part_{i:02d}", progress, (lo, (lo + hi) // 2),
                                           track=track, label=f"Clip {i} video ({fmt_time(a)} - {fmt_time(b)})",
                                           quality=quality)
                    progress("Rendering", lo)
                    out = render_clip(src, cw, c["start"], c["end"], outdir, name, a, quality=quality,
                                      layout=layout, log=log, style=style, on_progress=on_render,
                                      watermark=watermark)
                except Cancelled:
                    raise
                except Exception as e:
                    check_stop()
                    log(f"Section download failed ({str(e)[:150]}); downloading the full video instead")
                    full_video, _, _ = download(url, work / "full", log, progress, info=info, track=track,
                                                quality=quality)
        if out is None:
            # 3. the whole video (tests, sites without a separate audio track, or after failures above)
            progress("Rendering", lo)
            log(f"Rendering clip {i}/{len(clips)} ({fmt_time(c['start'])} - {fmt_time(c['end'])})")
            out = render_clip(full_video or video, cw, c["start"], c["end"], outdir, name, 0.0, quality=quality,
                              layout=layout, log=log, style=style, on_progress=on_render,
                                      watermark=watermark)
        src_words = [w for w in words if c["start"] <= w["s"] < c["end"]]
        names = make_titles(src_words, c.get("label") or "", title, (info or {}).get("uploader")
                            or (info or {}).get("channel") or "", spoken, env, i, log,
                            picked_title=c["title"] if c.get("ai_title") else "")
        hook = " ".join(hinglish.to_hinglish(w) for w in c["hook"].split()) if roman else c["hook"]
        add_hook_title(names, hook)
        clip = {"file": out.name, "title": names["titles"][names["choice"]], "hook": hook,
                "start": c["start"], "end": c["end"], "bytes": _file_size(out), **names}
        results.append(clip)
        save_result(outdir, result)
        on_clip(clip)

    if not keep_source:
        shutil.rmtree(work, ignore_errors=True)
    progress("Done", 100)
    log("Done")
    result["complete"] = True
    save_result(outdir, result)
    return result
