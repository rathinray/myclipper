"""MyClipper web server: job queue, API and the single static page. Run: python app.py"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

import captions
import clipper
import framing
import publish

HERE = Path(__file__).resolve().parent
JOBS_DIR = HERE / "jobs"
STATIC = HERE / "static"
LOGOS = HERE / "logos"  # watermark images (uploaded logos, drawn text), as PNG
MAX_LOGO_BYTES = 8 * 1024 * 1024

app = FastAPI(title="MyClipper")
jobs: dict[str, dict] = {}
run_lock = threading.Lock()  # one job at a time keeps the laptop responsive


cancels: dict[str, threading.Event] = {}  # job id -> its Stop signal


def _run_job(job_id: str, url: str, count: int, min_len: int, max_len: int, quality: str,
             layout: dict, sub_lang: str, style: dict, timestamps: list, extra: dict | None = None) -> None:
    job = jobs[job_id]
    cancel = cancels[job_id]

    def log(msg: str) -> None:
        job["log"].append(f"{time.strftime('%H:%M:%S')} {msg}")
        del job["log"][:-200]

    def progress(stage: str, percent: int) -> None:
        job["stage"], job["percent"] = stage, int(percent)

    def track(item: dict) -> None:
        old = job["downloads"].get(item["key"])
        if old and old["status"] == "done" and item["status"] != "done":
            return  # late progress event after the file already finished
        job["downloads"][item["key"]] = item

    def on_clip(clip: dict) -> None:
        job["clips"].append(clip)

    def render_progress(i: int, n: int, frac: float, label: str) -> None:
        job["renders"][i] = {"n": i, "of": n, "label": label, "pct": round(100 * frac, 1),
                             "status": "done" if frac >= 1 else "rendering"}

    if run_lock.locked():
        progress("Waiting for the previous job", 0)
    with run_lock:
        if cancel.is_set():  # stopped while it was still waiting
            job["status"], job["stage"] = "stopped", "Stopped"
            log("Stopped before it started")
            return
        try:
            job["result"] = clipper.process(url, JOBS_DIR / job_id, count, min_len, max_len,
                                            log=log, progress=progress, track=track, on_clip=on_clip,
                                            quality=quality, layout=layout, sub_lang=sub_lang, style=style,
                                            timestamps=timestamps, cancel=cancel, render_progress=render_progress,
                                            **(extra or {}))
            job["status"] = "done"
        except clipper.Cancelled:
            job["status"], job["stage"] = "stopped", "Stopped"
            for r in job["renders"].values():
                if r["status"] == "rendering":
                    r["status"] = "stopped"
        except Exception as e:
            log(traceback.format_exc(limit=3).strip().splitlines()[-1])
            job["error"] = str(e)[:500] or e.__class__.__name__
            job["status"] = "error"
            _mark_failed(job_id, job["error"])


def _mark_failed(job_id: str, error: str) -> None:
    path = JOBS_DIR / job_id / "result.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["error"] = error
        clipper.save_result(path.parent, data)
    except (OSError, ValueError):
        pass


def _downloads(job: dict) -> dict:
    items = list(dict(job["downloads"]).values())  # dict() copy is atomic; the job thread keeps writing
    return {"items": items, "total_bytes": sum(i["done"] for i in items)}


MAX_CLIPS = 20


@app.post("/api/jobs")
def create_job(body: dict = Body(...)):
    url = str(body.get("url") or "").strip()
    try:
        count = int(body.get("count", 3))
        min_len = int(body.get("min_len", 25))
        max_len = int(body.get("max_len", 60))
    except (TypeError, ValueError):
        raise HTTPException(400, "count, min_len and max_len must be numbers")
    if not re.match(r"^https?://\S+$", url, re.I):
        raise HTTPException(400, "Please paste a link that starts with http:// or https://")
    if not 1 <= count <= MAX_CLIPS:
        raise HTTPException(400, f"Number of clips must be between 1 and {MAX_CLIPS}")
    if not 5 <= min_len <= max_len <= 180:
        raise HTTPException(400, "Need 5 <= min seconds <= max seconds <= 180")
    quality = str(body.get("quality") or clipper.DEFAULT_QUALITY)
    if quality not in clipper.QUALITY:
        raise HTTPException(400, "Quality must be standard, high or best")
    layout = framing.clean(body.get("layout"))
    sub_lang = str(body.get("sub_lang") or "auto")
    if sub_lang not in clipper.SUB_LANGS:
        raise HTTPException(400, "Subtitle language must be auto, en, hi or hinglish")
    style = captions.clean_style(body.get("style"))
    timestamps = []
    if str(body.get("timestamps") or "").strip():
        timestamps = clipper.parse_timestamps(str(body["timestamps"]))
        if not timestamps:
            raise HTTPException(400, "No timestamps found. Write one per line, like 22:20 - Strip club")
        if len(timestamps) > clipper.MAX_TIMESTAMPS:
            raise HTTPException(400, f"At most {clipper.MAX_TIMESTAMPS} timestamps at a time")
        count = len(timestamps)
    try:
        lead = float(body.get("lead", clipper.TS_LEAD))
    except (TypeError, ValueError):
        raise HTTPException(400, "Start earlier must be a number of seconds")
    if not 0 <= lead <= clipper.MAX_LEAD:
        raise HTTPException(400, f"Start earlier must be between 0 and {clipper.MAX_LEAD:.0f} seconds")
    extra = {"lead": lead, "motion": bool(body.get("motion", True))}
    mark = captions.clean_watermark(body.get("watermark"))
    if mark:
        path = LOGOS / mark["image"]
        if not path.is_file():
            raise HTTPException(400, "The watermark image is missing. Choose it again.")
        mark["path"] = str(path)
    extra["watermark"] = mark

    job_id = uuid.uuid4().hex[:12]
    jobs[job_id] = {"status": "running", "stage": "Starting", "percent": 0, "log": [],
                    "result": None, "error": None, "downloads": {}, "clips": [], "url": url,
                    "planned": count, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "renders": {},
                    "timestamps": len(timestamps)}
    cancels[job_id] = threading.Event()
    threading.Thread(target=_run_job, args=(job_id, url, count, min_len, max_len, quality, layout, sub_lang,
                                            style, timestamps, extra), daemon=True).start()
    return {"id": job_id}


@app.post("/api/jobs/{job_id}/stop")
def stop_job(job_id: str):
    """Stop a job now: downloads, transcription and the render in progress end; finished clips stay."""
    job = jobs.get(job_id)
    if not job or job_id not in cancels:
        raise HTTPException(404, "No such job")
    if job["status"] == "running":
        cancels[job_id].set()
        job["stage"] = "Stopping"
    return {"status": job["status"]}


@app.post("/api/jobs/{job_id}/clips/{name}/title")
def choose_title(job_id: str, name: str, body: dict = Body(...)):
    """Remember which title (label, en, hinglish) the user picked for a clip."""
    if not re.fullmatch(r"[0-9a-f]{12}", job_id) or not re.fullmatch(r"[\w\-]+\.mp4", name):
        raise HTTPException(404)
    choice = str(body.get("choice") or "")
    path = JOBS_DIR / job_id / "result.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(404, "No such job")
    for clip in data.get("clips", []):
        if clip.get("file") == name:
            titles = clip.get("titles") or {}
            if not titles.get(choice):
                raise HTTPException(400, "That title is not available for this clip")
            clip["choice"], clip["title"] = choice, titles[choice]
            clipper.save_result(path.parent, data)
            for live_clip in (jobs.get(job_id) or {}).get("clips", []):
                if live_clip.get("file") == name:
                    live_clip["choice"], live_clip["title"] = choice, titles[choice]
            return {"title": titles[choice], "choice": choice}
    raise HTTPException(404, "No such clip")


# --------------------------------------------------------------------------- deleting, to free disk space

def _folder_bytes(folder) -> int:
    try:
        return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    except OSError:
        return 0


def _job_folder(job_id: str):
    if not re.fullmatch(r"[0-9a-f]{12}", job_id):
        raise HTTPException(404, "No such job")
    folder = (JOBS_DIR / job_id).resolve()
    if folder.parent != JOBS_DIR.resolve():
        raise HTTPException(404, "No such job")
    return folder


def _refuse_if_running(job_id: str) -> None:
    job = jobs.get(job_id)
    if job and job["status"] == "running":
        raise HTTPException(409, "This job is still running. Stop it first, then delete.")


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    """Delete a whole job: its folder with every clip, subtitles and leftovers. Cannot be undone."""
    folder = _job_folder(job_id)
    _refuse_if_running(job_id)
    if not folder.is_dir() and job_id not in jobs:
        raise HTTPException(404, "No such job")
    freed = _folder_bytes(folder) if folder.is_dir() else 0
    shutil.rmtree(folder, ignore_errors=True)
    if folder.exists():
        raise HTTPException(500, "Some files could not be deleted. Close any player that has a clip open and try again.")
    jobs.pop(job_id, None)
    cancels.pop(job_id, None)
    return {"deleted": job_id, "freed_bytes": freed}


@app.delete("/api/jobs/{job_id}/clips/{name}")
def delete_clip(job_id: str, name: str):
    """Delete one clip (its video and subtitle file) and drop it from the job's list."""
    folder = _job_folder(job_id)
    if not re.fullmatch(r"[\w\-]+\.mp4", name):
        raise HTTPException(404, "No such clip")
    _refuse_if_running(job_id)
    path = folder / "result.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(404, "No such job")
    if not any(c.get("file") == name for c in data.get("clips", [])):
        raise HTTPException(404, "No such clip")
    stem = name[:-4]
    files = [f for f in (folder / name, folder / f"{stem}.ass", folder / f"{stem}.follow.txt") if f.is_file()]
    freed = sum(f.stat().st_size for f in files)
    for f in files:
        try:
            f.unlink()
        except OSError:
            raise HTTPException(500, "The clip could not be deleted. Close any player that has it open and try again.")
    data["clips"] = [c for c in data.get("clips", []) if c.get("file") != name]
    clipper.save_result(folder, data)
    live = jobs.get(job_id)
    if live:
        live["clips"] = [c for c in live["clips"] if c.get("file") != name]
        if live.get("result"):
            live["result"]["clips"] = [c for c in live["result"].get("clips", []) if c.get("file") != name]
    return {"deleted": name, "freed_bytes": freed, "clips_left": len(data["clips"])}


@app.delete("/api/preview-cache")
def clear_preview_cache():
    """Delete the preview frames saved by Load (they are made again when needed)."""
    folder = JOBS_DIR / "_preview"
    freed = _folder_bytes(folder) if folder.is_dir() else 0
    shutil.rmtree(folder, ignore_errors=True)
    return {"freed_bytes": freed}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "No such job")
    return {**job, "log": job["log"][-50:], "downloads": _downloads(job), "clips": list(job["clips"]),
            "renders": [job["renders"][k] for k in sorted(dict(job.get("renders") or {}))]}


@app.get("/api/library")
def library():
    """Every job with its clips, newest first: finished, still making, or stopped part-way."""
    out = []
    names = {d.name for d in JOBS_DIR.iterdir() if d.is_dir()} if JOBS_DIR.is_dir() else set()
    for job_id in names | set(jobs):
        if not re.fullmatch(r"[0-9a-f]{12}", job_id):
            continue
        live = jobs.get(job_id)
        saved = {}
        try:
            saved = json.loads((JOBS_DIR / job_id / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        if not live and not saved:
            continue  # an old folder with nothing to show
        if live and live["status"] == "running":
            status = "running"
        elif live:
            status = live["status"]
        else:
            # result.json from before this change has no "complete" key but was only written when done
            complete = saved.get("complete", bool(saved.get("clips")))
            status = "done" if complete else "error" if saved.get("error") else "stopped"
        clips = (live["clips"] if live and live["clips"] else saved.get("clips")) or []
        try:
            created = saved.get("created") or (live or {}).get("created") or time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime((JOBS_DIR / job_id).stat().st_mtime))
        except OSError:
            created = ""
        out.append({
            "id": job_id, "status": status, "created": created,
            "title": saved.get("source_title") or "", "url": saved.get("url") or (live or {}).get("url", ""),
            "mode": saved.get("mode") or "", "planned": saved.get("planned") or (live or {}).get("planned") or 0,
            "stage": live["stage"] if live else "", "percent": live["percent"] if live else (100 if status == "done" else 0),
            "error": (live or {}).get("error") or saved.get("error") or "",
            "clips": clips, "downloaded_bytes": _downloads(live)["total_bytes"] if live else None,
            "disk_bytes": _folder_bytes(JOBS_DIR / job_id),
        })
    out.sort(key=lambda j: j["created"], reverse=True)
    try:
        free = shutil.disk_usage(JOBS_DIR if JOBS_DIR.is_dir() else HERE).free
    except OSError:
        free = None
    preview = JOBS_DIR / "_preview"
    return {"jobs": out, "disk": {"used": sum(j["disk_bytes"] for j in out), "free": free,
                                  "preview": _folder_bytes(preview) if preview.is_dir() else 0}}


# --------------------------------------------------------------------------- Load: details and preview frames

PREVIEW_TTL = 3600            # stream addresses expire after a few hours; refresh hourly
_previews: dict[str, dict] = {}  # url -> {"info", "streams", "at"}
_preview_lock = threading.Lock()


def _preview(url: str) -> dict:
    with _preview_lock:
        p = _previews.get(url)
        if p and time.time() - p["at"] < PREVIEW_TTL:
            return p
    info = clipper.video_info(url)  # no download; refuses live streams with a clear message
    try:
        streams = clipper.stream_urls(info, "high")
    except Exception:
        streams = None
    p = {"info": info, "streams": streams, "at": time.time()}
    with _preview_lock:
        _previews[url] = p
    return p


def _caption_langs(info: dict) -> dict:
    def langs(d):
        return sorted({k.split("-")[0] for k, v in (d or {}).items()
                       if k != "live_chat" and any(t.get("ext") == "json3" for t in v or [])})
    auto = info.get("automatic_captions") or {}
    return {"manual": langs(info.get("subtitles")),
            "spoken": sorted({k[:-5] for k in auto if k.endswith("-orig")}),
            "auto": langs(auto)}


@app.post("/api/preview")
def preview(body: dict = Body(...)):
    url = str(body.get("url") or "").strip()
    if not re.match(r"^https?://\S+$", url, re.I):
        raise HTTPException(400, "Please paste a link that starts with http:// or https://")
    try:
        p = _preview(url)
    except Exception as e:
        raise HTTPException(400, str(e)[:300] or "Could not read that link")
    info, s = p["info"], p["streams"]
    w, h = (s or {}).get("size") or (info.get("width"), info.get("height"))
    return {"title": info.get("title") or "", "duration": info.get("duration") or 0,
            "thumbnail": info.get("thumbnail") or "", "width": w, "height": h,
            "uploader": info.get("uploader") or info.get("channel") or "",
            "captions": _caption_langs(info), "frames": bool(s)}


@app.get("/api/frame")
def frame(url: str, t: float = 0.0):
    """One preview frame as JPEG, read from the stream at time t; only a few hundred KB are fetched."""
    if not re.match(r"^https?://\S+$", url, re.I):
        raise HTTPException(400, "bad link")
    try:
        p = _preview(url)
    except Exception as e:
        raise HTTPException(400, str(e)[:300])
    dur = p["info"].get("duration") or 0
    t = max(0.0, min(float(t), max(0.0, dur - 1))) if dur else max(0.0, float(t))
    folder = JOBS_DIR / "_preview"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(url.encode()).hexdigest()[:16]
    path = folder / f"{key}_{int(t * 10)}.jpg"
    if not path.is_file():
        s = p["streams"]
        if not s:
            raise HTTPException(404, "This site does not allow preview frames")
        cmd = ["ffmpeg", "-v", "error", "-y"] + (["-user_agent", s["user_agent"]] if s["user_agent"] else [])
        cmd += ["-ss", f"{t:.2f}", "-i", s["video"], "-frames:v", "1", "-vf", "scale='min(1280,iw)':-2",
                "-q:v", "3", str(path)]
        r = subprocess.run(cmd, capture_output=True, timeout=60)
        if r.returncode != 0 or not path.is_file():
            with _preview_lock:
                _previews.pop(url, None)  # stale address: next request fetches fresh ones
            raise HTTPException(502, "Could not read a frame; try again")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/facecam")
def facecam(url: str, t: float = 0.0):
    """Suggest the facecam box: the face nearest an edge of the preview frame at time t."""
    frame(url, t)  # makes sure the frame is on disk (and validates the input)
    dur = _preview(url)["info"].get("duration") or 0
    t = max(0.0, min(float(t), max(0.0, dur - 1))) if dur else max(0.0, float(t))
    path = JOBS_DIR / "_preview" / f"{hashlib.sha1(url.encode()).hexdigest()[:16]}_{int(t * 10)}.jpg"
    face = framing.find_facecam(path)
    if not face:
        raise HTTPException(404, "No face found on this frame. Try another moment, or place the box by hand.")
    return face


@app.post("/api/logo")
async def upload_logo(request: Request):
    """A watermark image (a logo, or text the page drew), sent as the raw file.
    Saved as PNG with its transparency, at most 1080 px wide."""
    data = await request.body()
    if not data:
        raise HTTPException(400, "Choose an image file")
    if len(data) > MAX_LOGO_BYTES:
        raise HTTPException(400, "The logo must be smaller than 8 MB")
    LOGOS.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha1(data).hexdigest()[:16] + ".png"
    path = LOGOS / name
    if not path.is_file():
        raw = LOGOS / f"_upload_{uuid.uuid4().hex}"
        try:
            raw.write_bytes(data)
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-frames:v", "1",
                                "-vf", "scale='min(1080,iw)':-1:flags=lanczos,format=rgba", str(path)],
                               capture_output=True, timeout=60)
        finally:
            raw.unlink(missing_ok=True)
        if r.returncode != 0 or not path.is_file():
            path.unlink(missing_ok=True)
            raise HTTPException(400, "That file is not an image MyClipper can read. Use PNG, JPG or WebP.")
    return {"id": name}


@app.get("/api/logo/{name}")
def get_logo(name: str):
    if not captions.IMAGE_ID.fullmatch(name) or not (LOGOS / name).is_file():
        raise HTTPException(404)
    return FileResponse(LOGOS / name, media_type="image/png")


# --------------------------------------------------------------------------- Publish to YouTube / Facebook

@app.get("/api/publish/accounts")
def publish_accounts():
    return publish.accounts()


@app.get("/api/youtube/connect")
def youtube_connect(request: Request):
    """Opens Google's sign-in; Google sends the browser back to /api/youtube/callback on this app."""
    redirect = f"http://127.0.0.1:{request.url.port}/api/youtube/callback"
    try:
        return RedirectResponse(publish.yt_auth_url(redirect))
    except publish.PublishError as e:
        return HTMLResponse(_done_page("YouTube is not set up", str(e)), status_code=400)


def _done_page(title: str, text: str) -> str:
    import html
    return (f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>"
            "<body style='font:16px system-ui;background:#111;color:#eee;display:grid;place-items:center;height:90vh'>"
            f"<div style='max-width:480px'><h1 style='font-size:22px'>{html.escape(title)}</h1>"
            f"<p style='color:#aaa;line-height:1.5'>{html.escape(text)}</p></div></body>")


@app.get("/api/youtube/callback")
def youtube_callback(code: str = "", state: str = "", error: str = ""):
    if error or not code:
        return HTMLResponse(_done_page("YouTube was not connected", error or "Google did not send a sign-in code."))
    try:
        tok = publish.yt_finish_auth(code, state)
    except publish.PublishError as e:
        return HTMLResponse(_done_page("YouTube was not connected", str(e)), status_code=400)
    who = f" as {tok['channel']}" if tok.get("channel") else ""
    return HTMLResponse(_done_page("YouTube connected", f"MyClipper can now upload{who}. Close this tab and go back to MyClipper."))


@app.post("/api/youtube/disconnect")
def youtube_disconnect():
    publish.yt_disconnect()
    return {"ok": True}


@app.post("/api/publish")
def publish_clip(body: dict = Body(...)):
    """Queue a clip for YouTube and/or Facebook. `when`: Unix seconds, or empty for now."""
    job_id, name = str(body.get("job") or ""), str(body.get("file") or "")
    folder = _job_folder(job_id)
    if not re.fullmatch(r"[\w\-]+\.mp4", name) or not (folder / name).is_file():
        raise HTTPException(404, "No such clip")
    clip = {}
    try:
        data = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        clip = next((c for c in data.get("clips", []) if c.get("file") == name), {})
    except (OSError, ValueError):
        pass
    duration = (clip["end"] - clip["start"]) if isinstance(clip.get("end"), (int, float)) and isinstance(clip.get("start"), (int, float)) else None
    publish.start(JOBS_DIR)
    try:
        made = publish.add(job_id, name, body.get("platforms") or [], body.get("title") or clip.get("title") or "",
                           body.get("description") or "", body.get("tags") or clip.get("tags") or [],
                           body.get("when"), duration)
    except publish.PublishError as e:
        raise HTTPException(400, str(e))
    return {"uploads": made}


@app.get("/api/uploads")
def uploads():
    publish.start(JOBS_DIR)
    return {"uploads": publish.listing()}


@app.post("/api/uploads/{upload_id}/retry")
def retry_upload(upload_id: str):
    try:
        return publish.retry(upload_id)
    except publish.PublishError as e:
        raise HTTPException(400, str(e))


@app.delete("/api/uploads/{upload_id}")
def remove_upload(upload_id: str):
    try:
        publish.remove(upload_id)
    except publish.PublishError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


@app.get("/api/mode")
def get_mode():
    return {"mode": clipper.mode_label(clipper.load_env())}


@app.get("/clips/{job_id}/{name}")
def get_clip(job_id: str, name: str):
    if not re.fullmatch(r"[0-9a-f]{12}", job_id) or not re.fullmatch(r"[\w\-]+\.mp4", name):
        raise HTTPException(404)
    folder = (JOBS_DIR / job_id).resolve()
    path = (folder / name).resolve()
    if path.parent != folder or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="video/mp4")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", media_type="text/html")


DEFAULT_PORT = 5817  # an uncommon port, so it does not clash with other local apps (8080, 8000, 3000, 5000)


def pick_port(wanted: int, tries: int = 20) -> int:
    """The wanted port if it is free on 127.0.0.1, else the next free one after it."""
    import socket

    for port in range(wanted, wanted + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit(f"No free port between {wanted} and {wanted + tries - 1}. Set PORT in .env to another number.")


if __name__ == "__main__":
    import webbrowser

    import uvicorn

    env = clipper.load_env()
    try:
        wanted = int(env.get("PORT") or DEFAULT_PORT)
        if not 1024 <= wanted <= 65535:
            raise ValueError
    except ValueError:
        print(f"PORT in .env must be a number from 1024 to 65535; using {DEFAULT_PORT}")
        wanted = DEFAULT_PORT
    port = pick_port(wanted)
    if port != wanted:
        print(f"Port {wanted} is in use by another program; using {port} instead")
    url = f"http://127.0.0.1:{port}"
    print(f"MyClipper running at {url}  (Ctrl+C to stop)")
    print("Mode:", clipper.mode_label(env))
    publish.start(JOBS_DIR)  # carries on with uploads that were queued before a restart
    if "--no-browser" not in sys.argv:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
