"""Publish clips to YouTube Shorts, Facebook Reels and Instagram Reels, now or at a set time.
(Instagram cannot schedule through its API: see upload_instagram for how MyClipper does it.)

The clip is uploaded the moment Publish is pressed. A scheduled time goes with the upload, so YouTube and
Facebook make the clip public at that time by themselves: this PC only has to be on while it uploads.

YouTube: a Google Cloud "Desktop app" OAuth client (client_secret*.json in this folder), connected once in
the browser; the login is kept in youtube_token.json. Facebook: FB_PAGE_ID and FB_PAGE_TOKEN in .env.
Uploads and their status are kept in uploads.json."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import httpx

import clipper

HERE = Path(__file__).resolve().parent
STATE_FILE = HERE / "uploads.json"
TOKEN_FILE = HERE / "youtube_token.json"

PLATFORMS = ("youtube", "facebook", "instagram")
MIN_LEAD = 15 * 60            # a scheduled time must be at least 15 minutes ahead (Facebook needs 10 after upload)
MAX_AHEAD = 75 * 24 * 3600    # Facebook schedules at most about 75 days ahead
FB_MIN_SEC, FB_MAX_SEC = 3, 90  # Facebook Reels length limits
IG_MIN_SEC, IG_MAX_SEC = 3, 900  # Instagram Reels length limits (API)
IG_PREP = 10 * 60             # Instagram cannot schedule: upload this long before the time, post at the time
ACTIVE = ("uploading", "processing", "posting")
CHUNK = 8 * 1024 * 1024

YT_SCOPES = "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly"
YT_AUTH = "https://accounts.google.com/o/oauth2/v2/auth"
YT_TOKEN = "https://oauth2.googleapis.com/token"
YT_UPLOAD = "https://www.googleapis.com/upload/youtube/v3/videos"
YT_API = "https://www.googleapis.com/youtube/v3"


class PublishError(Exception):
    """A message the user can act on."""


def _client(timeout: float = 60) -> httpx.Client:
    """Every request goes through here (tests replace it with a mock transport)."""
    return httpx.Client(timeout=httpx.Timeout(timeout, connect=20), follow_redirects=False)


def _api_error(r: httpx.Response, who: str) -> str:
    try:
        d = r.json()
    except ValueError:
        return f"{who} answered {r.status_code}: {r.text[:200]}"
    err = d.get("error") if isinstance(d, dict) else None
    if isinstance(err, dict):
        reasons = [e.get("reason") for e in err.get("errors") or [] if isinstance(e, dict)]
        if "quotaExceeded" in reasons or "uploadLimitExceeded" in reasons:
            return "YouTube's daily upload limit is used up. Try again tomorrow (the limit resets at midnight Pacific time)."
        msg = err.get("error_user_msg") or err.get("message") or ""
        return f"{who}: {msg}"[:400] if msg else f"{who} answered {r.status_code}"
    if isinstance(err, str):
        return f"{who}: {d.get('error_description') or err}"[:400]
    return f"{who} answered {r.status_code}"


# --------------------------------------------------------------------------- YouTube login

_oauth_pending: dict[str, dict] = {}  # state -> {"verifier", "redirect", "at"}


def yt_client_config() -> dict | None:
    """client_id and client_secret from client_secret*.json (Google's download) or .env."""
    env = clipper.load_env()
    if env.get("YT_CLIENT_ID") and env.get("YT_CLIENT_SECRET"):
        return {"client_id": env["YT_CLIENT_ID"], "client_secret": env["YT_CLIENT_SECRET"]}
    for path in sorted(HERE.glob("client_secret*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        conf = data.get("installed") or data.get("web") or {}
        if conf.get("client_id") and conf.get("client_secret"):
            return {"client_id": conf["client_id"], "client_secret": conf["client_secret"]}
    return None


def _load_token() -> dict | None:
    try:
        return json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _save_token(tok: dict) -> None:
    tmp = TOKEN_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(tok, indent=2), encoding="utf-8")
    os.replace(tmp, TOKEN_FILE)


def yt_auth_url(redirect_uri: str) -> str:
    conf = yt_client_config()
    if not conf:
        raise PublishError("Put the client_secret JSON file from Google Cloud in the MyClipper folder first.")
    state = secrets.token_urlsafe(24)
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    now = time.time()
    for k in [k for k, v in _oauth_pending.items() if now - v["at"] > 900]:
        _oauth_pending.pop(k, None)
    _oauth_pending[state] = {"verifier": verifier, "redirect": redirect_uri, "at": now}
    return YT_AUTH + "?" + urlencode({
        "client_id": conf["client_id"], "redirect_uri": redirect_uri, "response_type": "code",
        "scope": YT_SCOPES, "access_type": "offline", "prompt": "consent", "state": state,
        "code_challenge": challenge, "code_challenge_method": "S256",
    })


def yt_finish_auth(code: str, state: str) -> dict:
    pending = _oauth_pending.pop(state, None)
    conf = yt_client_config()
    if not pending or not conf:
        raise PublishError("This sign-in link has expired. Press Connect YouTube again.")
    with _client() as c:
        r = c.post(YT_TOKEN, data={
            "code": code, "client_id": conf["client_id"], "client_secret": conf["client_secret"],
            "redirect_uri": pending["redirect"], "grant_type": "authorization_code", "code_verifier": pending["verifier"],
        })
    if r.status_code != 200:
        raise PublishError(_api_error(r, "Google"))
    d = r.json()
    if not d.get("refresh_token"):
        raise PublishError("Google did not return a lasting login. Remove MyClipper's access in your Google account and connect again.")
    tok = {"refresh_token": d["refresh_token"], "access_token": d.get("access_token", ""),
           "expires_at": time.time() + int(d.get("expires_in", 3600)) - 60}
    _save_token(tok)
    try:
        tok["channel"] = _yt_channel(tok["access_token"])
        _save_token(tok)
    except Exception:
        pass
    return tok


def _yt_channel(access_token: str) -> str:
    with _client() as c:
        r = c.get(f"{YT_API}/channels", params={"part": "snippet", "mine": "true"},
                  headers={"Authorization": f"Bearer {access_token}"})
    if r.status_code != 200:
        raise PublishError(_api_error(r, "YouTube"))
    items = r.json().get("items") or []
    return items[0]["snippet"]["title"] if items else ""


def yt_access_token() -> str:
    tok, conf = _load_token(), yt_client_config()
    if not tok or not conf:
        raise PublishError("YouTube is not connected. Open Publish and press Connect YouTube.")
    if tok.get("access_token") and time.time() < tok.get("expires_at", 0):
        return tok["access_token"]
    with _client() as c:
        r = c.post(YT_TOKEN, data={"client_id": conf["client_id"], "client_secret": conf["client_secret"],
                                   "refresh_token": tok["refresh_token"], "grant_type": "refresh_token"})
    if r.status_code != 200:
        if r.status_code in (400, 401):
            raise PublishError("The YouTube login has expired or was removed. Press Connect YouTube again. "
                               "(While the Google app is in Testing mode, logins expire after 7 days.)")
        raise PublishError(_api_error(r, "Google"))
    d = r.json()
    tok["access_token"] = d["access_token"]
    tok["expires_at"] = time.time() + int(d.get("expires_in", 3600)) - 60
    _save_token(tok)
    return tok["access_token"]


def yt_disconnect() -> None:
    TOKEN_FILE.unlink(missing_ok=True)


# --------------------------------------------------------------------------- Facebook page

_fb_cache: dict = {}


def fb_config() -> dict | None:
    env = clipper.load_env()
    if env.get("FB_PAGE_ID") and env.get("FB_PAGE_TOKEN"):
        return {"page": env["FB_PAGE_ID"].strip(), "token": env["FB_PAGE_TOKEN"].strip(),
                "version": (env.get("FB_GRAPH_VERSION") or "v23.0").strip()}
    return None


def _graph(conf: dict) -> str:
    return f"https://graph.facebook.com/{conf['version']}"


def fb_page_name(conf: dict) -> str:
    key = (conf["page"], conf["token"])
    hit = _fb_cache.get(key)
    if hit and time.time() - hit[1] < 600:
        return hit[0]
    with _client(20) as c:
        r = c.get(f"{_graph(conf)}/{conf['page']}", params={"fields": "name", "access_token": conf["token"]})
    if r.status_code != 200:
        raise PublishError(_api_error(r, "Facebook"))
    name = r.json().get("name") or conf["page"]
    _fb_cache[key] = (name, time.time())
    return name


def ig_config() -> dict | None:
    """Instagram posts go through the Facebook Page's token to the linked Instagram professional account."""
    conf = fb_config()
    ig = (clipper.load_env().get("IG_USER_ID") or "").strip()
    return {**conf, "ig": ig} if conf and ig else None


def ig_username(conf: dict) -> str:
    key = ("ig", conf["ig"], conf["token"])
    hit = _fb_cache.get(key)
    if hit and time.time() - hit[1] < 600:
        return hit[0]
    with _client(20) as c:
        r = c.get(f"{_graph(conf)}/{conf['ig']}", params={"fields": "username", "access_token": conf["token"]})
    if r.status_code != 200:
        raise PublishError(_api_error(r, "Instagram"))
    name = r.json().get("username") or conf["ig"]
    _fb_cache[key] = (name, time.time())
    return name


def accounts() -> dict:
    """What is set up, for the Publish window."""
    yt = {"ready": bool(yt_client_config()), "connected": False, "channel": ""}
    tok = _load_token()
    if yt["ready"] and tok:
        yt["connected"], yt["channel"] = True, tok.get("channel") or ""
    fb = {"ready": False, "page": "", "error": ""}
    conf = fb_config()
    if conf:
        try:
            fb["page"], fb["ready"] = fb_page_name(conf), True
        except PublishError as e:
            fb["error"] = str(e)
        except httpx.HTTPError:
            fb["error"] = "Could not reach Facebook. Check the internet connection."
    ig = {"ready": False, "username": "", "error": ""}
    conf = ig_config()
    if conf:
        try:
            ig["username"], ig["ready"] = ig_username(conf), True
        except PublishError as e:
            ig["error"] = str(e)
        except httpx.HTTPError:
            ig["error"] = "Could not reach Instagram. Check the internet connection."
    return {"youtube": yt, "facebook": fb, "instagram": ig}


# --------------------------------------------------------------------------- the queue

_lock = threading.Lock()
_wake = threading.Event()
_uploads: list[dict] = []
_worker: threading.Thread | None = None
_clip_root: Path = HERE / "jobs"


def _save() -> None:
    keep = [{k: v for k, v in u.items() if k != "pct"} for u in _uploads]
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(keep, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, STATE_FILE)


def start(clip_root: Path) -> None:
    """Load uploads.json and start the upload thread (once)."""
    global _worker, _clip_root
    _clip_root = Path(clip_root)
    with _lock:
        if _worker:
            return
        try:
            _uploads[:] = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _uploads[:] = []
        changed = False
        for u in _uploads:
            if u.get("status") == "posting":
                u["status"], u["error"] = "error", "MyClipper was closed while posting. Check Instagram before pressing Retry."
                changed = True
            elif u.get("status") in ACTIVE:
                u["status"], u["error"] = "error", "MyClipper was closed during the upload. Press Retry."
                changed = True
        if changed:
            _save()
        _worker = threading.Thread(target=_loop, daemon=True, name="publish")
        _worker.start()
    _wake.set()


def check_when(when, now: float | None = None) -> int | None:
    """None for now, else a Unix time that both sites accept."""
    if when in (None, "", 0):
        return None
    try:
        when = int(float(when))
    except (TypeError, ValueError):
        raise PublishError("The scheduled time is not valid.")
    now = time.time() if now is None else now
    if when < now + MIN_LEAD:
        raise PublishError("Pick a time at least 15 minutes from now, or choose Now.")
    if when > now + MAX_AHEAD:
        raise PublishError("Facebook can schedule at most 75 days ahead. Pick an earlier date.")
    return when


def add(job: str, file: str, platforms: list[str], title: str, description: str, tags: list[str],
        when, duration: float | None = None) -> list[dict]:
    platforms = [p for p in PLATFORMS if p in set(platforms or [])]
    if not platforms:
        raise PublishError("Choose YouTube, Facebook or both.")
    title = " ".join(str(title or "").replace("<", "").replace(">", "").split())[:100]
    if not title:
        raise PublishError("Write a title.")
    description = str(description or "").replace("<", "").replace(">", "")[:4900]
    tags = [str(t).lstrip("#").strip()[:60] for t in (tags or []) if str(t).strip("# ")][:30]
    when = check_when(when)
    if "facebook" in platforms and duration is not None and not FB_MIN_SEC <= duration <= FB_MAX_SEC:
        raise PublishError(f"Facebook Reels must be {FB_MIN_SEC}–{FB_MAX_SEC} seconds; this clip is {duration:.0f} s. "
                           "Untick Facebook or use a shorter clip.")
    if "instagram" in platforms and duration is not None and not IG_MIN_SEC <= duration <= IG_MAX_SEC:
        raise PublishError(f"Instagram Reels must be {IG_MIN_SEC} seconds to 15 minutes; this clip is {duration:.0f} s.")
    if "instagram" in platforms and not ig_config():
        raise PublishError("Instagram is not set up. Add IG_USER_ID (and the Facebook Page settings) to .env and restart MyClipper.")
    if "youtube" in platforms and not (yt_client_config() and _load_token()):
        raise PublishError("YouTube is not connected yet. Press Connect YouTube first.")
    if "facebook" in platforms and not fb_config():
        raise PublishError("Facebook is not set up. Add FB_PAGE_ID and FB_PAGE_TOKEN to .env and restart MyClipper.")
    made = []
    with _lock:
        for p in platforms:
            u = {"id": uuid.uuid4().hex[:12], "job": job, "file": file, "platform": p, "title": title,
                 "description": description, "tags": tags, "when": when, "status": "queued", "error": "",
                 "link": "", "remote_id": "", "note": "", "created": int(time.time())}
            _uploads.append(u)
            made.append(dict(u))
        _save()
    _wake.set()
    return made


def listing(job: str | None = None) -> list[dict]:
    with _lock:
        return [dict(u) for u in _uploads if job is None or u["job"] == job]


def retry(upload_id: str) -> dict:
    with _lock:
        for u in _uploads:
            if u["id"] == upload_id:
                if u["status"] != "error":
                    raise PublishError("Only a failed upload can be retried.")
                late = u.get("when") and u["when"] < time.time() + 11 * 60
                if late and u["platform"] != "instagram":  # Instagram is posted by MyClipper, so late is fine
                    raise PublishError("The scheduled time has passed or is too close. Publish the clip again with a new time.")
                u["status"], u["error"], u["pct"] = "queued", "", 0
                _save()
                _wake.set()
                return dict(u)
    raise PublishError("No such upload.")


def remove(upload_id: str) -> None:
    """Forget an upload in this list (the video on YouTube / Facebook stays)."""
    with _lock:
        for u in _uploads:
            if u["id"] == upload_id:
                if u["status"] in ACTIVE:
                    raise PublishError("This clip is uploading now. Wait for it to finish.")
                _uploads.remove(u)
                _save()
                return
    raise PublishError("No such upload.")


def _set(u: dict, **kw) -> None:
    with _lock:
        u.update(kw)
        if set(kw) - {"pct"}:
            _save()


def _next(now: float | None = None, items: list | None = None):
    """The next thing to do: ("post", u) an Instagram reel whose time has come, ("run", u) an upload, or None.
    Instagram reels scheduled further ahead than IG_PREP wait ("waiting") until shortly before their time."""
    now = time.time() if now is None else now
    items = _uploads if items is None else items
    with _lock:
        for u in items:
            if u["status"] == "ready" and (u.get("when") or 0) <= now:
                return "post", u
        for u in items:
            ig_later = u["platform"] == "instagram" and u.get("when") and u["when"] - now > IG_PREP
            if u["status"] == "queued" and ig_later:
                u["status"] = "waiting"
                _save()
            elif u["status"] == "queued" or (u["status"] == "waiting" and not ig_later):
                return "run", u
    return None


def _loop() -> None:
    while True:
        step = _next()
        if not step:
            _wake.wait(10)  # also the clock for Instagram's scheduled posts
            _wake.clear()
            continue
        action, u = step
        _guard(u, lambda: _post(u) if action == "post" else _run(u))


def _guard(u: dict, fn) -> None:
    try:
        fn()
    except PublishError as e:
        _set(u, status="error", error=str(e))
    except httpx.HTTPError as e:
        _set(u, status="error", error=f"Network problem: {e.__class__.__name__}. Check the internet and press Retry.")
    except Exception as e:  # keep the thread alive whatever happens
        _set(u, status="error", error=(str(e) or e.__class__.__name__)[:300])


def _run(u: dict) -> None:
    path = _clip_root / u["job"] / u["file"]
    _set(u, status="uploading", pct=0, error="")
    if not path.is_file():
        raise PublishError("The clip file is missing (it was deleted).")
    if u["platform"] != "instagram" and u.get("when") and u["when"] < time.time() + 11 * 60:
        raise PublishError("The scheduled time passed before the upload could start. Publish again with a new time.")
    fn = {"youtube": upload_youtube, "facebook": upload_facebook, "instagram": upload_instagram}[u["platform"]]
    result = fn(u, path, lambda f: _set(u, pct=round(100 * f, 1)))
    _set(u, pct=100, error="", **result)


def _post(u: dict) -> None:
    _set(u, status="posting", error="")
    _set(u, **publish_instagram(u))


# --------------------------------------------------------------------------- YouTube upload

def _iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _yt_tags(tags: list[str]) -> list[str]:
    out, total = [], 0
    for t in tags:
        cost = len(t) + (2 if " " in t else 0) + 1
        if total + cost > 480:
            break
        out.append(t)
        total += cost
    return out


def upload_youtube(u: dict, path: Path, progress=lambda f: None) -> dict:
    token = yt_access_token()
    env = clipper.load_env()
    when = u.get("when")
    status = {"privacyStatus": "private" if when else "public", "selfDeclaredMadeForKids": False}
    if when:
        status["publishAt"] = _iso(when)
    description = u["description"]
    if "#shorts" not in (u["title"] + " " + description).lower():
        description = (description + "\n\n#Shorts").strip()
    meta = {"snippet": {"title": u["title"], "description": description, "tags": _yt_tags(u["tags"]),
                        "categoryId": str(env.get("YT_CATEGORY") or "22")},
            "status": status}
    size = path.stat().st_size
    with _client(120) as c:
        r = c.post(YT_UPLOAD, params={"uploadType": "resumable", "part": "snippet,status"},
                   headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=UTF-8",
                            "X-Upload-Content-Type": "video/mp4", "X-Upload-Content-Length": str(size)},
                   content=json.dumps(meta).encode())
        if r.status_code != 200 or not r.headers.get("location"):
            raise PublishError(_api_error(r, "YouTube"))
        session = r.headers["location"]
        sent, fails, video, ask = 0, 0, None, False
        with open(path, "rb") as f:
            while video is None:
                try:
                    if ask:  # after a failure: ask YouTube how much it already has
                        r = c.put(session, content=b"", headers={"Content-Range": f"bytes */{size}"})
                    else:
                        f.seek(sent)
                        data = f.read(CHUNK)
                        r = c.put(session, content=data,
                                  headers={"Content-Range": f"bytes {sent}-{sent + len(data) - 1}/{size}"})
                except httpx.TransportError:
                    r = None
                ask = False
                if r is not None and r.status_code in (200, 201):
                    video = r.json()
                elif r is not None and r.status_code == 308:
                    rng = r.headers.get("range", "")
                    sent = int(rng.rsplit("-", 1)[1]) + 1 if "-" in rng else 0
                    progress(sent / size)
                elif r is None or r.status_code in (500, 502, 503, 504):
                    fails += 1
                    if fails > 6:
                        raise PublishError("The upload to YouTube kept failing. Check the internet and press Retry.")
                    time.sleep(min(30, 2 ** fails))
                    ask = True
                else:
                    raise PublishError(_api_error(r, "YouTube"))
    vid = video.get("id", "")
    got = video.get("status") or {}
    note = ""
    if (when and not got.get("publishAt")) or (not when and got.get("privacyStatus") == "private"):
        note = ("YouTube kept this video private because the Google app is not verified yet. "
                "Make it public (or set the time) in YouTube Studio.")
    return {"status": "scheduled" if when else "published", "remote_id": vid,
            "link": f"https://youtube.com/shorts/{vid}", "note": note}


# --------------------------------------------------------------------------- Facebook Reels upload

def upload_facebook(u: dict, path: Path, progress=lambda f: None) -> dict:
    conf = fb_config()
    if not conf:
        raise PublishError("Facebook is not set up. Add FB_PAGE_ID and FB_PAGE_TOKEN to .env.")
    graph, page, token = _graph(conf), conf["page"], conf["token"]
    size = path.stat().st_size
    with _client(300) as c:
        r = c.post(f"{graph}/{page}/video_reels", data={"upload_phase": "start", "access_token": token})
        if r.status_code != 200 or not r.json().get("video_id"):
            raise PublishError(_api_error(r, "Facebook"))
        vid = r.json()["video_id"]

        def chunks():
            done = 0
            with open(path, "rb") as f:
                while data := f.read(1024 * 1024):
                    done += len(data)
                    progress(0.95 * done / size)
                    yield data

        r = c.post(f"https://rupload.facebook.com/video-upload/{conf['version']}/{vid}", content=chunks(),
                   headers={"Authorization": f"OAuth {token}", "offset": "0", "file_size": str(size),
                            "Content-Length": str(size), "Content-Type": "application/octet-stream"})
        if r.status_code != 200 or not r.json().get("success"):
            raise PublishError(_api_error(r, "Facebook"))
        when = u.get("when")
        if when and when < time.time() + 10 * 60:
            raise PublishError("The scheduled time is now less than 10 minutes away, which Facebook refuses. Publish again with a later time.")
        text = u["title"] + ("\n\n" + u["description"] if u["description"] else "")
        fin = {"upload_phase": "finish", "video_id": vid, "access_token": token, "description": text[:2200],
               "video_state": "SCHEDULED" if when else "PUBLISHED"}
        if when:
            fin["scheduled_publish_time"] = str(when)
        r = c.post(f"{graph}/{page}/video_reels", data=fin)
        if r.status_code != 200 or not r.json().get("success", True):
            raise PublishError(_api_error(r, "Facebook"))
        _set(u, status="processing", remote_id=vid)
        # Facebook checks the video after the upload; wait for its verdict (up to 10 minutes).
        for _ in range(60):
            r = c.get(f"{graph}/{vid}", params={"fields": "status", "access_token": token})
            if r.status_code != 200:
                break
            st = r.json().get("status") or {}
            phases = [st.get(k) or {} for k in ("uploading_phase", "processing_phase", "publishing_phase")]
            bad = next((p for p in phases if p.get("status") == "error"), None)
            if st.get("video_status") == "error" or bad:
                errs = (bad or {}).get("errors") or []
                msg = errs[0].get("message") if errs and isinstance(errs[0], dict) else ""
                raise PublishError("Facebook rejected the video" + (f": {msg}" if msg else ". Check the clip and try again."))
            if (phases[1].get("status") == "complete" or st.get("video_status") == "ready"):
                break
            time.sleep(10)
    return {"status": "scheduled" if when else "published", "remote_id": vid,
            "link": f"https://www.facebook.com/reel/{vid}", "note": ""}


# --------------------------------------------------------------------------- Instagram Reels upload
# Instagram's API cannot schedule: the reel is uploaded IG_PREP before its time (status "ready"), and the
# upload thread posts it when the time comes. MyClipper has to be running then; if it was not, the reel
# is posted as soon as MyClipper starts again, with a note saying it was late.

def upload_instagram(u: dict, path: Path, progress=lambda f: None) -> dict:
    conf = ig_config()
    if not conf:
        raise PublishError("Instagram is not set up. Add IG_USER_ID to .env.")
    graph, token = _graph(conf), conf["token"]
    size = path.stat().st_size
    caption = (u["title"] + ("\n\n" + u["description"] if u["description"] else ""))[:2200]
    with _client(300) as c:
        r = c.post(f"{graph}/{conf['ig']}/media", data={
            "media_type": "REELS", "upload_type": "resumable", "caption": caption,
            "share_to_feed": "true", "access_token": token})
        if r.status_code != 200 or not r.json().get("id"):
            raise PublishError(_api_error(r, "Instagram"))
        cid = r.json()["id"]

        def chunks():
            done = 0
            with open(path, "rb") as f:
                while data := f.read(1024 * 1024):
                    done += len(data)
                    progress(0.95 * done / size)
                    yield data

        r = c.post(f"https://rupload.facebook.com/ig-api-upload/{conf['version']}/{cid}", content=chunks(),
                   headers={"Authorization": f"OAuth {token}", "offset": "0", "file_size": str(size),
                            "Content-Length": str(size), "Content-Type": "application/octet-stream"})
        if r.status_code != 200:
            raise PublishError(_api_error(r, "Instagram"))
        _set(u, status="processing", remote_id=cid)
        for _ in range(90):  # Instagram prepares the video; up to 15 minutes
            r = c.get(f"{graph}/{cid}", params={"fields": "status_code,status", "access_token": token})
            if r.status_code != 200:
                raise PublishError(_api_error(r, "Instagram"))
            d = r.json()
            if d.get("status_code") == "FINISHED":
                break
            if d.get("status_code") in ("ERROR", "EXPIRED"):
                raise PublishError("Instagram rejected the video" + (f": {d['status']}" if d.get("status") else "."))
            time.sleep(10)
        else:
            raise PublishError("Instagram took too long to prepare the video. Press Retry.")
    return {"status": "ready", "remote_id": cid, "prepared": int(time.time())}


def publish_instagram(u: dict) -> dict:
    conf = ig_config()
    if not conf:
        raise PublishError("Instagram is not set up. Add IG_USER_ID to .env.")
    if time.time() - (u.get("prepared") or 0) > 23 * 3600:
        raise PublishError("The uploaded reel expired on Instagram (they last 24 hours). Press Retry to upload it again.")
    graph, token = _graph(conf), conf["token"]
    with _client(120) as c:
        r = c.post(f"{graph}/{conf['ig']}/media_publish", data={"creation_id": u["remote_id"], "access_token": token})
        if r.status_code != 200 or not r.json().get("id"):
            raise PublishError(_api_error(r, "Instagram"))
        media = r.json()["id"]
        link = "https://www.instagram.com/"
        try:
            r = c.get(f"{graph}/{media}", params={"fields": "permalink", "access_token": token})
            link = r.json().get("permalink") or link
        except (httpx.HTTPError, ValueError):
            pass
    note = ""
    if u.get("when") and time.time() - u["when"] > 120:
        note = (f"Posted late, at {time.strftime('%d %b %H:%M')}: MyClipper was not open at the scheduled time.")
    return {"status": "published", "remote_id": media, "link": link, "note": note}
