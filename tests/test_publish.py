"""Publishing to YouTube Shorts and Facebook Reels, with both sites faked (no network)."""
import json
import shutil
import time
import unittest
from urllib.parse import parse_qs

import httpx
from fastapi.testclient import TestClient

from common import TMP
import app as server
import publish

ROOT = TMP / "publish"
JOB = "abcdef123456"


class FakeSites:
    """Answers like YouTube's resumable upload and Facebook's Reels upload."""

    def __init__(self, yt_status=None):
        self.calls, self.yt_meta, self.yt_bytes, self.fb_bytes, self.fb_finish = [], None, b"", b"", None
        self.yt_status = yt_status

    def __call__(self, req: httpx.Request) -> httpx.Response:
        url, body = str(req.url), req.read()
        self.calls.append((req.method, url))
        if url.startswith(publish.YT_UPLOAD):
            self.yt_meta = json.loads(body)
            return httpx.Response(200, headers={"Location": "https://upload.example/session1"})
        if url.startswith("https://upload.example/session1"):
            if body:
                self.yt_bytes += body
            rng = req.headers["content-range"]
            total = int(rng.rsplit("/", 1)[1])
            if len(self.yt_bytes) < total:
                return httpx.Response(308, headers={"Range": f"bytes=0-{len(self.yt_bytes) - 1}"})
            status = self.yt_status if self.yt_status is not None else self.yt_meta["status"]
            return httpx.Response(200, json={"id": "YT123", "status": status})
        if url.startswith("https://rupload.facebook.com/video-upload/"):
            assert req.headers["authorization"] == "OAuth PAGETOKEN"
            assert req.headers["offset"] == "0"
            self.fb_bytes = body
            return httpx.Response(200, json={"success": True})
        if "/video_reels" in url:
            form = {k: v[0] for k, v in parse_qs(body.decode()).items()}
            if form["upload_phase"] == "start":
                return httpx.Response(200, json={"video_id": "FB987", "upload_url": "x"})
            self.fb_finish = form
            return httpx.Response(200, json={"success": True})
        if url.startswith("https://rupload.facebook.com/ig-api-upload/"):
            assert req.headers["authorization"] == "OAuth PAGETOKEN"
            self.ig_bytes = body
            return httpx.Response(200, json={"success": True, "message": "Upload successful."})
        if "/IG555/media_publish" in url:
            self.ig_published = {k: v[0] for k, v in parse_qs(body.decode()).items()}
            return httpx.Response(200, json={"id": "MEDIA1"})
        if "/IG555/media" in url:
            self.ig_container = {k: v[0] for k, v in parse_qs(body.decode()).items()}
            return httpx.Response(200, json={"id": "CONT1", "uri": "x"})
        if "/IG555" in url:
            return httpx.Response(200, json={"username": "my_insta", "id": "IG555"})
        if "/CONT1" in url:
            return httpx.Response(200, json={"status_code": "FINISHED", "id": "CONT1"})
        if "/MEDIA1" in url:
            return httpx.Response(200, json={"permalink": "https://www.instagram.com/reel/abc/"})
        if "/FB987" in url:
            return httpx.Response(200, json={"status": {"video_status": "processing",
                                                        "processing_phase": {"status": "complete"}}})
        if url.startswith(publish.YT_TOKEN):
            return httpx.Response(200, json={"access_token": "NEWTOKEN", "expires_in": 3600})
        if "graph.facebook.com" in url:
            return httpx.Response(200, json={"name": "My Page", "id": "PAGE1"})
        return httpx.Response(404, json={"error": {"message": f"unexpected {url}"}})


class PublishTests(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(ROOT, ignore_errors=True)
        (ROOT / JOB).mkdir(parents=True)
        self.clip = ROOT / JOB / "clip_01.mp4"
        self.clip.write_bytes(bytes(range(256)) * 100)  # 25,600 bytes
        (ROOT / JOB / "result.json").write_text(json.dumps({"clips": [
            {"file": "clip_01.mp4", "title": "Big moment", "start": 10.0, "end": 50.0, "tags": ["#shorts", "#GTA6"]},
            {"file": "clip_02.mp4", "title": "Long one", "start": 0.0, "end": 120.0, "tags": []}]}), encoding="utf-8")
        (ROOT / JOB / "clip_02.mp4").write_bytes(b"x" * 100)
        self.saved = {k: getattr(publish, k) for k in ("STATE_FILE", "TOKEN_FILE", "_client", "CHUNK", "yt_client_config")}
        self.saved_env, self.saved_sleep = publish.clipper.load_env, publish.time.sleep
        self.saved_jobs = server.JOBS_DIR
        publish.STATE_FILE, publish.TOKEN_FILE = ROOT / "uploads.json", ROOT / "youtube_token.json"
        publish.CHUNK = 10_000
        self.env = {"FB_PAGE_ID": "PAGE1", "FB_PAGE_TOKEN": "PAGETOKEN", "IG_USER_ID": "IG555"}
        publish.clipper.load_env = lambda path=None: dict(self.env)
        publish.yt_client_config = lambda: {"client_id": "cid", "client_secret": "sec"}
        publish.time.sleep = lambda s: None
        publish.TOKEN_FILE.write_text(json.dumps({"refresh_token": "R", "access_token": "A",
                                                  "expires_at": time.time() + 3000, "channel": "My Channel"}))
        self.sites = FakeSites()
        publish._client = lambda timeout=60: httpx.Client(transport=httpx.MockTransport(self.sites))
        publish._fb_cache.clear()
        server.JOBS_DIR = ROOT

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(publish, k, v)
        publish.clipper.load_env, publish.time.sleep = self.saved_env, self.saved_sleep
        server.JOBS_DIR = self.saved_jobs

    def entry(self, when=None, platform="youtube"):
        return {"id": "u1", "platform": platform, "title": "Big moment", "description": "Watch this #GTA6",
                "tags": ["shorts", "GTA6"], "when": when}

    # ---- time rules
    def test_when_rules(self):
        now = 1_000_000
        self.assertIsNone(publish.check_when(None, now))
        self.assertEqual(publish.check_when(now + 3600, now), now + 3600)
        with self.assertRaises(publish.PublishError):
            publish.check_when(now + 60, now)          # too soon
        with self.assertRaises(publish.PublishError):
            publish.check_when(now + 80 * 86400, now)  # too far ahead

    # ---- YouTube
    def test_youtube_scheduled_upload_sends_whole_file_and_publish_time(self):
        when = int(time.time()) + 86400
        res = publish.upload_youtube(self.entry(when), self.clip)
        self.assertEqual(self.sites.yt_bytes, self.clip.read_bytes())  # all chunks, in order
        st = self.sites.yt_meta["status"]
        self.assertEqual(st["privacyStatus"], "private")
        self.assertEqual(st["publishAt"], publish._iso(when))
        self.assertIn("#Shorts", self.sites.yt_meta["snippet"]["description"])
        self.assertEqual(self.sites.yt_meta["snippet"]["tags"], ["shorts", "GTA6"])
        self.assertEqual(res["status"], "scheduled")
        self.assertEqual(res["link"], "https://youtube.com/shorts/YT123")
        self.assertEqual(res["note"], "")

    def test_youtube_now_is_public_and_warns_when_locked_private(self):
        res = publish.upload_youtube(self.entry(None), self.clip)
        self.assertEqual(self.sites.yt_meta["status"]["privacyStatus"], "public")
        self.assertEqual(res["status"], "published")
        self.sites = FakeSites(yt_status={"privacyStatus": "private"})  # unverified Google app
        res = publish.upload_youtube(self.entry(None), self.clip)
        self.assertIn("not verified", res["note"])

    def test_youtube_expired_token_is_refreshed(self):
        publish.TOKEN_FILE.write_text(json.dumps({"refresh_token": "R", "access_token": "OLD", "expires_at": 0}))
        self.assertEqual(publish.yt_access_token(), "NEWTOKEN")

    # ---- Facebook
    def test_facebook_scheduled_reel(self):
        when = int(time.time()) + 86400
        u = self.entry(when, "facebook")
        res = publish.upload_facebook(u, self.clip)
        self.assertEqual(self.sites.fb_bytes, self.clip.read_bytes())
        fin = self.sites.fb_finish
        self.assertEqual(fin["video_state"], "SCHEDULED")
        self.assertEqual(fin["scheduled_publish_time"], str(when))
        self.assertTrue(fin["description"].startswith("Big moment"))
        self.assertEqual(res["status"], "scheduled")
        self.assertEqual(res["link"], "https://www.facebook.com/reel/FB987")

    def test_facebook_now(self):
        publish.upload_facebook(self.entry(None, "facebook"), self.clip)
        self.assertEqual(self.sites.fb_finish["video_state"], "PUBLISHED")
        self.assertNotIn("scheduled_publish_time", self.sites.fb_finish)

    # ---- Instagram
    def test_instagram_upload_then_post(self):
        u = self.entry(None, "instagram")
        res = publish.upload_instagram(u, self.clip)
        self.assertEqual(self.sites.ig_bytes, self.clip.read_bytes())
        self.assertEqual(self.sites.ig_container["media_type"], "REELS")
        self.assertEqual(self.sites.ig_container["upload_type"], "resumable")
        self.assertTrue(self.sites.ig_container["caption"].startswith("Big moment"))
        self.assertEqual((res["status"], res["remote_id"]), ("ready", "CONT1"))
        u.update(res)
        out = publish.publish_instagram(u)
        self.assertEqual(self.sites.ig_published["creation_id"], "CONT1")
        self.assertEqual(out["status"], "published")
        self.assertEqual(out["link"], "https://www.instagram.com/reel/abc/")
        self.assertEqual(out["note"], "")
        u["when"] = int(time.time()) - 3600  # MyClipper was closed at the time
        self.assertIn("late", publish.publish_instagram(u)["note"])

    def test_instagram_schedule_waits_then_uploads_then_posts(self):
        now = 1_000_000
        ig = {"id": "i1", "platform": "instagram", "status": "queued", "when": now + 3600}
        yt = {"id": "y1", "platform": "youtube", "status": "queued", "when": now + 3600}
        items = [ig, yt]
        self.assertEqual(publish._next(now, items), ("run", yt))         # YouTube uploads at once
        self.assertEqual(ig["status"], "waiting")                        # Instagram waits for its time
        yt["status"] = "scheduled"
        self.assertIsNone(publish._next(now, items))
        self.assertEqual(publish._next(now + 3600 - 300, items), ("run", ig))   # 5 min before: upload
        ig["status"] = "ready"
        self.assertIsNone(publish._next(now + 3600 - 60, items))         # uploaded, not time yet
        self.assertEqual(publish._next(now + 3600, items), ("post", ig))  # time: post

    # ---- queue rules
    def test_add_checks(self):
        with self.assertRaises(publish.PublishError):
            publish.add(JOB, "clip_01.mp4", [], "t", "", [], None)
        with self.assertRaisesRegex(publish.PublishError, "90"):
            publish.add(JOB, "clip_02.mp4", ["facebook"], "t", "", [], None, duration=120)
        self.env = {}
        with self.assertRaisesRegex(publish.PublishError, "FB_PAGE_ID"):
            publish.add(JOB, "clip_01.mp4", ["facebook"], "t", "", [], None, duration=40)

    # ---- through the API, with the upload thread
    def test_api_publish_both_then_scheduled(self):
        client = TestClient(server.app)
        acc = client.get("/api/publish/accounts").json()
        self.assertEqual(acc["youtube"]["channel"], "My Channel")
        self.assertEqual(acc["facebook"]["page"], "My Page")
        r = client.post("/api/publish", json={"job": JOB, "file": "clip_02.mp4", "platforms": ["facebook"]})
        self.assertEqual(r.status_code, 400)  # 120 s is too long for Reels
        when = int(time.time()) + 7200
        r = client.post("/api/publish", json={"job": JOB, "file": "clip_01.mp4", "platforms": ["youtube", "facebook"],
                                              "title": "Big moment", "description": "#GTA6", "when": when})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(r.json()["uploads"]), 2)
        deadline = time.time() + 20
        while time.time() < deadline:
            ups = [u for u in client.get("/api/uploads").json()["uploads"] if u["job"] == JOB]
            if all(u["status"] in ("scheduled", "error") for u in ups):
                break
            time.sleep(0.1)
        self.assertEqual({u["platform"]: u["status"] for u in ups}, {"youtube": "scheduled", "facebook": "scheduled"},
                         [u.get("error") for u in ups])
        saved = json.loads(publish.STATE_FILE.read_text(encoding="utf-8"))
        self.assertTrue(all(u["status"] == "scheduled" for u in saved))
        for u in ups:
            self.assertEqual(client.delete(f"/api/uploads/{u['id']}").status_code, 200)

    def test_api_instagram_now_is_posted(self):
        client = TestClient(server.app)
        self.assertEqual(client.get("/api/publish/accounts").json()["instagram"]["username"], "my_insta")
        r = client.post("/api/publish", json={"job": JOB, "file": "clip_01.mp4", "platforms": ["instagram"],
                                              "title": "Big moment", "when": None})
        self.assertEqual(r.status_code, 200, r.text)
        uid = r.json()["uploads"][0]["id"]
        deadline = time.time() + 20
        while time.time() < deadline:
            u = next(x for x in client.get("/api/uploads").json()["uploads"] if x["id"] == uid)
            if u["status"] in ("published", "error"):
                break
            time.sleep(0.1)
        self.assertEqual(u["status"], "published", u.get("error"))
        self.assertEqual(u["link"], "https://www.instagram.com/reel/abc/")
        client.delete(f"/api/uploads/{uid}")


if __name__ == "__main__":
    unittest.main()
