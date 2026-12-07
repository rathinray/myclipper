"""Timestamps, title choices and hashtags, per-clip render progress, and Stop."""
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fastapi.testclient import TestClient

from common import TMP, clipper, is_playable, make_video, make_words, stub_download, words_to_json3
import app as server

VIDEO = make_video(TMP / "plain90.mp4", duration=90)
CAPS = words_to_json3(make_words(90), TMP / "controls90.json3")
STAMPS = """2:57 - Halloo 👋
0:20 - Strip club 🪩
1:00 - Dekh rhy ho 🌚
1:11:54 - Dhoom Machaa Leyyy 🔥
not a timestamp"""


class Timestamps(unittest.TestCase):
    def test_parse(self):
        got = clipper.parse_timestamps(STAMPS + "\n[4:05] bracketed\n5:00 no dash")
        self.assertEqual([(s["t"], s["label"]) for s in got],
                         [(177.0, "Halloo 👋"), (20.0, "Strip club 🪩"), (60.0, "Dekh rhy ho 🌚"),
                          (4314.0, "Dhoom Machaa Leyyy 🔥"), (245.0, "bracketed"), (300.0, "no dash")])

    def test_job_from_timestamps(self):
        orig = clipper.download
        clipper.download = stub_download(VIDEO, CAPS)
        renders = []
        try:
            out = TMP / "ts-job"
            res = clipper.process("https://example.com/v", out, 3, 10, 20, env={},
                                  timestamps=clipper.parse_timestamps(STAMPS),
                                  render_progress=lambda i, n, f, label: renders.append((i, n, round(f, 2), label)))
        finally:
            clipper.download = orig
        self.assertEqual(res["mode"], "Your timestamps")
        clips = res["clips"]
        self.assertEqual([c["titles"]["label"] for c in clips], ["Strip club 🪩", "Dekh rhy ho 🌚"])  # 2:57 is past 1:30
        self.assertEqual([c["title"] for c in clips], ["Strip club 🪩", "Dekh rhy ho 🌚"])
        self.assertAlmostEqual(clips[0]["start"], 15.0, delta=0.01)   # 5 s before 0:20
        self.assertAlmostEqual(clips[1]["start"], 55.0, delta=0.01)
        for c in clips:
            self.assertTrue(16 <= c["end"] - c["start"] <= 24, c)       # about Longest = 20 s, ending on a sentence
            self.assertTrue(is_playable(out / c["file"]))
            self.assertIn("#shorts", c["tags"])
        # progress per clip goes 0 -> 1, never backwards
        for i in (1, 2):
            fr = [f for (k, n, f, _) in renders if k == i]
            self.assertEqual((fr[0], fr[-1]), (0.0, 1.0))
            self.assertEqual(fr, sorted(fr))


class Titles(unittest.TestCase):
    def test_offline_hinglish_from_hindi_and_english_from_english(self):
        hindi = [{"w": w, "s": i, "e": i + 0.5} for i, w in enumerate("अरे भाई क्या हाल है आज".split())]
        t = clipper.make_titles(hindi, "", "GTA 6 Story", "CarryisLive", "hi", {}, 1)
        self.assertEqual((t["choice"], t["titles"]["hinglish"]), ("hinglish", "Are bhai kya haal hai aaj"))
        self.assertNotIn("en", t["titles"])  # English needs an AI key for a Hindi video
        self.assertIn("#CarryisLive", t["tags"])
        self.assertIn("#hinglish", t["tags"])
        en = clipper.make_titles(make_words(10), "", "Talk", "", "en", {}, 2)
        self.assertEqual(en["choice"], "en")
        self.assertNotIn("hinglish", en["titles"])
        label = clipper.make_titles([], "Red Hulk 🛑", "x", "", "hi", {}, 3)
        self.assertEqual((label["choice"], label["titles"]["label"]), ("label", "Red Hulk 🛑"))

    def test_ai_titles_and_hashtags(self):
        clipper._ai_off = False  # a rejected key in an earlier direct call must not leak in
        class AI(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                body = json.dumps({"en": "He lost the car again", "hinglish": "फिर से गाड़ी गई भाई",
                                   "hashtags": ["#GTA6", "gaming", "#carry minati", "#GTA6"]}, ensure_ascii=False)
                data = json.dumps({"choices": [{"message": {"content": body}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), AI)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        saved = dict(clipper.PROVIDERS)
        clipper.PROVIDERS["groq"] = (f"http://127.0.0.1:{httpd.server_port}/v1/chat/completions", "m")
        try:
            hindi = [{"w": w, "s": i, "e": i + 0.5} for i, w in enumerate("अरे भाई गाड़ी".split())]
            t = clipper.make_titles(hindi, "", "GTA", "", "hi", {"LLM_PROVIDER": "groq", "LLM_API_KEY": "gsk_x"}, 1)
        finally:
            httpd.shutdown()
            clipper.PROVIDERS.clear()
            clipper.PROVIDERS.update(saved)
        self.assertEqual(t["titles"]["en"], "He lost the car again")
        self.assertEqual(t["titles"]["hinglish"], "Phir se gadi gai bhai")  # Devanagari from the AI is romanised
        self.assertEqual(t["tags"], ["#shorts", "#GTA6", "#gaming", "#carryminati"])


def wait(client, job_id, cond, timeout=240):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if cond(job):
            return job
        time.sleep(0.2)
    raise AssertionError(f"timed out: {job['status']} {job['stage']}")


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = (clipper.download, clipper.ENV_FILE, server.JOBS_DIR)
        clipper.download = stub_download(VIDEO, CAPS)
        clipper.ENV_FILE = TMP / "no-such.env"
        server.JOBS_DIR = TMP / "jobs-controls"
        cls.client = TestClient(server.app)

    @classmethod
    def tearDownClass(cls):
        clipper.download, clipper.ENV_FILE, server.JOBS_DIR = cls.saved

    def test_bad_timestamps(self):
        r = self.client.post("/api/jobs", json={"url": "https://x.com/v", "timestamps": "hello\nworld"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.client.post("/api/jobs/nope/stop").status_code, 404)

    def test_choose_title_and_render_list(self):
        r = self.client.post("/api/jobs", json={"url": "https://x.com/v", "min_len": 10, "max_len": 15,
                                                "timestamps": "0:30 - Gaadi chori 🚗\n1:00 - Red Hulk"})
        jid = r.json()["id"]
        job = wait(self.client, jid, lambda j: j["status"] != "running")
        self.assertEqual(job["status"], "done", job["log"])
        self.assertEqual([(x["n"], x["pct"], x["status"]) for x in job["renders"]], [(1, 100.0, "done"), (2, 100.0, "done")])
        clip = job["result"]["clips"][0]
        self.assertEqual(clip["choice"], "label")
        other = next(k for k in clip["titles"] if k != "label")
        r = self.client.post(f"/api/jobs/{jid}/clips/{clip['file']}/title", json={"choice": other})
        self.assertEqual(r.status_code, 200, r.text)
        saved = json.loads((server.JOBS_DIR / jid / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["clips"][0]["choice"], other)
        self.assertEqual(self.client.post(f"/api/jobs/{jid}/clips/{clip['file']}/title",
                                          json={"choice": "nope"}).status_code, 400)

    def test_stop_during_render_keeps_finished_clips_only(self):
        r = self.client.post("/api/jobs", json={"url": "https://x.com/v", "min_len": 20, "max_len": 30,
                                                "quality": "best", "timestamps": "0:10 - one\n0:50 - two"})
        jid = r.json()["id"]
        # wait until clip 1 is done and clip 2 is part-way through rendering, then stop
        wait(self.client, jid, lambda j: any(x["n"] == 2 and 0 < x["pct"] < 100 for x in j["renders"])
             or j["status"] != "running")
        t0 = time.time()
        self.assertEqual(self.client.post(f"/api/jobs/{jid}/stop").json()["status"], "running")
        job = wait(self.client, jid, lambda j: j["status"] != "running", timeout=30)
        self.assertLess(time.time() - t0, 10, "stop took too long")
        self.assertEqual(job["status"], "stopped", job["log"])
        self.assertIsNone(job["error"])
        folder = server.JOBS_DIR / jid
        self.assertEqual(sorted(f.name for f in folder.glob("clip_*.mp4")), ["clip_01.mp4"])  # no half clip
        self.assertTrue(is_playable(folder / "clip_01.mp4"))
        self.assertFalse((folder / "work").exists())
        saved = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        self.assertTrue(saved["stopped"])
        lib = {j["id"]: j for j in self.client.get("/api/library").json()["jobs"]}
        self.assertEqual(lib[jid]["status"], "stopped")


if __name__ == "__main__":
    unittest.main(verbosity=2)
