"""Phase 5.3: the app must finish with `count` playable clips whatever happens to the AI.

Every case goes through the real HTTP API and fails if the job raises or ends in status "error".
"""
import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fastapi.testclient import TestClient

from common import TMP, clipper, is_playable, make_video, make_words, stub_download, words_to_json3
import app as server

VIDEO = make_video(TMP / "plain90.mp4", duration=90)
CAPS = words_to_json3(make_words(90), TMP / "plain90.json3")
COUNT = 3


class FakeAI(BaseHTTPRequestHandler):
    """Plays a cloud chat endpoint. `script` is a list of (status, body) answers; the last one repeats."""
    script: list = []
    calls = 0

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        i = min(FakeAI.calls, len(FakeAI.script) - 1)
        FakeAI.calls += 1
        status, body = FakeAI.script[i]
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def chat_reply(content: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


class NoKey(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = (clipper.download, clipper.ENV_FILE, dict(clipper.PROVIDERS), clipper.OLLAMA_URL,
                     server.JOBS_DIR, urllib.request.urlopen, clipper.time.sleep)
        clipper.download = stub_download(VIDEO, CAPS)
        server.JOBS_DIR = TMP / "jobs-nokey"
        clipper.time.sleep = lambda s: None  # don't really wait on 429 back-off
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeAI)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.fake_url = f"http://127.0.0.1:{cls.httpd.server_port}/v1/chat/completions"
        cls.client = TestClient(server.app)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        (clipper.download, clipper.ENV_FILE, providers, clipper.OLLAMA_URL,
         server.JOBS_DIR, urllib.request.urlopen, clipper.time.sleep) = cls.saved
        clipper.PROVIDERS.clear()
        clipper.PROVIDERS.update(providers)

    def setUp(self):
        clipper.PROVIDERS.update(self.saved[2])
        urllib.request.urlopen = self.saved[5]
        FakeAI.calls = 0

    def env_file(self, text: str | None) -> None:
        path = TMP / f"{self.id().rsplit('.', 1)[-1]}.env"
        if text is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(text, encoding="utf-8")
        clipper.ENV_FILE = path

    def run_job(self, expect_mode="Local scoring"):
        """Start a job through the API; it must end 'done' with COUNT playable clips."""
        r = self.client.post("/api/jobs", json={"url": "https://www.youtube.com/watch?v=abc",
                                                "count": COUNT, "min_len": 10, "max_len": 20})
        self.assertEqual(r.status_code, 200, r.text)
        job_id = r.json()["id"]
        deadline = time.time() + 300
        while (job := self.client.get(f"/api/jobs/{job_id}").json())["status"] == "running":
            self.assertLess(time.time(), deadline, "job hung")
            time.sleep(0.5)
        log = "\n".join(job["log"])
        self.assertEqual(job["status"], "done", f"job error: {job['error']}\n{log}")
        self.assertIsNone(job["error"])
        clips = job["result"]["clips"]
        self.assertEqual(len(clips), COUNT, log)
        for c in clips:
            self.assertTrue(is_playable(server.JOBS_DIR / job_id / c["file"]), c)
        self.assertEqual(job["result"]["mode"], expect_mode, log)
        self.assertNotRegex(log.lower(), r"api key|unauthori[sz]ed|traceback")
        return job, log

    # ---- required no-key cases -------------------------------------------------

    def test_env_file_missing(self):
        self.env_file(None)
        self.assertEqual(self.client.get("/api/mode").json()["mode"], "Local scoring")
        _, log = self.run_job()
        self.assertIn("Using local scoring (no AI key)", log)

    def test_empty_key(self):
        self.env_file("LLM_PROVIDER=groq\nLLM_API_KEY=\nWHISPER_MODEL=base\n")
        self.assertEqual(self.client.get("/api/mode").json()["mode"], "Local scoring")
        _, log = self.run_job()
        self.assertIn("Using local scoring (no AI key)", log)

    def test_provider_none_with_key(self):
        self.env_file("LLM_PROVIDER=none\nLLM_API_KEY=gsk_something\n")
        _, log = self.run_job()
        self.assertIn("Using local scoring (no AI key)", log)

    def test_wrong_key_401(self):
        clipper.PROVIDERS["groq"] = (self.fake_url, "llama-3.3-70b-versatile")
        FakeAI.script = [(401, {"error": {"message": "Invalid API Key"}})]
        self.env_file("LLM_PROVIDER=groq\nLLM_API_KEY=gsk_wrong\n")
        self.assertEqual(self.client.get("/api/mode").json()["mode"], "AI: groq")
        _, log = self.run_job()
        self.assertEqual(FakeAI.calls, 1)  # one window, no retry on 401
        self.assertIn("Using local scoring (AI unavailable)", log)

    def test_ai_host_unreachable(self):
        """Network cut for the AI host: every connection to it fails."""
        real = self.saved[5]

        def cut(req, *a, **k):
            host = urllib.request.urlparse(req.full_url if hasattr(req, "full_url") else req).hostname
            if host in ("api.groq.com", "generativelanguage.googleapis.com"):
                raise urllib.error.URLError("getaddrinfo failed")
            return real(req, *a, **k)

        urllib.request.urlopen = cut
        self.env_file("LLM_PROVIDER=gemini\nLLM_API_KEY=AIza-test\n")
        _, log = self.run_job()
        self.assertIn("getaddrinfo failed", log)
        self.assertIn("Using local scoring (AI unavailable)", log)

    def test_ai_port_closed(self):
        clipper.PROVIDERS["groq"] = (f"http://127.0.0.1:{free_port()}/v1/chat/completions", "m")
        self.env_file("LLM_PROVIDER=groq\nLLM_API_KEY=gsk_x\n")
        _, log = self.run_job()
        self.assertIn("Using local scoring (AI unavailable)", log)

    def test_ollama_not_running(self):
        clipper.OLLAMA_URL = f"http://127.0.0.1:{free_port()}"
        self.env_file("LLM_PROVIDER=ollama\n")
        _, log = self.run_job()
        self.assertIn("Ollama is not running", log)

    def test_ai_returns_garbage(self):
        clipper.PROVIDERS["groq"] = (self.fake_url, "m")
        FakeAI.script = [(200, chat_reply("Sure! Here are some great clips: none, sorry."))]
        self.env_file("LLM_PROVIDER=groq\nLLM_API_KEY=gsk_x\n")
        self.run_job()

    # ---- the AI path itself ----------------------------------------------------

    def test_ai_success_after_429(self):
        clipper.PROVIDERS["groq"] = (self.fake_url, "m")
        clips = {"clips": [
            {"start": 5, "end": 20, "title": "First AI pick", "hook": "h1", "score": 90},
            {"start": 40, "end": 55, "title": "Second AI pick", "hook": "h2", "score": 80},
            {"start": 45, "end": 60, "title": "Overlaps second", "hook": "x", "score": 70},
            {"start": 70, "end": 86, "title": "Third AI pick", "hook": "h3", "score": "60"},
        ]}
        FakeAI.script = [(429, {}), (429, {}), (200, chat_reply("```json\n" + json.dumps(clips) + "\n```"))]
        self.env_file("LLM_PROVIDER=groq\nLLM_API_KEY=gsk_x\n")
        job, log = self.run_job(expect_mode="AI: groq")
        self.assertEqual(FakeAI.calls, 3 + 3)  # 429, 429, the picks; then one titles + hashtags call per clip
        self.assertEqual(log.count("AI rate limited"), 2)
        clips = job["result"]["clips"]
        self.assertEqual([c["titles"]["en"] for c in clips], ["First AI pick", "Second AI pick", "Third AI pick"])
        # the AI's hook line is offered as a title too, and is the default when you gave no label
        self.assertEqual([(c["choice"], c["title"]) for c in clips], [("hook", "H1"), ("hook", "H2"), ("hook", "H3")])

    def test_ai_too_few_clips_topped_up_locally(self):
        clipper.PROVIDERS["groq"] = (self.fake_url, "m")
        FakeAI.script = [(200, chat_reply(json.dumps(
            {"clips": [{"start": 30, "end": 45, "title": "Only one", "hook": "h", "score": 50}]})))]
        self.env_file("LLM_PROVIDER=groq\nLLM_API_KEY=gsk_x\n")
        job, log = self.run_job(expect_mode="AI: groq")
        self.assertIn("Only one", [c["titles"].get("en") for c in job["result"]["clips"]])
        self.assertIn("with local scoring", log)


class RealWrongKey(unittest.TestCase):
    """Real request to Groq with a made-up key (skipped when offline)."""

    def test_groq_rejects_fake_key_and_we_fall_back(self):
        try:
            socket.create_connection(("api.groq.com", 443), timeout=5).close()
        except OSError:
            self.skipTest("no network to api.groq.com")
        words = make_words(90)
        cands = clipper.ai_candidates(words, "t", "groq", {"LLM_API_KEY": "gsk_definitely_wrong"}, 3, 10, 20,
                                      log=lambda m: self.log.append(m))
        self.assertIsNone(cands)
        self.assertTrue(any("HTTP 401" in m or "HTTP 403" in m for m in self.log), self.log)
        clips, mode = clipper.pick_moments(words, VIDEO, 90.0, "t",
                                           {"LLM_PROVIDER": "groq", "LLM_API_KEY": "gsk_definitely_wrong"},
                                           3, 10, 20)
        self.assertEqual((len(clips), mode), (3, "Local scoring"))

    def setUp(self):
        self.log = []


if __name__ == "__main__":
    unittest.main(verbosity=2)
