"""Phase 5.2: whole pipeline with the download stubbed, then the HTTP API via TestClient."""
import shutil
import time
import unittest

from fastapi.testclient import TestClient

from common import TMP, clipper, is_playable, make_video, make_words, stub_download, words_to_json3
import app as server

VIDEO = make_video(TMP / "plain90.mp4", duration=90)
CAPS = words_to_json3(make_words(90, extra={30: "wow!", 62: "no", 62.5: "way"}), TMP / "plain90.json3")


def wait_for(client, job_id, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] != "running":
            return job
        time.sleep(0.5)
    raise AssertionError("job did not finish in time")


class Pipeline(unittest.TestCase):
    def test_process_with_stubbed_download(self):
        orig = clipper.download
        clipper.download = stub_download(VIDEO, CAPS)
        try:
            out = TMP / "pipeline"
            shutil.rmtree(out, ignore_errors=True)
            stages = []
            res = clipper.process("https://example.com/v", out, count=3, min_len=10, max_len=20,
                                  progress=lambda s, p: stages.append((s, p)), env={})
        finally:
            clipper.download = orig
        self.assertEqual(res["source_title"], "Test video")
        self.assertEqual(res["mode"], "Local scoring")
        self.assertEqual(len(res["clips"]), 3)
        for c in res["clips"]:
            self.assertTrue(is_playable(out / c["file"]), c)
            self.assertTrue(8 <= c["end"] - c["start"] <= 20, c)
            self.assertTrue(c["title"] and c["hook"])
        self.assertEqual(stages[-1], ("Done", 100))
        self.assertEqual([p for _, p in stages], sorted(p for _, p in stages))  # never goes backwards
        self.assertFalse((out / "work").exists())  # source cleaned up


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orig_download, cls.orig_env, cls.orig_jobs = clipper.download, clipper.ENV_FILE, server.JOBS_DIR
        clipper.download = stub_download(VIDEO, CAPS)
        clipper.ENV_FILE = TMP / "no-such.env"
        server.JOBS_DIR = TMP / "jobs"
        cls.client = TestClient(server.app)

    @classmethod
    def tearDownClass(cls):
        clipper.download, clipper.ENV_FILE, server.JOBS_DIR = cls.orig_download, cls.orig_env, cls.orig_jobs

    def test_bad_input_gives_400(self):
        bad = [
            {"url": "ftp://x.com/v"}, {"url": "javascript:alert(1)"}, {"url": ""}, {},
            {"url": "https://x.com/v", "count": 0}, {"url": "https://x.com/v", "count": 21},
            {"url": "https://x.com/v", "min_len": 4}, {"url": "https://x.com/v", "max_len": 181},
            {"url": "https://x.com/v", "min_len": 50, "max_len": 40}, {"url": "https://x.com/v", "count": "abc"},
        ]
        for body in bad:
            self.assertEqual(self.client.post("/api/jobs", json=body).status_code, 400, body)

    def test_job_runs_and_clip_is_served(self):
        r = self.client.post("/api/jobs", json={"url": "https://www.youtube.com/watch?v=x",
                                                "count": 2, "min_len": 10, "max_len": 20})
        self.assertEqual(r.status_code, 200)
        job_id = r.json()["id"]
        job = wait_for(self.client, job_id)
        self.assertEqual(job["status"], "done", job.get("error"))
        self.assertEqual(job["percent"], 100)
        self.assertEqual(len(job["result"]["clips"]), 2)
        self.assertIn("Using local scoring (no AI key)", "\n".join(job["log"]))

        name = job["result"]["clips"][0]["file"]
        r = self.client.get(f"/clips/{job_id}/{name}")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "video/mp4")
        self.assertGreater(len(r.content), 10_000)

        # traversal and non-mp4 requests are refused
        for path in [f"/clips/{job_id}/../result.json", f"/clips/{job_id}/..%2Fresult.json",
                     f"/clips/{job_id}/..%2F..%2Fapp.py", f"/clips/{job_id}/result.json",
                     f"/clips/{job_id}/clip_01.ass", f"/clips/..%2F{job_id}/{name}",
                     f"/clips/{job_id}/%2E%2E%2F%2E%2E%2Fapp.mp4", "/clips/../app.py",
                     f"/clips/{job_id}/missing.mp4", f"/clips/000000000000/{name}"]:
            self.assertEqual(self.client.get(path).status_code, 404, path)

    def test_unknown_job_404_and_page_served(self):
        self.assertEqual(self.client.get("/api/jobs/nope").status_code, 404)
        self.assertIn("MyClipper", self.client.get("/").text)
        self.assertEqual(self.client.get("/api/mode").json(), {"mode": "Local scoring"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
