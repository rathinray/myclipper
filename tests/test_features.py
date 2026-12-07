"""Quality presets, frame layouts, speaker tracking, caption templates, subtitle language and translation."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from fastapi.testclient import TestClient

from common import TMP, clipper, frame, is_playable, make_video, make_words, stub_download, words_to_json3
import app as server
import captions
import framing

VIDEO = make_video(TMP / "plain90.mp4", duration=90)


class Layouts(unittest.TestCase):
    def test_clean_repairs_bad_input(self):
        self.assertEqual(framing.clean(None), {"mode": "center", "x": 0.5})
        self.assertEqual(framing.clean({"mode": "nope"})["mode"], "center")
        lay = framing.clean({"mode": "facecam_top", "cam": {"x": 0.9, "y": -1, "w": 0.5, "h": 2}, "split": 9})
        cam = lay["cam"]
        self.assertLessEqual(cam["x"] + cam["w"], 1.0)
        self.assertEqual((cam["y"], cam["h"], lay["split"]), (0.0, 1.0, 0.6))

    def test_every_layout_renders_1080x1920(self):
        out = TMP / "layouts"
        out.mkdir(exist_ok=True)
        words = make_words(90)
        for mode, layout in [("center", {"mode": "center", "x": 0.1}), ("fit", {"mode": "fit"}),
                             ("cam_top", {"mode": "facecam_top", "cam": {"x": 0.7, "y": 0, "w": 0.3, "h": 0.3}}),
                             ("cam_bottom", {"mode": "facecam_bottom", "split": 0.4}),
                             ("follow", {"mode": "follow"})]:
            path = clipper.render_clip(VIDEO, words, 10, 16, out, mode, quality="standard", layout=layout)
            self.assertTrue(is_playable(path), mode)
            self.assertFalse((out / f"{mode}.follow.txt").exists())

    def test_center_x_moves_the_crop(self):
        out = TMP / "layouts"
        out.mkdir(exist_ok=True)
        a = clipper.render_clip(VIDEO, [], 10, 12, out, "left", quality="standard", layout={"mode": "center", "x": 0.0})
        b = clipper.render_clip(VIDEO, [], 10, 12, out, "right", quality="standard", layout={"mode": "center", "x": 1.0})
        self.assertGreater(np.abs(frame(a, 1).astype(int) - frame(b, 1).astype(int)).mean(), 20)

    def test_facecam_top_shows_the_cam_region_on_top(self):
        out = TMP / "layouts"
        out.mkdir(exist_ok=True)
        cam = {"x": 0.0, "y": 0.0, "w": 0.25, "h": 0.25}
        path = clipper.render_clip(VIDEO, [], 10, 12, out, "camcheck", quality="standard",
                                   layout={"mode": "facecam_top", "cam": cam, "main": cam, "split": 0.5})
        f = frame(path, 1).astype(int)
        # both halves show the same region, so top and bottom match
        self.assertLess(np.abs(f[100:860] - f[1060:1820]).mean(), 12)

    def test_selected_area_is_kept_whole_and_placed_low(self):
        out = TMP / "layouts"
        out.mkdir(exist_ok=True)
        box = {"x": 0.1, "y": 0.2, "w": 0.6, "h": 0.4}  # wide, so it fills the width of the clip
        self.assertEqual(framing.clean({"mode": "custom"})["pos"], 0.75)  # low by default
        paths = {p: clipper.render_clip(VIDEO, [], 10, 12, out, f"sel{p}", quality="standard",
                                        layout={"mode": "custom", "box": box, "pos": p}) for p in (0.0, 0.75)}
        self.assertTrue(all(is_playable(p) for p in paths.values()))
        top, low = frame(paths[0.0], 1).astype(int), frame(paths[0.75], 1).astype(int)
        w, h = clipper.video_size(VIDEO)
        fh = round(1080 * (box["h"] * h) / (box["w"] * w))  # the area's height once it fills the width
        y = round((1920 - fh) * 0.75)
        # pos 0: the sharp area starts at the top; pos 0.75: it starts y px down
        self.assertLess(np.abs(top[4:fh - 4] - low[y + 4:y + fh - 4]).mean(), 6)
        self.assertGreater(np.abs(top[4:fh - 4] - low[4:fh - 4]).mean(), 10)

    def test_speaker_track_is_smooth_and_holds_gaps(self):
        centres = [0.3] * 20 + [None] * 8 + [0.7] * 40  # face on the left, lost, then on the right
        track = framing.smooth_track(centres, 17.0, 0.32)
        xs = [c for _, c in track]
        self.assertAlmostEqual(xs[0], 0.3, places=2)
        self.assertAlmostEqual(xs[-1], 0.7, places=2)
        self.assertLess(max(abs(a - b) for a, b in zip(xs, xs[1:])), 0.06)  # no jumps
        self.assertTrue(all(abs(x - 0.3) < 0.01 for x in xs[:60]))       # held through the gap
        wobble = framing.smooth_track([0.5, 0.52, 0.49, 0.51] * 10, 10.0, 0.32)
        self.assertLess(max(c for _, c in wobble) - min(c for _, c in wobble), 0.001)  # dead zone

    def test_follow_cmds_stay_inside_the_frame(self):
        path = framing.write_follow_cmds([(0.0, -1.0), (0.1, 0.5), (0.2, 2.0)], 1920, 1080, TMP / "f.txt")
        xs = [int(l.split()[-1].rstrip(";")) for l in path.read_text().splitlines()]
        self.assertEqual(xs, [0, 656, 1312])


class Templates(unittest.TestCase):
    words = [{"w": w, "s": 1 + i * 0.5, "e": 1.4 + i * 0.5} for i, w in enumerate("one two - three four five".split())]

    def ass(self, style, words=None):
        path = TMP / "tpl.ass"
        n = captions.make_ass(words or self.words, 0, 10, path, style)
        return n, path.read_text(encoding="utf-8")

    def test_every_template_writes_valid_events(self):
        for t in captions.TEMPLATES:
            n, text = self.ass({"template": t})
            self.assertGreater(n, 0, t)
            self.assertNotIn(",-", text.split("[Events]")[1].replace("Dialogue: 0,", ""), t)  # "-" never alone

    def test_highlight_marks_each_word_in_the_accent(self):
        n, text = self.ass({"template": "highlight", "words": 3, "color": "#ff0000"})
        self.assertEqual(n, 5)  # one event per real word
        self.assertEqual(text.count("{\\c&H0000FF&}"), 5)

    def test_options_and_hindi_font(self):
        _, text = self.ass({"template": "box", "position": "top", "size": 130})
        style = [l for l in text.splitlines() if l.startswith("Style:")][0].split(",")
        self.assertEqual((style[1], style[15], style[18]), ("Arial", "3", "5"))  # font, box border, centred
        self.assertIn(r"\pos(540,288)", text)  # "top" puts the caption's middle 15% down
        hindi = [{"w": "नमस्ते", "s": 1, "e": 2}, {"w": "दोस्तों", "s": 2, "e": 3}]
        _, text = self.ass({"template": "classic"}, hindi)
        self.assertIn("Nirmala UI", text)
        self.assertIn("नमस्ते", text)
        self.assertEqual(captions.clean_style({"words": 9, "size": 5, "color": "red"})["words"], 4)


class FakeAI(BaseHTTPRequestHandler):
    reply = None
    prompts = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeAI.prompts.append(body["messages"][-1]["content"])
        data = json.dumps({"choices": [{"message": {"content": FakeAI.reply(FakeAI.prompts[-1])}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def hindi_reply(prompt):
    if " subtitle lines" not in prompt:  # the moment-picking request: no picks, so local scoring is used
        return json.dumps({"clips": []})
    n = int(prompt.split(" subtitle lines")[0].split()[-1])
    return json.dumps({"lines": [f"यह पंक्ति {i + 1} है" for i in range(n)]}, ensure_ascii=False)


class Language(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = dict(clipper.PROVIDERS)
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeAI)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        clipper.PROVIDERS["groq"] = (f"http://127.0.0.1:{cls.httpd.server_port}/v1/chat/completions", "m")
        cls.env = {"LLM_PROVIDER": "groq", "LLM_API_KEY": "gsk_test"}

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        clipper.PROVIDERS.clear()
        clipper.PROVIDERS.update(cls.saved)

    def test_plan_prefers_real_captions_then_ai_then_youtube_translation(self):
        j = [{"ext": "json3"}]
        plan = clipper.subtitle_source
        self.assertEqual(plan({}, "en", "en", True), ("same",))
        self.assertEqual(plan({"subtitles": {"hi": j}}, "hi", "en", True), ("captions", "hi", False))
        self.assertEqual(plan({"automatic_captions": {"hi-orig": j}}, "hi", "en", False), ("captions", "hi-orig", True))
        yt = {"automatic_captions": {"en-orig": j, "hi": j}}  # English video: "hi" is a machine translation
        self.assertEqual(plan(yt, "hi", "en", True), ("ai",))
        self.assertEqual(plan(yt, "hi", "en", False), ("captions", "hi", True))
        self.assertEqual(plan({}, "hi", "en", False), ("none",))
        self.assertEqual(clipper.caption_lang("audio.hi-orig.json3"), "hi")

    def test_translation_keeps_times_and_asks_for_devanagari(self):
        FakeAI.reply, FakeAI.prompts = hindi_reply, []
        words = make_words(30)
        out = clipper.translate_clip_words(words, 5, 15, "hi", self.env)
        self.assertTrue(out and all(5 <= w["s"] < 15.5 for w in out))
        self.assertTrue(all(captions.DEVANAGARI.search(w["w"]) or w["w"].isdigit() for w in out))
        self.assertIn("Devanagari", FakeAI.prompts[-1])
        self.assertEqual(sorted(w["s"] for w in out), [w["s"] for w in out])

    def test_bad_translation_reply_is_not_used(self):
        FakeAI.reply = lambda p: json.dumps({"lines": ["only one"]})
        self.assertIsNone(clipper.translate_clip_words(make_words(30), 5, 15, "hi", self.env))
        FakeAI.reply = lambda p: "sorry, no"
        self.assertIsNone(clipper.translate_clip_words(make_words(30), 5, 15, "hi", self.env))

    def test_whole_job_with_hindi_subtitles_and_template(self):
        FakeAI.reply = hindi_reply
        orig = clipper.download
        clipper.download = stub_download(VIDEO, words_to_json3(make_words(90), TMP / "lang90.json3"))
        try:
            out = TMP / "hindi-job"
            res = clipper.process("https://example.com/v", out, 2, 10, 20, env=self.env, sub_lang="hi",
                                  style={"template": "highlight"}, layout={"mode": "fit"})
        finally:
            clipper.download = orig
        self.assertEqual(res["subtitles"], {"language": "hi", "source": "ai"})
        for c in res["clips"]:
            self.assertTrue(is_playable(out / c["file"]))
            ass = (out / c["file"].replace(".mp4", ".ass")).read_text(encoding="utf-8")
            self.assertIn("Nirmala UI", ass)
            self.assertRegex(ass, "[ऀ-ॿ]")


class Api(unittest.TestCase):
    def test_new_options_are_validated(self):
        client = TestClient(server.app)
        ok = {"url": "https://x.com/v"}
        for bad in [{**ok, "quality": "ultra"}, {**ok, "sub_lang": "fr"}]:
            self.assertEqual(client.post("/api/jobs", json=bad).status_code, 400, bad)
        self.assertEqual(client.post("/api/preview", json={"url": "nope"}).status_code, 400)
        self.assertEqual(client.get("/api/frame", params={"url": "nope"}).status_code, 400)
        self.assertEqual(client.get("/api/facecam", params={"url": "nope"}).status_code, 400)

    def test_find_facecam_without_a_face(self):
        path = TMP / "noface.jpg"
        import subprocess
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "5", "-i", str(VIDEO), "-frames:v", "1", str(path)], check=True)
        self.assertIsNone(framing.find_facecam(path))
        self.assertIsNone(framing.find_facecam(TMP / "missing.jpg"))


if __name__ == "__main__":
    unittest.main(verbosity=2)


class Watermark(unittest.TestCase):
    """A logo or drawn-text PNG laid over every clip, placed by x / y and faded by opacity."""

    @classmethod
    def setUpClass(cls):
        import subprocess

        cls.client = TestClient(server.app)
        png = TMP / "mark_red.png"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=red:size=200x100",
                        "-frames:v", "1", str(png)], check=True)
        r = cls.client.post("/api/logo", content=png.read_bytes())
        assert r.status_code == 200, r.text
        cls.image = r.json()["id"]

    def test_clean_watermark(self):
        self.assertIsNone(captions.clean_watermark(None))
        self.assertIsNone(captions.clean_watermark({"kind": "none", "image": self.image}))
        self.assertIsNone(captions.clean_watermark({"kind": "logo", "image": "../app.py"}))
        m = captions.clean_watermark({"kind": "logo", "image": self.image, "x": 300, "y": -5, "size": 1, "opacity": "x"})
        self.assertEqual((m["x"], m["y"], m["size"], m["opacity"]), (100, 0, 5, 80))

    def test_upload_and_bad_files(self):
        self.assertEqual(self.client.get(f"/api/logo/{self.image}").status_code, 200)
        self.assertEqual(self.client.post("/api/logo", content=b"not an image").status_code, 400)
        self.assertEqual(self.client.post("/api/logo", content=b"").status_code, 400)
        self.assertEqual(self.client.get("/api/logo/..%2Fapp.py").status_code, 404)

    def test_job_rejects_a_missing_image(self):
        r = self.client.post("/api/jobs", json={"url": "https://example.com/v", "count": 1,
                                                "watermark": {"kind": "logo", "image": "0" * 16 + ".png"}})
        self.assertEqual(r.status_code, 400)

    def test_logo_lands_where_placed(self):
        out = TMP / "marks"
        out.mkdir(exist_ok=True)
        path = server.LOGOS / self.image
        for name, x, y in (("tr", 100, 0), ("bl", 0, 100)):
            mark = {"kind": "logo", "image": self.image, "x": x, "y": y, "size": 20, "opacity": 100}
            clip = clipper.render_clip(VIDEO, [], 10, 12, out, f"mark_{name}", quality="standard",
                                       layout={"mode": "fit"}, watermark={**mark, "path": str(path)})
            self.assertTrue(is_playable(clip))
            f = frame(clip, 1.0).astype(int)
            # 216 px wide logo, 43 / 77 px margins: its middle is near (x=929, y=131) or (x=151, y=1789)
            px = f[131, 929] if name == "tr" else f[1789, 151]
            self.assertGreater(px[0], 200, name)
            self.assertLess(px[1] + px[2], 120, name)

        faded = {"kind": "logo", "image": self.image, "x": 100, "y": 0, "size": 20, "opacity": 40, "path": str(path)}
        clip = clipper.render_clip(VIDEO, [], 10, 12, out, "mark_faded", quality="standard",
                                   layout={"mode": "fit"}, watermark=faded)
        px = frame(clip, 1.0).astype(int)[131, 929]
        self.assertGreater(px[1] + px[2], 120)  # the picture shows through
