"""Local scorer: picture motion and scene cuts, turn words, filler, variety rules; timestamp lead."""
import subprocess
import unittest

import numpy as np
from fastapi.testclient import TestClient

from common import TMP, clipper, make_words
import app as server


def motion_video():
    """0-20 s a still grey frame, 20-40 s a fast pan, 40-60 s a still white frame: hard cuts at 20 and 40."""
    path = TMP / "motion_60.mp4"
    if not path.exists():
        subprocess.run(["ffmpeg", "-y", "-v", "error",
                        "-f", "lavfi", "-i", "color=c=gray:s=320x180:r=25:d=20",
                        "-f", "lavfi", "-i", "testsrc=s=640x180:r=25:d=20",
                        "-f", "lavfi", "-i", "color=c=white:s=320x180:r=25:d=20",
                        "-filter_complex", "[1]crop=320:180:x='mod(t*400,320)':y=0,setsar=1[pan];"
                                           "[0][pan][2]concat=n=3:v=1:a=0[v]",
                        "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)],
                       check=True)
    return path


class Motion(unittest.TestCase):
    def test_motion_and_cuts(self):
        motion, cuts = clipper.motion_per_second(motion_video(), 60)
        self.assertAlmostEqual(len(motion), 60, delta=1)
        self.assertLess(motion[2:18].mean(), 1)            # still
        self.assertGreater(motion[22:38].mean(), 10)        # the pan moves a lot ...
        self.assertEqual(cuts[22:38].sum(), 0)              # ... but a pan is not a cut
        self.assertLess(motion[42:58].mean(), 1)
        found = [i for i, c in enumerate(cuts) if c]
        self.assertEqual(len(found), 2, found)
        self.assertTrue(abs(found[0] - 20) <= 1 and abs(found[1] - 40) <= 1, found)

    def test_motion_picks_the_busy_part_when_the_sound_is_flat(self):
        n = 180
        loud = np.full(n, -20.0)
        mo = np.zeros(n)
        mo[100:130] = 20
        cuts = np.zeros(n)
        cands = clipper.local_candidates([], loud, n, 25, 35, motion=(mo, cuts))
        best = clipper.choose(cands, n, 1, 25, 35)[0]
        self.assertGreaterEqual(min(best["end"], 130) - max(best["start"], 100), 25, best)
        self.assertEqual(best["kind"], "action")
        self.assertIn("motion", best["cues"])


class Words(unittest.TestCase):
    def test_turn_words_count_and_filler_is_pushed_down(self):
        n = 200
        loud = np.full(n, -20.0)
        twist = {t: w for t, w in zip(range(40, 70, 3), ["but", "lekin", "why", "actually", "achanak"] * 2)}
        plug = {t: w for t, w in zip(range(120, 150, 3), ["but", "lekin", "why", "actually", "achanak"] * 2)}
        words = make_words(n, extra={**twist, **plug, 125: "subscribe", 135: "sponsor"})
        turn, filler = clipper.load_turnwords()
        self.assertIn(["lekin"], turn)
        self.assertIn(["like", "and", "subscribe"], filler)
        cands = clipper.local_candidates(words, loud, n, 25, 35, keywords=[])
        best = clipper.choose(cands, n, 1, 25, 35, words)[0]
        self.assertGreaterEqual(min(best["end"], 70) - max(best["start"], 40), 20, best)   # not the plug
        self.assertIn("turn words", best["cues"])


class Variety(unittest.TestCase):
    def test_second_pick_says_something_different(self):
        same = "the dragon ate my homework again today".split()
        other = "we finally won the cup after ten years".split()
        words = []
        for start, text in ((0, same), (100, same), (200, other)):
            for k in range(40):
                words.append({"w": text[k % len(text)], "s": start + k * 0.75, "e": start + k * 0.75 + 0.4})
        cands = [{"start": 0, "end": 30, "score": 0.90, "kind": "talk"},
                 {"start": 100, "end": 130, "score": 0.86, "kind": "talk"},   # repeats the first clip's words
                 {"start": 200, "end": 230, "score": 0.80, "kind": "talk"}]
        got = clipper.choose(cands, 300, 2, 25, 35, words)
        self.assertEqual([c["start"] for c in got], [0, 200])

    def test_ai_scores_are_not_reordered(self):
        cands = [{"start": s, "end": s + 30, "score": sc} for s, sc in [(0, 90), (35, 80), (300, 70)]]
        got = clipper.choose(cands, 400, 2, 25, 35)
        self.assertEqual([c["start"] for c in got], [0, 35])


class Lead(unittest.TestCase):
    def test_lead_setting(self):
        stamps = [{"t": 60.0, "label": "x"}, {"t": 3.0, "label": "y"}]
        for lead, want in ((0, [60.0, 3.0]), (12, [48.0, 0.0])):
            got = clipper.timestamp_clips(stamps, 300, 10, 20, [], lead)
            self.assertEqual([c["start"] for c in got], want)
            self.assertEqual(clipper.timestamp_ranges(stamps, 300, 20, lead)[0][0], want[0])

    def test_api_checks_lead(self):
        client = TestClient(server.app)
        for bad in (-1, 16, "soon"):
            r = client.post("/api/jobs", json={"url": "https://x.com/v", "timestamps": "1:00 - a", "lead": bad})
            self.assertEqual(r.status_code, 400, bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
