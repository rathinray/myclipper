"""Phase 5.1: offline tests of the pipeline pieces."""
import json
import re
import unittest

import numpy as np

from common import TMP, clipper, frame, is_playable, make_video, make_words


class CaptionParsing(unittest.TestCase):
    def test_json3_whole_line_and_word_offsets(self):
        sample = {"events": [
            # manual caption: one segment holds the whole line, spread over 3 s
            {"tStartMs": 1000, "dDurationMs": 3000, "segs": [{"utf8": "Hello there\nhow are you!"}]},
            # line-break-only event (auto captions emit these)
            {"tStartMs": 4000, "dDurationMs": 10, "aAppend": 1, "segs": [{"utf8": "\n"}]},
            # auto caption: per-word offsets
            {"tStartMs": 6000, "dDurationMs": 4000, "wWinId": 1, "segs": [
                {"utf8": "arre"}, {"utf8": " bhaago", "tOffsetMs": 400}, {"utf8": " yaar", "tOffsetMs": 3000}]},
            {"tStartMs": 12000},  # event without segments
        ]}
        p = TMP / "sample.json3"
        p.write_text(json.dumps(sample), encoding="utf-8")
        words = clipper.parse_json3(p)

        self.assertEqual([w["w"] for w in words],
                         ["Hello", "there", "how", "are", "you!", "arre", "bhaago", "yaar"])
        starts = [w["s"] for w in words]
        self.assertEqual(starts[:5], [1.0, 1.6, 2.2, 2.8, 3.4])  # 5 words evenly over 3 s
        self.assertEqual(starts[5:], [6.0, 6.4, 9.0])
        self.assertEqual(words[0]["e"], 1.6)        # end = next word start
        self.assertEqual(words[4]["e"], 4.4)        # 3.4 + 1.0 cap (next word is at 6.0)
        self.assertEqual(words[6]["e"], 7.4)        # 6.4 + 1.0 cap (next word is at 9.0)
        self.assertEqual(words[7]["e"], 10.0)       # last word: +1.0
        self.assertTrue(all(w["e"] > w["s"] for w in words))


    def test_sound_tags_removed_and_quoted_sentence_end(self):
        sample = {"events": [
            {"tStartMs": 0, "dDurationMs": 2000, "segs": [{"utf8": 'It is amazing!" (Laughter)'}]},
            {"tStartMs": 2000, "dDurationMs": 2000, "segs": [{"utf8": "[Music] No, it was bad."}]},
            {"tStartMs": 4000, "dDurationMs": 2000, "segs": [{"utf8": "(I think this stays here)"}]},
        ]}
        p = TMP / "tags.json3"
        p.write_text(json.dumps(sample), encoding="utf-8")
        words = clipper.parse_json3(p)
        self.assertEqual(" ".join(w["w"] for w in words),
                         'It is amazing!" No, it was bad. (I think this stays here)')
        starts, _ = clipper.boundaries(words)
        self.assertIn(2.0, starts)  # "No," starts a sentence after 'amazing!"'

    def test_pick_caption_track(self):
        j = [{"ext": "json3"}, {"ext": "vtt"}]
        pick = clipper.pick_caption_track
        self.assertEqual(pick({"subtitles": {"hi": j, "en-GB": j}, "automatic_captions": {"en": j}}), ("en-GB", False))
        self.assertEqual(pick({"subtitles": {"live_chat": j}, "automatic_captions": {"en": j, "hi-orig": j}}),
                         ("hi-orig", True))
        self.assertEqual(pick({"automatic_captions": {"bn": j, "en": j}}), ("en", True))
        self.assertIsNone(pick({"subtitles": {"fr": j}, "automatic_captions": {"en": [{"ext": "vtt"}]}}))


class MomentChooser(unittest.TestCase):
    def test_overlaps_short_and_past_end(self):
        cands = [
            {"start": 10, "end": 40, "score": 90, "title": "A", "hook": "a"},
            {"start": 30, "end": 60, "score": 80, "title": "overlaps A"},
            {"start": 100, "end": 110, "score": 99, "title": "too short"},        # 10 s < 0.8 * 25
            {"start": 170, "end": 260, "score": 70, "title": "past the end"},      # clamped to 200
            {"start": 120, "end": 200, "score": 60, "title": "too long"},          # overlaps the clamped one
            {"start": 60, "end": 150, "score": 50, "title": "cut to max"},
            {"start": "1:00", "end": "x", "score": 99},                            # junk end
            {"start": 300, "end": 340, "score": 99, "title": "after the video"},   # clamps to nothing
        ]
        got = clipper.choose(cands, duration=200, count=5, min_len=25, max_len=60)
        self.assertEqual([c["title"] for c in got], ["A", "cut to max", "past the end"])
        self.assertEqual((got[1]["start"], got[1]["end"]), (60, 120))  # cut to max_len
        self.assertEqual((got[2]["start"], got[2]["end"]), (170, 200))  # clamped to duration
        self.assertTrue(all(a["end"] <= b["start"] for a, b in zip(got, got[1:])))

    def test_keeps_best_count_sorted_by_time(self):
        cands = [{"start": s, "end": s + 30, "score": sc} for s, sc in [(0, 10), (40, 50), (80, 30), (120, 40)]]
        got = clipper.choose(cands, duration=200, count=2, min_len=25, max_len=60)
        self.assertEqual([c["start"] for c in got], [40, 120])

    def test_snaps_to_sentence_boundary(self):
        words = [{"w": "One.", "s": 0, "e": 0.5}, {"w": "Two", "s": 9.0, "e": 9.5},
                 {"w": "three.", "s": 10.0, "e": 10.5}, {"w": "Four", "s": 41.0, "e": 41.5},
                 {"w": "end.", "s": 41.6, "e": 42.0}, {"w": "Next", "s": 43.0, "e": 43.5}]
        got = clipper.choose([{"start": 10.5, "end": 40.0, "score": 1}], 60, 1, 25, 60, words)
        self.assertEqual((got[0]["start"], got[0]["end"]), (9.0, 42.0))

    def test_sentence_start_beats_closer_pause(self):
        words = [{"w": "Done.", "s": 0.0, "e": 0.5}, {"w": "So", "s": 6.0, "e": 6.3},
                 {"w": "I", "s": 6.4, "e": 6.6}, {"w": "wrote", "s": 9.5, "e": 9.8},  # pause before "wrote"
                 {"w": "it.", "s": 9.9, "e": 10.2}, {"w": "end.", "s": 39.0, "e": 39.5}]
        got = clipper.choose([{"start": 10.0, "end": 39.5, "score": 1}], 60, 1, 25, 60, words)
        self.assertEqual(got[0]["start"], 6.0)

    def test_first_word_not_lost_to_rounding(self):
        words = [{"w": "Done.", "s": 0.0, "e": 0.5}, {"w": "And", "s": 48.757, "e": 49.0},
                 {"w": "that", "s": 49.1, "e": 49.4}, {"w": "ends.", "s": 79.2, "e": 79.996}]
        got = clipper.choose([{"start": 48.757, "end": 79.996, "score": 1}], 100, 1, 25, 60, words)
        clipper.describe(got[0], words, 1)
        self.assertTrue(got[0]["title"].startswith("And"), got[0])
        self.assertGreaterEqual(got[0]["end"], 79.996)


class LocalScorer(unittest.TestCase):
    def test_loudness_only_fallback(self):
        """No transcript at all: scoring uses loudness only and clips are titled Clip N."""
        video = make_video(TMP / "loud_45_75.mp4", duration=120, loud=(45, 75))
        loud = clipper.loudness_per_second(video)
        self.assertAlmostEqual(len(loud), 120, delta=1)
        self.assertGreater(loud[60] - loud[20], 20)  # 20x louder = +26 dB
        clips, mode = clipper.pick_moments([], video, 120.0, "t", {}, 1, 25, 35)
        self.assertEqual(mode, "Local scoring")
        self.assertEqual(clips[0]["title"], "Clip 1")
        self.assertGreaterEqual(clips[0]["start"], 40)
        self.assertLessEqual(clips[0]["end"], 80)

    def test_known_loud_wow_stretch_is_picked(self):
        """A 30 s stretch (40-70 s) is louder and contains 'wow': that stretch must be picked."""
        video = make_video(TMP / "loud_40_70.mp4", duration=120, loud=(40, 70))
        words = make_words(120, extra={48: "wow!", 55: "wow", 63: "Wow."})
        clips, mode = clipper.pick_moments(words, video, 120.0, "t", {}, 1, 25, 35)
        self.assertEqual(mode, "Local scoring")
        c = clips[0]
        overlap = min(c["end"], 70) - max(c["start"], 40)
        self.assertGreaterEqual(overlap, 0.85 * 30, f"picked {c}")
        self.assertTrue(c["title"])


class Whisper(unittest.TestCase):
    def test_whisper_runs_on_cpu(self):
        """Guards against faster-whisper/PyAV breakage. Needs the 'tiny' model (downloaded on first run)."""
        video = make_video(TMP / "plain90.mp4", duration=90)
        try:
            from faster_whisper import WhisperModel
            WhisperModel("tiny", device="cpu", compute_type="int8")
        except Exception as e:
            self.skipTest(f"Whisper model not available offline: {e}")
        words = clipper.whisper_words(video, "tiny", 90.0)  # a sine tone: few or no words, but no crash
        self.assertIsInstance(words, list)
        self.assertTrue(all(isinstance(w["s"], float) for w in words))


class Render(unittest.TestCase):
    def test_render_vertical_clip_with_visible_captions(self):
        video = make_video(TMP / "plain90.mp4", duration=90)
        words = make_words(90, extra={12: "{bad}\\word"})
        outdir = TMP / "render"
        outdir.mkdir(exist_ok=True)
        out = clipper.render_clip(video, words, 10.0, 40.0, outdir, "clip_01")

        self.assertTrue(is_playable(out))
        ass = (outdir / "clip_01.ass").read_text(encoding="utf-8")
        events = [l for l in ass.splitlines() if l.startswith("Dialogue:")]
        self.assertGreater(len(events), 10)
        texts = [re.sub(r"\{[^}]*\}", "", e.split(",", 9)[9]) for e in events]  # without the {\pos} tags
        self.assertTrue(all(len(t.split()) <= 3 and t == t.upper() for t in texts))
        self.assertTrue(any("BADWORD" in t for t in texts))
        self.assertFalse(any(ch in "".join(texts) for ch in "{}\\"))
        self.assertTrue(events[0].startswith("Dialogue: 0,0:00:00.25,"))  # relative to clip start

        # Compare a clip frame with the same source frame cropped the same way but without captions.
        with_caps = frame(out, 5.0).astype(int)
        without = frame(video, 15.0, "crop='min(iw,ih*9/16)':ih,scale=1080:1920,setsar=1").astype(int)
        diff = np.abs(with_caps - without).mean(axis=2)
        band = diff[1460:1610]       # where captions sit by default: centred 80% down (y=1536)
        top = diff[100:900]
        self.assertGreater(band.mean(), 5 * top.mean() + 5, (band.mean(), top.mean()))
        white = (with_caps[1460:1610] > 235).all(axis=2).sum()
        self.assertGreater(white, 3000)  # plenty of white caption pixels
        # save the frame so a human can look at it too
        import subprocess
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "5", "-i", str(out), "-frames:v", "1",
                        str(TMP / "caption_frame.png")], check=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
