"""Hindi in Roman letters (Hinglish) subtitles."""
import json
import unittest

from common import TMP, clipper, is_playable, make_video, stub_download
import hinglish

# common words, written the way people type Hinglish
WORDS = {
    "क्या": "kya", "हाल": "haal", "है": "hai", "भाई": "bhai", "हैं": "hain", "मैं": "main", "नहीं": "nahin",
    "करना": "karna", "समझना": "samajhna", "बात": "baat", "काम": "kaam", "पागल": "pagal", "आज": "aaj",
    "कपड़े": "kapde", "पड़ेगा": "padega", "थोड़ा": "thoda", "ज़रूर": "zaroor", "अरे": "are", "देखो": "dekho",
    "इसकी": "iski", "बोलता": "bolta", "गया": "gaya", "मर": "mar", "मित्र": "mitra", "ठीक": "theek",
    "यार": "yaar", "अच्छा": "achchha", "भागो": "bhago", "चलो": "chalo", "मारियो": "mariyo", "फ़िर": "fir",
    "करूं": "karun", "सबसे": "sabse", "बहुत": "bahut", "पैसे": "paise", "दूध": "doodh", "कुछ": "kuchh",
    "ज़िंदगी": "zindagi", "आपका": "aapka", "जाएगा": "jaega", "मां": "maan", "यहां": "yahaan",
}


class Words(unittest.TestCase):
    def test_common_words(self):
        wrong = {k: hinglish.to_hinglish(k) for k, v in WORDS.items() if hinglish.to_hinglish(k) != v}
        self.assertEqual(wrong, {})

    def test_mixed_punctuation_digits_and_typos(self):
        conv = hinglish.to_hinglish
        self.assertEqual(conv("wow!"), "wow!")                 # not Hindi: unchanged
        self.assertEqual(conv("है।"), "hai.")                  # danda becomes a full stop
        self.assertEqual(conv('"चलो,'), '"chalo,')
        self.assertEqual(conv("२०२४"), "2024")
        self.assertEqual(conv("अलग-अलग"), "alag-alag")
        self.assertEqual(conv("GTए"), "GTe")
        self.assertNotRegex(conv("सेक्सीी"), "[ऀ-ॿ]")  # a typo in auto captions still converts

    def test_words_keep_their_times(self):
        words = [{"w": "क्या", "s": 1.0, "e": 1.3}, {"w": "बात", "s": 1.3, "e": 1.8}]
        self.assertEqual(hinglish.convert_words(words),
                         [{"w": "kya", "s": 1.0, "e": 1.3}, {"w": "baat", "s": 1.3, "e": 1.8}])


class Job(unittest.TestCase):
    def test_hindi_captions_become_roman_subtitles(self):
        video = make_video(TMP / "plain90.mp4", duration=90)
        line = "अरे भाई क्या हाल है आज बहुत मज़ा आएगा यार चलो देखो".split()
        events = [{"tStartMs": int(1000 + i * 600), "dDurationMs": 600, "segs": [{"utf8": w}]}
                  for i, w in enumerate(line * 12)]
        caps = TMP / "hinglish.hi.json3"
        caps.write_text(json.dumps({"events": events}, ensure_ascii=False), encoding="utf-8")
        orig = clipper.download
        clipper.download = stub_download(video, caps)
        try:
            out = TMP / "hinglish-job"
            res = clipper.process("https://example.com/v", out, 1, 10, 20, env={}, sub_lang="hinglish",
                                  style={"template": "highlight"})
        finally:
            clipper.download = orig
        self.assertEqual(res["subtitles"]["language"], "hinglish")
        clip = res["clips"][0]
        self.assertTrue(is_playable(out / clip["file"]))
        ass = (out / clip["file"].replace(".mp4", ".ass")).read_text(encoding="utf-8")
        events = ass.split("[Events]")[1]
        self.assertNotRegex(events, "[ऀ-ॿ]")          # no Devanagari left on screen
        self.assertRegex(events, "BHAI|KYA|HAAL|YAAR")          # Roman, in the template's capitals
        self.assertIn("Arial", ass)                             # a Latin font, not the Devanagari one


if __name__ == "__main__":
    unittest.main(verbosity=2)
