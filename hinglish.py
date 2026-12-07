"""Devanagari Hindi -> Hinglish (Hindi written in Roman letters, the way people type it).

    "क्या हाल है भाई"  ->  "kya haal hai bhai"

Rule based and offline. Each word is converted on its own, so caption word timings stay as they are.
Not a scholarly transliteration: no diacritics, and the silent "a" of Hindi is dropped
(करना -> karna, not karana).
"""
from __future__ import annotations

import re

DEVANAGARI = re.compile(r"[ऀ-ॿ]")

CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
# a consonant with a nukta (dot below), as one character or as consonant + U+093C
NUKTA = {"क": "q", "ख": "kh", "ग": "gh", "ज": "z", "ड": "d", "ढ": "dh", "फ": "f", "य": "y", "र": "r", "न": "n"}
PRECOMPOSED = {"क़": "क", "ख़": "ख", "ग़": "ग", "ज़": "ज", "ड़": "ड",
               "ढ़": "ढ", "फ़": "फ", "य़": "य"}
VOWELS = {  # independent vowel letters
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e",
}
MATRAS = {  # vowel signs after a consonant
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}
VIRAMA, NUKTA_SIGN = "्", "़"
NASAL = {"ं": "n", "ँ": "n"}   # anusvara, chandrabindu
VISARGA = "ः"
DIGITS = {chr(0x0966 + i): str(i) for i in range(10)}
PUNCT = {"।": ".", "॥": ".", "॰": "."}


def _units(word: str) -> list[dict] | None:
    """Split a Devanagari word into syllable units: {"c": consonants, "v": vowel, "kind", "tail"}.
    kind: "inherent" (the hidden a), "matra", "indep" (a vowel letter), "none" (ends in virama)."""
    word = "".join(PRECOMPOSED.get(ch, ch) + (NUKTA_SIGN if ch in PRECOMPOSED else "") for ch in word)
    units: list[dict] = []
    i, n = 0, len(word)
    while i < n:
        ch = word[i]
        if ch in VOWELS:
            units.append({"c": "", "v": VOWELS[ch], "kind": "indep", "tail": ""})
            i += 1
        elif ch in CONSONANTS:
            cons, count = "", 0
            while i < n and word[i] in CONSONANTS:  # a cluster: consonant (+nukta) + virama + consonant ...
                base = word[i]
                count += 1
                i += 1
                if i < n and word[i] == NUKTA_SIGN:
                    cons += NUKTA.get(base, CONSONANTS[base])
                    i += 1
                else:
                    cons += CONSONANTS[base]
                if i < n and word[i] == VIRAMA and i + 1 < n and word[i + 1] in CONSONANTS:
                    i += 1
                    continue
                break
            if i < n and word[i] in MATRAS:
                units.append({"c": cons, "v": MATRAS[word[i]], "kind": "matra", "tail": "", "n": count})
                i += 1
            elif i < n and word[i] == VIRAMA:
                units.append({"c": cons, "v": "", "kind": "none", "tail": "", "n": count})
                i += 1
            else:
                units.append({"c": cons, "v": "a", "kind": "inherent", "tail": "", "n": count})
        elif ch in NASAL or ch == VISARGA:
            if not units:
                return None
            units[-1]["tail"] += "n" if ch in NASAL else "h"
            i += 1
        elif ch in MATRAS:  # a vowel sign with no consonant before it (a typo): say the vowel
            units.append({"c": "", "v": MATRAS[ch], "kind": "indep", "tail": ""})
            i += 1
        elif ch in (NUKTA_SIGN, VIRAMA, "\u200c", "\u200d"):
            i += 1
        else:
            return None  # something we do not understand: leave the word alone
    return units


def _drop_schwa(units: list[dict]) -> None:
    """Hindi does not say every hidden 'a': drop it at the end of a word and between
    a vowel and a consonant+vowel (करना = kar-na, समझना = sa-majh-na)."""
    def has_vowel(u):
        return u["kind"] in ("matra", "indep") or (u["kind"] == "inherent" and not u.get("dropped"))

    last = len(units) - 1
    if len(units) > 1:
        u = units[last]
        # keep the a after a cluster at the end (मित्र = mitra), drop it otherwise (कर = kar)
        if u["kind"] == "inherent" and not u["tail"] and u.get("n", 1) < 2:
            u["dropped"] = True
    i = last - 1
    while i >= 1:
        u = units[i]
        # ...but not right after a nasal syllable: ज़िंदगी = zin-da-gi
        if (u["kind"] == "inherent" and not u["tail"] and has_vowel(units[i - 1]) and has_vowel(units[i + 1])
                and units[i + 1]["c"] and not units[i - 1]["tail"]):
            u["dropped"] = True
            i -= 2  # never two dropped vowels side by side
        else:
            i -= 1


RUN = re.compile(r"[\u0900-\u0963\u0966-\u097F]+")  # Devanagari letters and digits (not the danda)


def _roman(run: str) -> str:
    """One stretch of Devanagari letters -> Hinglish."""
    run = "".join(DIGITS.get(c, c) for c in run)
    if not DEVANAGARI.search(run):
        return run  # only digits
    units = _units(run)
    if not units:
        return run
    _drop_schwa(units)
    out = []
    for k, u in enumerate(units):
        v = u["v"]
        nxt = units[k + 1] if k + 1 < len(units) else None
        closed = nxt is not None and (nxt.get("dropped") or nxt["kind"] == "none")
        if v in ("aa", "ee", "oo") and u["kind"] == "matra" or (v in ("ee", "oo") and u["kind"] == "indep"):
            short = {"aa": "a", "ee": "i", "oo": "u"}[v]
            first = k == 0
            if nxt is None:
                if not (v == "aa" and u["tail"]):
                    v = short                           # end of word: kya, bhi, tu (but maan, yahaan)
            elif nxt["kind"] == "indep":
                v = short                               # before a vowel: bhai, aaye -> aye
            elif not closed and not (first and v != "aa"):
                v = short                               # open syllable: pagal, mariyo
        if u.get("dropped"):
            v = ""
        out.append(u["c"] + v + u["tail"])
    return re.sub(r"([aeiou])\1{2,}", r"\1\1", "".join(out))  # never three of a vowel in a row


def to_hinglish(word: str) -> str:
    """One word (or caption token). Text without Devanagari is returned unchanged; mixed tokens
    ("GTए", "अलग-अलग") have each Devanagari stretch converted in place."""
    if not DEVANAGARI.search(word):
        return word
    text = RUN.sub(lambda m: _roman(m.group(0)), word)
    return "".join(PUNCT.get(c, c) for c in text)


def convert_words(words: list[dict]) -> list[dict]:
    """Caption words in Devanagari -> the same words (same times) in Hinglish."""
    return [{**w, "w": to_hinglish(w["w"])} for w in words]
