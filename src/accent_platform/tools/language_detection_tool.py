"""Fast deterministic zero-cost text language detector (English, Hindi, Hinglish, and Other)."""

from __future__ import annotations

import re
from typing import Any

from pydantic import Field

from accent_platform.contracts import StrictModel

NAME = "detect_text_language"
DESCRIPTION = (
    "Deterministically verify whether a transcript is English, Hindi (Devanagari or Romanized), "
    "Hinglish (code-switched), or another language using Unicode script analysis and stopword ratios ($0 cost)."
)

ENGLISH_STOPWORDS = {
    "the", "and", "that", "have", "for", "not", "with", "you", "this", "but", "his", "from",
    "they", "we", "say", "her", "she", "will", "one", "all", "would", "there", "their", "what",
    "about", "which", "when", "make", "can", "like", "just", "know", "people", "into", "year",
    "your", "good", "some", "could", "them", "other", "than", "then", "now", "only", "come",
    "over", "think", "also", "back", "after", "work", "first", "well", "because", "really",
    "actually", "going", "very", "here", "where", "today", "video", "welcome", "hello",
}

ROMAN_HINDI_STOPWORDS = {
    "hai", "hain", "nahi", "nahin", "kya", "mein", "hum", "aap", "tum", "aur", "lekin", "kyunki",
    "bhai", "dosto", "namaste", "kaise", "kaisa", "bahut", "bohot", "accha", "achha", "theek",
    "chalo", "dekho", "samjho", "karna", "karte", "karo", "hota", "hoti", "raha", "rahi", "tha",
    "thi", "the", "wale", "wala", "bhi", "toh", "woh", "yeh", "iska", "uska", "sab", "log",
    "yaar", "matlab", "bilkul", "sahi", "aaj", "baat", "karenge",
}

SPANISH_STOPWORDS = {"el", "la", "los", "las", "de", "que", "en", "por", "para", "con", "una", "como", "pero", "hola", "gracias", "muy"}
FRENCH_STOPWORDS = {"le", "la", "les", "des", "est", "dans", "pour", "avec", "une", "mais", "bonjour", "merci", "tres", "nous", "vous"}


class Input(StrictModel):
    transcript: str = Field(
        min_length=1,
        description="Transcript text whose language family and English/Hindi proportion should be verified.",
    )


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    analysis_mode = getattr(context.runtime, "analysis_mode", "english_and_hindi") if context.runtime else "english_and_hindi"
    text = arguments.transcript.strip()
    non_space = [ch for ch in text if not ch.isspace()]
    total_chars = max(1, len(non_space))

    devanagari_chars = sum(1 for ch in non_space if "\u0900" <= ch <= "\u097f")
    latin_chars = sum(1 for ch in non_space if ("a" <= ch.lower() <= "z"))
    other_script_chars = total_chars - devanagari_chars - latin_chars - sum(1 for ch in non_space if not ch.isalpha())

    devanagari_ratio = round(devanagari_chars / total_chars, 3)
    latin_ratio = round(latin_chars / total_chars, 3)

    words = re.findall(r"[A-Za-z']+", text.lower())
    word_count = len(words)
    en_hits = sum(1 for w in words if w in ENGLISH_STOPWORDS)
    hi_hits = sum(1 for w in words if w in ROMAN_HINDI_STOPWORDS)
    es_hits = sum(1 for w in words if w in SPANISH_STOPWORDS)
    fr_hits = sum(1 for w in words if w in FRENCH_STOPWORDS)

    if devanagari_ratio >= 0.25:
        if latin_ratio >= 0.25 and en_hits >= 2:
            detected = "Hindi-English Code-Switched (Hinglish)"
            lang_code = "hi-en"
            language_family = "hinglish"
            is_english = False
            is_hindi = True
            english_ratio = round(latin_ratio * 0.6, 2)
        else:
            detected = "Hindi (Devanagari)"
            lang_code = "hi"
            language_family = "hindi"
            is_english = False
            is_hindi = True
            english_ratio = round(latin_ratio * 0.3, 2)
    elif word_count >= 5 and hi_hits >= 3 and hi_hits >= en_hits:
        if en_hits >= 3:
            detected = "Hindi-English Code-Switched (Hinglish)"
            lang_code = "hi-en"
            language_family = "hinglish"
        else:
            detected = "Hindi (Romanized)"
            lang_code = "hi-Latn"
            language_family = "hindi"
        is_english = False
        is_hindi = True
        english_ratio = round(en_hits / max(1, en_hits + hi_hits), 2)
    elif word_count >= 6 and es_hits > en_hits and es_hits >= 3:
        detected = "Spanish"
        lang_code = "es"
        language_family = "other"
        is_english = False
        is_hindi = False
        english_ratio = round(en_hits / max(1, en_hits + es_hits), 2)
    elif word_count >= 6 and fr_hits > en_hits and fr_hits >= 3:
        detected = "French"
        lang_code = "fr"
        language_family = "other"
        is_english = False
        is_hindi = False
        english_ratio = round(en_hits / max(1, en_hits + fr_hits), 2)
    elif other_script_chars / total_chars >= 0.35:
        detected = "Non-English / Non-Hindi (Other Script)"
        lang_code = "und"
        language_family = "other"
        is_english = False
        is_hindi = False
        english_ratio = 0.0
    elif word_count >= 4 and en_hits >= 1:
        detected = "English"
        lang_code = "en"
        language_family = "english"
        is_english = True
        is_hindi = False
        english_ratio = round(min(1.0, (en_hits + 1) / max(1, en_hits + hi_hits + es_hits + fr_hits + 1)), 2)
    else:
        detected = "Uncertain / Insufficient Speech"
        lang_code = "und"
        language_family = "unknown"
        is_english = latin_ratio >= 0.5 and word_count >= 3
        is_hindi = False
        english_ratio = round(latin_ratio, 2)

    is_supported = is_english if analysis_mode == "english_only" else (is_english or is_hindi)

    return {
        "detected_language": detected,
        "language_code": lang_code,
        "language_family": language_family,
        "is_english": is_english,
        "is_hindi": is_hindi,
        "is_supported_language": is_supported,
        "analysis_mode": analysis_mode,
        "english_speech_ratio": english_ratio,
        "word_count": word_count,
        "script_ratios": {
            "latin": latin_ratio,
            "devanagari": devanagari_ratio,
        },
        "stopword_hits": {
            "english": en_hits,
            "roman_hindi": hi_hits,
            "spanish": es_hits,
            "french": fr_hits,
        },
    }
