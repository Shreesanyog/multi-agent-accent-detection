"""Deterministic regional English AND Hindi (Devanagari + Romanized) vocabulary/discourse scanner."""

from __future__ import annotations

import re
from typing import Any

from pydantic import Field

from accent_platform.contracts import StrictModel

NAME = "analyze_lexical_markers"
DESCRIPTION = (
    "Scan an English or Hindi/Hinglish transcript deterministically for regional vocabulary, "
    "spelling, grammar, and discourse markers (US, UK, Indian, Australian, Canadian, Scottish/Irish "
    "English AND Delhi, Bihari/Eastern UP, Haryanvi, Punjabi, Mumbai/Bambaiya, Rajasthani, Deccani Hindi)."
)

ENGLISH_PATTERNS: dict[str, list[tuple[str, str]]] = {
    "General American (US)": [
        (r"\b(awesome|gotten|elevator|apartment|sidewalk|vacation|truck|parking lot|gas station|y'all|folks|freshman|sophomore|trash can)\b", "North American lexicon"),
        (r"\b(color|center|organize|program|analyze|favorite|behavior)\b", "US spelling convention"),
    ],
    "British English (RP / Southern England)": [
        (r"\b(brilliant|cheers|queue|lorry|fortnight|whilst|bloke|rubbish|petrol|motorway|trousers|biscuit|flatmate|cheeky|knackered)\b", "British lexicon"),
        (r"\b(colour|centre|organisation|favourite|behaviour|programme|realise)\b", "UK spelling convention"),
        (r"\b(haven't got|quite good|a bit of a)\b", "British phrasing/hedging"),
    ],
    "Indian English": [
        (r"\b(prepone|revert back|do the needful|out of station|lakhs?|crores?|pass out|batchmate|co-brother|cousin brother|updation|intimate)\b", "Indian English idiom/lexicon"),
        (r"\b(kindly|actually|basically|only that|itself|isn't it)\b", "Indian English discourse marker"),
    ],
    "Australian English": [
        (r"\b(no worries|reckon|arvo|heaps|fair dinkum|trolley|uni|brekkie|servo|bogan|keen as)\b", "Australian English idiom/lexicon"),
        (r"\b(mate)\b", "Common Australian/UK address term"),
    ],
    "Canadian English": [
        (r"\b(washroom|toque|loonie|toonie|double-double|eh|grade nine|grade ten)\b", "Canadian lexicon/tag"),
    ],
    "Scottish / Irish English": [
        (r"\b(wee|aye|craic|lads|outwith|och|grand|feck)\b", "Scottish/Irish lexicon"),
    ],
}

HINDI_PATTERNS: dict[str, list[tuple[str, str]]] = {
    "Standard / Delhi Hindi (Khari Boli)": [
        (r"(?:\byaar\b|\bmatlab\b|\bsahi hai\b|\bbilkul\b|\bscene\b|यार|मतलब|सही है|बिल्कुल)", "Urban Delhi / Khari Boli discourse marker"),
    ],
    "Bihari / Eastern UP Hindi (Bhojpuri-Awadhi Influenced)": [
        (r"(?:\bkaahe\b|\bkahe\b|\bbabu\b|\bhumra\b|\btohra\b|\btheek ba\b|\bka ho\b|\bhumne\b|काहे|बाबू|हमरा|तोहरा|ठीक बा|का हो|हमनी)", "Bihari / Purvanchali lexical marker"),
    ],
    "Haryanvi-Influenced Hindi": [
        (r"(?:\btau\b|\bghana\b|\bkoni\b|\bke baat\b|\bchhora\b|\bchhori\b|\bbadhiya\b|ताऊ|घणा|कोनी|छोरा|छोरी|के बात)", "Haryanvi regional marker"),
    ],
    "Punjabi-Influenced Hindi": [
        (r"(?:\bpaaji\b|\boye\b|\bvadhiya\b|\bchanga\b|\bsacchi\b|\bki haal\b|\btussi\b|\bsaada\b|पाजी|ओए|वधिया|चंगा|सच्ची|की हाल|तुस्सी)", "Punjabi-influenced Hindi marker"),
    ],
    "Mumbai / Marathi-Influenced Hindi (Bambaiya)": [
        (r"(?:\bapun\b|\bbindass\b|\bjhakaas\b|\bbole to\b|\bkantala\b|\bfatak se\b|\bbhidu\b|अपुन|बिंदास|झकास|बोले तो|कंटाला|फटाक से|भिड़ू)", "Mumbai / Bambaiya lexical marker"),
    ],
    "Rajasthani / Marwari-Influenced Hindi": [
        (r"(?:\bmhare\b|\bthare\b|\bghano\b|\bkhamma ghani\b|\bhukum\b|म्हारे|थारे|घणो|खम्मा घणी|हुकुम)", "Rajasthani / Marwari lexical marker"),
    ],
    "South Indian / Deccani-Influenced Hindi": [
        (r"(?:\bhau\b|\bnakko\b|\bkaiku\b|\bmiyan\b|\bbaigan\b|\bidhar aao ji\b|हाऊ|नक्को|कायकू|मियां|बैंगन)", "Deccani / South Indian Hindi marker"),
    ],
}


class Input(StrictModel):
    transcript: str = Field(
        min_length=1,
        description="Transcript text (English, Devanagari Hindi, or Romanized Hindi/Hinglish) to scan for regional linguistic indicators.",
    )
    language_family: str = Field(
        default="auto",
        description="Optional language filter: 'english', 'hindi', 'hinglish', or 'auto' (scans both English and Hindi patterns).",
    )


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    text = arguments.transcript
    words = re.findall(r"[A-Za-z'\u0900-\u097f]+", text)
    word_count = len(words)

    lf = arguments.language_family.strip().lower()
    active_rules: dict[str, list[tuple[str, str]]] = {}
    if lf == "english":
        active_rules.update(ENGLISH_PATTERNS)
    elif lf == "hindi":
        active_rules.update(HINDI_PATTERNS)
    else:
        active_rules.update(ENGLISH_PATTERNS)
        active_rules.update(HINDI_PATTERNS)

    matches_by_accent: dict[str, list[dict[str, str]]] = {}
    score_by_accent: dict[str, int] = {}

    for accent, rules in active_rules.items():
        found: list[dict[str, str]] = []
        for pattern, category in rules:
            for m in re.finditer(pattern, text, flags=re.IGNORECASE):
                start = max(0, m.start() - 30)
                end = min(len(text), m.end() + 30)
                snippet = text[start:end].strip()
                found.append({"term": m.group(0), "category": category, "context_snippet": f"...{snippet}..."})
        if found:
            matches_by_accent[accent] = found[:10]
            score_by_accent[accent] = len(found)

    ranked = sorted(score_by_accent.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "word_count": word_count,
        "language_family_scanned": lf,
        "total_markers_found": sum(score_by_accent.values()),
        "ranked_lexical_signals": [{"accent": k, "marker_count": v} for k, v in ranked],
        "matches_by_accent": matches_by_accent,
        "note": (
            "Strong regional lexical cues detected." if sum(score_by_accent.values()) >= 2
            else "Transcript uses largely standard/neutral vocabulary; rely primarily on acoustic phonology."
        ),
        "llm_tokens_used": 0,
    }
