"""SQLite control-plane persistence (`data/control.db`).

Stores RBAC users, user-scoped chat threads/messages, durable user memory,
governed English & Hindi accent rubric entries, analysis history, and OTel traces.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from accent_platform.contracts import ChatMessage, User, UserRole

DEFAULT_ACCENT_RUBRIC: list[dict[str, Any]] = [
    # ---------------- ENGLISH ACCENTS ----------------
    {
        "accent_code": "en_general_american",
        "language_family": "english",
        "accent_name": "General American (US)",
        "region": "United States",
        "phonetic_cues": [
            "Rhotic post-vocalic /r/ pronounced clearly in words like 'car', 'hard', 'water'",
            "Intervocalic alveolar flapping of /t/ and /d/ ('water', 'better' sounding like 'wadder')",
            "COT-CAUGHT merger or low-back unrounded vowels in many North American speakers",
            "TRAP-BATH merger (flat /ae/ in 'ask', 'class', 'can't')",
        ],
        "lexical_cues": ["awesome", "gotten", "elevator", "apartment", "truck", "vacation", "sidewalk", "y'all", "folks"],
        "confusable_with": ["Canadian English", "Irish English (rhoticity)"],
    },
    {
        "accent_code": "en_british_rp_southern",
        "language_family": "english",
        "accent_name": "British English (RP / Southern England)",
        "region": "United Kingdom",
        "phonetic_cues": [
            "Non-rhotic: post-vocalic /r/ dropped before consonants or pause ('car', 'park', 'better')",
            "TRAP-BATH split: broad /a:/ in 'bath', 'ask', 'can't', 'example'",
            "Clear aspirated /t/ or glottal reinforcement rather than American flapping",
            "Rounded LOT vowel and diphthongal GOAT vowel",
        ],
        "lexical_cues": ["brilliant", "cheers", "mate", "queue", "flat", "lift", "lorry", "holiday", "whilst", "fortnight", "bloke", "rubbish", "colour", "organisation"],
        "confusable_with": ["Australian English", "New Zealand English", "South African English"],
    },
    {
        "accent_code": "en_indian_english",
        "language_family": "english",
        "accent_name": "Indian English",
        "region": "India / South Asia",
        "phonetic_cues": [
            "Retroflex stops replacing alveolar /t, d/",
            "Syllable-timed speech rhythm with relatively even syllable prominence",
            "Unaspirated initial voiceless plosives (/p, t, k/) and dental stops for 'th' ('think', 'this')",
            "Labiodental approximant merging /v/ and /w/ in some speakers, tapped or rhotic /r/",
        ],
        "lexical_cues": ["prepone", "revert back", "do the needful", "out of station", "kindly", "actually", "basically", "only (emphatic)", "isn't it", "lakhs", "crores", "pass out"],
        "confusable_with": ["Pakistani English", "Sri Lankan English", "Singaporean English"],
    },
    {
        "accent_code": "en_australian_english",
        "language_family": "english",
        "accent_name": "Australian English",
        "region": "Australia",
        "phonetic_cues": [
            "Non-rhotic with intrusive/linking /r/",
            "Shifted diphthongs in FACE ('mate', 'day'), PRICE ('time'), and MOUTH",
            "High rising terminal (uptalk) intonation patterns in declarative sentences",
            "Fronted KIT vowel and flapped intervocalic /t/",
        ],
        "lexical_cues": ["mate", "no worries", "reckon", "arvo", "heaps", "fair dinkum", "keen", "uni", "fortnight", "trolley"],
        "confusable_with": ["New Zealand English", "Southern British / Cockney"],
    },
    {
        "accent_code": "en_canadian_english",
        "language_family": "english",
        "accent_name": "Canadian English",
        "region": "Canada",
        "phonetic_cues": [
            "Rhotic with American-like flapping of intervocalic /t/",
            "Canadian Raising of diphthongs before voiceless consonants ('about', 'out', 'house', 'write')",
            "Consistent COT-CAUGHT merger across almost all regions",
        ],
        "lexical_cues": ["eh", "washroom", "toque", "loonie", "double-double", "colour", "centre", "grade nine"],
        "confusable_with": ["General American (US)"],
    },
    {
        "accent_code": "en_scottish_irish",
        "language_family": "english",
        "accent_name": "Scottish / Irish English",
        "region": "Scotland / Ireland",
        "phonetic_cues": [
            "Strongly rhotic with tapped/trilled /r/ (Scottish) or retroflex/velarized /r/ (Irish)",
            "Monophthongal FACE and GOAT vowels (especially Scottish)",
            "Distinct clear /l/ and preservation of /hw/ in 'whale/which'",
        ],
        "lexical_cues": ["wee", "aye", "grand", "craic", "lads", "brilliant", "outwith", "och"],
        "confusable_with": ["Northern British English", "General American (rhotic overlap)"],
    },
    {
        "accent_code": "en_european_l2",
        "language_family": "english",
        "accent_name": "Continental European English (L2)",
        "region": "Continental Europe",
        "phonetic_cues": [
            "Word-final obstruent devoicing (final /d, z, v/ closer to /t, s, f/)",
            "Substitution of 'th' with /s, z/ or /t, d/",
            "Uvular or trilled /r/ and narrower vowel-length contrasts",
        ],
        "lexical_cues": ["actually", "informations", "make a photo", "since 3 years"],
        "confusable_with": ["British English (school-taught lexical norms)"],
    },
    # ---------------- HINDI REGIONAL ACCENTS ----------------
    {
        "accent_code": "hi_standard_delhi",
        "language_family": "hindi",
        "accent_name": "Standard / Delhi Hindi (Khari Boli)",
        "region": "Delhi-NCR / Western UP / Broadcast Hindi",
        "phonetic_cues": [
            "Clear Khari Boli dental vs. retroflex contrast and crisp aspirated plosives",
            "Urban Delhi/NCR fast-paced intonation with slight vowel raising on 'ae/au' diphthongs",
            "Frequent natural Hindi-English urban code-switching (Hinglish) in casual speech",
        ],
        "lexical_cues": ["yaar", "matlab", "sahi hai", "bilkul", "bhai", "scene", "yaar", "यार", "मतलब", "सही है", "बिल्कुल"],
        "confusable_with": ["Punjabi-Influenced Hindi", "Western UP Hindi"],
    },
    {
        "accent_code": "hi_bihari_eastern_up",
        "language_family": "hindi",
        "accent_name": "Bihari / Eastern UP Hindi (Bhojpuri-Awadhi Influenced)",
        "region": "Bihar / Purvanchal / Eastern Uttar Pradesh",
        "phonetic_cues": [
            "Distinct melodic rising-falling phrase cadence with open/rounded final vowels",
            "Strong realization of retroflex flaps and dentalization/merger of 'sh' (श) toward 's' (स) in some speakers",
            "Characteristic first-person plural 'hum' used for singular 'main' and 'humra/tohra' inflectional patterns",
        ],
        "lexical_cues": ["kaahe", "babu", "humra", "theek ba", "ka ho", "ee", "oo", "काहे", "बाबू", "हमरा", "ठीक बा", "हम बोल रहे हैं"],
        "confusable_with": ["Jharkhand / Eastern Hindi", "Awadhi-Influenced Hindi"],
    },
    {
        "accent_code": "hi_haryanvi",
        "language_family": "hindi",
        "accent_name": "Haryanvi-Influenced Hindi",
        "region": "Haryana / Rural Delhi-NCR",
        "phonetic_cues": [
            "Heavy retroflexion including retroflex nasal /ɳ/ and lateral /ɭ/ (e.g., 'paani', 'baalak')",
            "Strong initial-syllable stress, clipped final vowels, and assertive flat-falling intonation",
            "Frequent substitution of 's' for 'h' or 'kya' -> 'ke' in informal speech",
        ],
        "lexical_cues": ["tau", "ghana", "koni", "ke baat", "chhora", "badhiya", "ताऊ", "घणा", "कोनी", "छोरा", "के बात"],
        "confusable_with": ["Rajasthani-Influenced Hindi", "Western UP / Delhi Hindi"],
    },
    {
        "accent_code": "hi_punjabi",
        "language_family": "hindi",
        "accent_name": "Punjabi-Influenced Hindi",
        "region": "Punjab / Chandigarh / North Delhi",
        "phonetic_cues": [
            "Distinctive tonal pitch contour on historically voiced aspirates (gh, jh, dh, bh) inherited from Punjabi",
            "Energetic syllable emphasis, geminated consonants, and open 'o/au' vowel coloring",
            "Crisp alveolar/dental taps and rising sentence-final warmth",
        ],
        "lexical_cues": ["paaji", "oye", "vadhiya", "changa", "sacchi", "ki haal", "tussi", "पाजी", "ओए", "वधिया", "चंगा", "सच्ची"],
        "confusable_with": ["Standard / Delhi Hindi (Khari Boli)", "Haryanvi-Influenced Hindi"],
    },
    {
        "accent_code": "hi_mumbai_bambaiya",
        "language_family": "hindi",
        "accent_name": "Mumbai / Marathi-Influenced Hindi (Bambaiya)",
        "region": "Mumbai / Maharashtra",
        "phonetic_cues": [
            "Marathi-influenced syllable-timed rhythm with crisp unaspirated stops and retroflex /ɭ/",
            "Distinctive colloquial pitch drop on filler tags ('bole to', 'kya', 'na')",
            "Frequent Marathi/Konkani loanwords and simplified grammatical gender agreement",
        ],
        "lexical_cues": ["apun", "bindass", "jhakaas", "bole to", "kantala", "fatak se", "public", "अपुन", "बिंदास", "झकास", "बोले तो", "कंटाला"],
        "confusable_with": ["Gujarati-Influenced Hindi", "Deccani / Hyderabadi Hindi"],
    },
    {
        "accent_code": "hi_rajasthani_marwari",
        "language_family": "hindi",
        "accent_name": "Rajasthani / Marwari-Influenced Hindi",
        "region": "Rajasthan",
        "phonetic_cues": [
            "Prominent vowel nasalization and retroflex lateral /ɭ/ articulation",
            "Distinct implosive or softened voiced stop onset in regional speakers",
            "Polite honorific cadence ending in 'sa' / 'ji'",
        ],
        "lexical_cues": ["mhare", "thare", "ghano", "khamma ghani", "hukum", "koni", "म्हारे", "थारे", "घणो", "खम्मा घणी", "हुकुम"],
        "confusable_with": ["Haryanvi-Influenced Hindi", "Gujarati-Influenced Hindi"],
    },
    {
        "accent_code": "hi_south_deccani",
        "language_family": "hindi",
        "accent_name": "South Indian / Deccani-Influenced Hindi",
        "region": "Hyderabad / Telangana / Karnataka / Tamil Nadu / Kerala",
        "phonetic_cues": [
            "Dravidian/Deccani syllable-timed rhythm with lighter aspiration on voiceless/voiced aspirates",
            "Distinctive Hyderabadi/Deccani intonation ('hau', 'nakko', 'kaiku') or Southern L2 crisp vowel enunciation",
            "Occasional gender/ergative ('ne') simplification in L2 Hindi speakers",
        ],
        "lexical_cues": ["hau", "nakko", "kaiku", "parson", "miyan", "baigan", "idhar aao ji", "हाऊ", "नक्को", "कायकू", "मियां"],
        "confusable_with": ["Mumbai / Marathi-Influenced Hindi (Bambaiya)"],
    },
]


class Store:
    """Thread-safe SQLite store for authentication, memory, English+Hindi rubric, and observability."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_default_rubric()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_threads (
                    id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    user_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (thread_id) REFERENCES chat_threads(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    namespace TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, namespace, key),
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS accent_catalog (
                    accent_code TEXT PRIMARY KEY,
                    language_family TEXT NOT NULL DEFAULT 'english',
                    accent_name TEXT NOT NULL,
                    region TEXT NOT NULL,
                    phonetic_cues_json TEXT NOT NULL,
                    lexical_cues_json TEXT NOT NULL,
                    confusable_with_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS analysis_runs (
                    run_id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    thread_id TEXT NOT NULL,
                    media_source TEXT NOT NULL,
                    detected_language TEXT,
                    detected_accent TEXT,
                    confidence_score REAL,
                    status TEXT NOT NULL,
                    estimated_cost_usd REAL DEFAULT 0.0,
                    report_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS trace_spans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT NOT NULL,
                    span_id TEXT NOT NULL,
                    parent_span_id TEXT,
                    user_id INTEGER NOT NULL,
                    run_id TEXT,
                    name TEXT NOT NULL,
                    start_time_ns INTEGER NOT NULL,
                    end_time_ns INTEGER NOT NULL,
                    duration_ms REAL NOT NULL,
                    outcome TEXT NOT NULL,
                    attributes_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_trace_user ON trace_spans(user_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_trace_run ON trace_spans(run_id);
                """
            )
            # Safe migration if upgrading an older control.db lacking language_family
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(accent_catalog)").fetchall()}
            if "language_family" not in cols:
                conn.execute("ALTER TABLE accent_catalog ADD COLUMN language_family TEXT NOT NULL DEFAULT 'english'")

    def _seed_default_rubric(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            for item in DEFAULT_ACCENT_RUBRIC:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO accent_catalog
                    (accent_code, language_family, accent_name, region, phonetic_cues_json, lexical_cues_json, confusable_with_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["accent_code"],
                        item["language_family"],
                        item["accent_name"],
                        item["region"],
                        json.dumps(item["phonetic_cues"], ensure_ascii=False),
                        json.dumps(item["lexical_cues"], ensure_ascii=False),
                        json.dumps(item["confusable_with"], ensure_ascii=False),
                        now,
                    ),
                )

    # ---------------- Users & RBAC ----------------
    def create_user(self, username: str, password_hash: str, role: UserRole = "user") -> User:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            try:
                cur = conn.execute(
                    "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
                    (username, password_hash, role, now),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Username '{username}' already exists.") from exc
            return User(id=int(cur.lastrowid), username=username, role=role)

    def get_user_auth_row(self, username: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, password_hash, role FROM users WHERE username = ?",
                (username,),
            ).fetchone()
            return dict(row) if row else None

    def list_users(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT id, username, role, created_at FROM users ORDER BY id ASC").fetchall()
            return [dict(r) for r in rows]

    def update_user_role(self, user_id: int, role: UserRole) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))

    # ---------------- Chat Threads & History ----------------
    def ensure_thread(self, user_id: int, thread_id: str, title: str = "New Accent Analysis") -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, user_id FROM chat_threads WHERE id = ?", (thread_id,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO chat_threads (id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (thread_id, user_id, title[:80], now, now),
                )
            elif existing["user_id"] != user_id:
                raise PermissionError("Cannot access another user's conversation thread.")
            else:
                conn.execute("UPDATE chat_threads SET updated_at = ? WHERE id = ?", (now, thread_id))

    def append_message(self, user_id: int, thread_id: str, message: ChatMessage) -> None:
        self.ensure_thread(user_id, thread_id, title=message.content[:60] or "Accent Analysis")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_messages (thread_id, user_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                (thread_id, user_id, message.role, message.content, message.created_at),
            )

    def list_messages(self, user_id: int, thread_id: str, limit: int = 20) -> list[ChatMessage]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content, created_at
                FROM chat_messages
                WHERE user_id = ? AND thread_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (user_id, thread_id, limit),
            ).fetchall()
        return [ChatMessage(role=r["role"], content=r["content"], created_at=r["created_at"]) for r in reversed(rows)]

    def list_threads(self, user_id: int, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, created_at, updated_at FROM chat_threads WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # ---------------- Durable User Memory ----------------
    def write_memory(self, user_id: int, namespace: str, key: str, value: Any) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        encoded = json.dumps(value, ensure_ascii=False, default=str)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (user_id, namespace, key, value_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, namespace, key)
                DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (user_id, namespace, key, encoded, now),
            )
        return {"namespace": namespace, "key": key, "value": value, "updated_at": now}

    def search_memory(self, user_id: int, namespace: str = "accent_preferences", query: str = "", limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT namespace, key, value_json, updated_at
                FROM memories
                WHERE user_id = ? AND namespace = ?
                ORDER BY updated_at DESC LIMIT ?
                """,
                (user_id, namespace, limit),
            ).fetchall()
        items = []
        q = query.strip().lower()
        for r in rows:
            val = json.loads(r["value_json"])
            if q and q not in r["key"].lower() and q not in r["value_json"].lower():
                continue
            items.append({"namespace": r["namespace"], "key": r["key"], "value": val, "updated_at": r["updated_at"]})
        return items

    # ---------------- Governed English & Hindi Accent Rubric ----------------
    def list_accent_rubric(self, query: str = "", language_family: str = "") -> list[dict[str, Any]]:
        with self._connect() as conn:
            if language_family.strip():
                lf = language_family.strip().lower()
                rows = conn.execute(
                    "SELECT * FROM accent_catalog WHERE language_family = ? ORDER BY language_family ASC, accent_name ASC",
                    (lf,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM accent_catalog ORDER BY language_family ASC, accent_name ASC").fetchall()
        results = []
        q = query.strip().lower()
        for r in rows:
            entry = {
                "accent_code": r["accent_code"],
                "language_family": r["language_family"],
                "accent_name": r["accent_name"],
                "region": r["region"],
                "phonetic_cues": json.loads(r["phonetic_cues_json"]),
                "lexical_cues": json.loads(r["lexical_cues_json"]),
                "confusable_with": json.loads(r["confusable_with_json"]),
                "updated_at": r["updated_at"],
            }
            if q and q not in json.dumps(entry, ensure_ascii=False).lower():
                continue
            results.append(entry)
        return results

    def upsert_accent_rubric(
        self,
        accent_code: str,
        accent_name: str,
        region: str,
        phonetic_cues: list[str],
        lexical_cues: list[str],
        confusable_with: list[str],
        language_family: str = "english",
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO accent_catalog
                (accent_code, language_family, accent_name, region, phonetic_cues_json, lexical_cues_json, confusable_with_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(accent_code) DO UPDATE SET
                    language_family = excluded.language_family,
                    accent_name = excluded.accent_name,
                    region = excluded.region,
                    phonetic_cues_json = excluded.phonetic_cues_json,
                    lexical_cues_json = excluded.lexical_cues_json,
                    confusable_with_json = excluded.confusable_with_json,
                    updated_at = excluded.updated_at
                """,
                (
                    accent_code.strip().lower(),
                    language_family.strip().lower() or "english",
                    accent_name.strip(),
                    region.strip(),
                    json.dumps(phonetic_cues, ensure_ascii=False),
                    json.dumps(lexical_cues, ensure_ascii=False),
                    json.dumps(confusable_with, ensure_ascii=False),
                    now,
                ),
            )
        return {
            "accent_code": accent_code.strip().lower(),
            "language_family": language_family.strip().lower() or "english",
            "accent_name": accent_name.strip(),
            "updated_at": now,
        }

    # ---------------- Analysis History ----------------
    def record_analysis_run(
        self,
        run_id: str,
        user_id: int,
        thread_id: str,
        media_source: str,
        detected_language: str,
        detected_accent: str,
        confidence_score: float,
        status: str,
        estimated_cost_usd: float,
        report: dict[str, Any] | None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analysis_runs
                (run_id, user_id, thread_id, media_source, detected_language, detected_accent, confidence_score, status, estimated_cost_usd, report_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    user_id,
                    thread_id,
                    media_source,
                    detected_language,
                    detected_accent,
                    confidence_score,
                    status,
                    estimated_cost_usd,
                    json.dumps(report, ensure_ascii=False, default=str) if report else None,
                    now,
                ),
            )

    def list_analysis_runs(self, user_id: int, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, thread_id, media_source, detected_language, detected_accent, confidence_score, status, estimated_cost_usd, created_at
                FROM analysis_runs WHERE user_id = ? ORDER BY created_at DESC LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # ---------------- OpenTelemetry Trace Spans ----------------
    def insert_span(
        self,
        trace_id: str,
        span_id: str,
        parent_span_id: str | None,
        user_id: int,
        run_id: str | None,
        name: str,
        start_time_ns: int,
        end_time_ns: int,
        duration_ms: float,
        outcome: str,
        attributes: dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO trace_spans
                (trace_id, span_id, parent_span_id, user_id, run_id, name, start_time_ns, end_time_ns, duration_ms, outcome, attributes_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    span_id,
                    parent_span_id,
                    user_id,
                    run_id,
                    name,
                    start_time_ns,
                    end_time_ns,
                    duration_ms,
                    outcome,
                    json.dumps(attributes, default=str),
                    now,
                ),
            )

    def get_traces(self, user_id: int, run_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if run_id:
                rows = conn.execute(
                    """
                    SELECT trace_id, span_id, parent_span_id, run_id, name, start_time_ns, end_time_ns, duration_ms, outcome, attributes_json, created_at
                    FROM trace_spans
                    WHERE user_id = ? AND run_id = ?
                    ORDER BY start_time_ns ASC LIMIT ?
                    """,
                    (user_id, run_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT trace_id, span_id, parent_span_id, run_id, name, start_time_ns, end_time_ns, duration_ms, outcome, attributes_json, created_at
                    FROM trace_spans
                    WHERE user_id = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (user_id, limit),
                ).fetchall()
        return [
            {
                "trace_id": r["trace_id"],
                "span_id": r["span_id"],
                "parent_span_id": r["parent_span_id"],
                "run_id": r["run_id"],
                "name": r["name"],
                "start_time_ns": r["start_time_ns"],
                "end_time_ns": r["end_time_ns"],
                "duration_ms": r["duration_ms"],
                "outcome": r["outcome"],
                "attributes": json.loads(r["attributes_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
