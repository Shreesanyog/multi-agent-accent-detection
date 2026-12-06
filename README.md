# Multi-Agent Accent Detection System (English + Hindi | Enterprise Agentic AI)

An enterprise-grade, dynamic **LangGraph** multi-agent application that analyzes spoken **English and Hindi/Hinglish** from publicly accessible video/audio URLs (**YouTube, Loom, direct MP4/MP3/WAV**, or admin-uploaded local samples), produces an explainable accent classification report with calibrated confidence scores, acoustic & linguistic evidence, and alternative accent hypotheses — engineered specifically for **CPU-only corporate laptops without system FFmpeg, without GPU Whisper, and without `httpx`**, powered exclusively by **Gemini 2.5 Flash**.

## Key Architectural Highlights

1. **English + Hindi Accent Support (With Optional Strict English-Only Toggle):**
   - **English Accents:** General American (US), British English (RP / Southern England), Indian English, Australian English, Canadian English, Scottish / Irish English, Continental European English (L2).
   - **Hindi Regional Accents:** Standard / Delhi Hindi (Khari Boli), Bihari / Eastern UP Hindi (Bhojpuri-Awadhi Influenced), Haryanvi-Influenced Hindi, Punjabi-Influenced Hindi, Mumbai / Marathi-Influenced Hindi (Bambaiya), Rajasthani / Marwari-Influenced Hindi, South Indian / Deccani-Influenced Hindi.
   - **Sidebar Mode Toggle:** Switch anytime between **`English + Hindi Accents (Default)`** and **`Strict English-Only (Assignment Mode)`** to satisfy strict assignment evaluators without editing code.
   - **Cross-Language Critic Gate:** Even in bilingual mode, `audit_accent_evidence` blocks English accent labels on Hindi audio (and vice versa) and gates unsupported languages (e.g., Spanish/French).

2. **Corporate Laptop Safe — Zero System `ffmpeg`, Zero GPU `whisper`, Zero `httpx`:**
   - **HTTP Transport:** Direct MP4/MP3/WAV probing and bounded streaming downloads use **Python's built-in `urllib.request`** (zero `httpx` in codebase or dependencies), automatically honoring corporate `HTTP_PROXY`/`HTTPS_PROXY` settings and re-validating redirect destinations against SSRF.
   - **Video-to-Audio Decoding:** `yt-dlp` downloads audio-only streams (`postprocessors=[]`) and **PyAV (`pip install av`)** decodes/resamples in-process via FFmpeg C libraries bundled inside its Python wheel (with stdlib `wave` fallback for WAV files).
   - **Speech-to-Text & Phonetic Listening:** Uses free `youtube-transcript-api` captions first ($0) and bounded `gemini-2.5-flash` native audio (`<=45s` speech clip, max 2 audio calls/run) + $0 CPU acoustic DSP (`numpy`/`scipy`).

3. **Truly Dynamic Agentic Orchestration, MCP, RBAC & Observability:**
   - `SupervisorOrchestrator` plans dynamic multi-wave DAGs validated via Kahn's algorithm; `edges.py` fans out parallel waves via LangGraph `Send("worker", ...)`; all 8 specialist agents dynamically choose tools via structured `ToolChoice`.
   - `bcrypt` RBAC (`admin`/`analyst`/`user`), SSRF IP/DNS guard, frozen `ToolContext` + 5 FastMCP `streamable-http` adapters (`8201–8205`), local OpenTelemetry span waterfall, and 6-tab Streamlit UI.

## Quick Start (Windows / Corporate Laptop)

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[dev]"

copy .env.example .env
# Edit .env and set GEMINI_API_KEY=...

python scripts/bootstrap.py
pytest
streamlit run src/accent_platform/ui/app.py
```
