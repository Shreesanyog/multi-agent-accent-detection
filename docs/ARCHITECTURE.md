# System Architecture — Multi-Agent English & Hindi Accent Detection Platform

## Dynamic Wave Execution Flow

```text
START
  |
  v
supervisor_node (Gemini 2.5 Flash -> SupervisorPlan + Deterministic Kahn DAG Validation)
  |
  +-- [failed] ------------------------------------------+
  v [planned]                                            |
dispatch_node --(Send parallel workers)--> worker_node   |
  ^                                           |          |
  |                                  SpecialistAgent.run()
  |                                  (Dynamic ToolChoice)
  |                                           |          |
  |                                    Clients -> ToolServer -> tools/*.py
  |                                           |          |
  |                                           v          |
  +--------(more waves ready)----------- join_node       |
                                              |          |
                                      [done or blocked]  |
                                              v          v
                                         synthesis_node (AccentReport + Deterministic Caveats)
                                              |
                                              v
                                             END
```

## Corporate Security & Dependency Guarantees
- **No `httpx`:** Direct media HEAD probing and chunked streaming downloads use Python stdlib `urllib.request`, automatically inheriting corporate proxy configuration and re-validating redirect URLs against SSRF.
- **No system `ffmpeg.exe`:** `yt-dlp` fetches audio-only tracks with `postprocessors=[]` and PyAV (`av`) decodes in-process.
- **No GPU Whisper:** Zero-cost YouTube captions first, bounded `gemini-2.5-flash` inline WAV audio fallback (`<=45s`), and $0 NumPy/SciPy acoustic DSP.
- **English + Hindi Governance:** Governed rubric in `control.db` covers 7 English accents and 7 Hindi regional accents (extensible by Admins via UI), audited by deterministic language-family and modality-conflict gates in `audit_accent_evidence`.
