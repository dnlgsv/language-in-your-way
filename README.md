# Language in Your Way

A portable **AI Agent Skill** (`language-lesson-builder`) that turns any foreign-language material—book page photos, articles, dialogues, subtitles, or vocabulary lists—into an interactive, offline-ready HTML workbook with **10 exercise formats**, **local open-source TTS audio** (**Qwen3-TTS**, **Chatterbox Multilingual**, and **Piper TTS**), an **auto-populating personal vocabulary bank**, and **LingQ-style click/highlight phrase learning**.

Works with **Antigravity**, **Claude Code**, **Codex CLI**, and **Cursor**.

---

## Features

- **10 Interactive Exercise Formats** (free navigation, per-exercise reset, dark/light theme, mobile responsive):
  1. **Interactive Reader** — clickable highlighted vocabulary, word-by-word mini-glossary (100% offline), highlight-any-phrase popover, paragraph audio players, and toggleable translations.
  2. **3D Flashcards** — gender/POS color-coding, "I Know This" / "Review Later" deck logic, and spaced-review badges (`New`, `Review`).
  3. **Word Matching** — multi-round pairing with instant audio playback.
  4. **Fill in the Gaps** — switchable between Word Bank chips and Keyboard Typing (with target-language special-character buttons).
  5. **Sentence Builder** — word-order reconstruction targeting core syntax.
  6. **Grammar Sorting** — language-specific categorization (e.g. `der/die/das`, `haben/sein`, separable prefixes) with step-by-step explanations.
  7. **Reading Comprehension** — True / False / Not Mentioned (with exact quote proofs) + Multiple Choice.
  8. **Listening Lab** — audio comprehension + dictation with scrubbable players and adjustable playback speed (`0.5x`–`1.5x`).
  9. **Dialogue Role-Play** — chat-style interactive scenes with distinct male/female voices in Qwen3-TTS and feedback before advancing.
  10. **Spot the Mistake** — click the erroneous word and fix realistic learner errors.
- **Per-Clip Audio Player:** Every audio clip includes Play/Pause, a custom scrubbable progress slider with timestamps, independent speed control (`0.5×`–`1.5×`) with pitch preservation, and a **live waveform voice-switch button** (when running `serve.py`) to instantly re-voice any clip with another TTS model or voice (remembered per clip).
- **Open-Source Local TTS (Fully Switchable):**
  - **Qwen3-TTS** (`mlx-audio` on Apple Silicon) — choose size (`0.6b`, `1.7b`, or `1.7b-design` VoiceDesign) and voice (9 preset speakers or custom text description) across 10 major languages.
  - **Chatterbox Multilingual** (`mlx-audio`, MIT) — expressive speech across 23 languages with optional zero-shot voice cloning.
  - **Piper TTS** (`piper-tts`, ONNX CPU) — blazing fast (~3–5 sec/lesson), 50+ languages, tiny ~60 MB voice models.
  - Output as a lightweight folder (`index.html` + `audio/*.m4a` or `*.mp3`) **or** add `--embed` for a single self-contained standalone `.html` file.
- **Auto-Populating Personal Vocabulary Bank (`vocab/<lang>.json` + `vocab/<lang>.html`):**
  - Deduplicates words by lemma across all lessons, collects real example sentences from every chapter, and generates a unified **My Vocabulary** hub with cross-lesson Flashcards, Matching, and incremental Anki `.tsv` export.
  - Mastered (`known`) words automatically become subtle quiet hints in future readers and are skipped from Flashcards & Matching.
- **Click Any Word / Highlight Any Phrase:**
  - Offline (`file://`): instant single-word lookup from the lesson's `wordGlossary` + manual or pending-AI phrase capture.
  - Live local server (`serve.py`): real-time progress auto-sync + 1-click local LLM analysis (**Qwen3.5 4B** via `mlx-lm` on Apple Silicon) + instant **Piper TTS** audio synthesis.

---

## Quick Start (2 Minutes)

### Prerequisites
- **macOS (Apple Silicon)** — uses built-in `afconvert` for compact `.m4a` audio and MLX for local Qwen3-TTS / Qwen3.5 4B models.
- [uv](https://docs.astral.sh/uv/) (handles Python 3.12 and isolated environments automatically — no global `pip install` needed):
  ```bash
  brew install uv
  ```

### 1. Clone & Open in Your AI Coding Agent
```bash
git clone https://github.com/dnlgsv/language-in-your-way.git
cd language-in-your-way
```

The skill is automatically discovered by:
- **Antigravity / Codex CLI / Cursor:** `.agents/skills/language-lesson-builder/SKILL.md`
- **Claude Code:** `.claude/skills/language-lesson-builder` (symlinked to `.agents/skills/language-lesson-builder`)

### 2. Ask Your AI Agent to Create a Lesson
Drop photos of book pages, paste an article, or provide a dialogue and prompt:
> *"Create an interactive German lesson from these pages using Piper TTS."*
> *"Build a Spanish B1 lesson from this article with Qwen3-TTS and also output a standalone single-file HTML."*

The agent automatically checks your `vocab/<lang>.json`, splits long inputs into 3–5 page lessons, generates `lesson.json`, synthesizes audio, updates your vocabulary hub, and verifies the output.

---

## Try the Included Sample Lesson

An original, copyright-free A1–A2 German sample lesson lives in [examples/berlin-coffee-shop/](examples/berlin-coffee-shop/):

```bash
# Build with Piper TTS (fast CPU, ~60 MB voice auto-downloaded on first run)
uv run --python 3.12 --with piper-tts \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson examples/berlin-coffee-shop/lesson.json \
  --engine piper --no-vocab-sync

# Or build with Qwen3-TTS (pick --qwen-size 0.6b | 1.7b | 1.7b-design and speakers)
uv run --python 3.12 --with mlx-audio \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson examples/berlin-coffee-shop/lesson.json \
  --engine qwen --qwen-size 1.7b --qwen-speaker Ryan --qwen-female-speaker Serena --no-vocab-sync

# Or build with Chatterbox Multilingual (23 languages; auto-creates a voice reference if --chatterbox-ref is omitted)
uv run --python 3.12 --with mlx-audio --with piper-tts \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson examples/berlin-coffee-shop/lesson.json \
  --engine chatterbox --no-vocab-sync

# Add --embed to also produce a single self-contained standalone HTML file
```

Then open `examples/berlin-coffee-shop/index.html` in any browser.

---

## Live Auto-Sync + Instant AI Phrase Lookup (`serve.py`)

Lessons work 100% offline via `file://` (with JSON progress export/import). Run `serve.py` whenever you want real-time saving to `vocab/<lang>.json` and 1-click AI phrase breakdown + audio while reading:

```bash
# Full mode: Qwen3.5 4B (mlx-lm) + Qwen3-TTS/Chatterbox (mlx-audio) + Piper (piper-tts)
uv run --python 3.12 --with mlx-lm --with mlx-audio --with piper-tts \
  .agents/skills/language-lesson-builder/scripts/serve.py

# Switch local MLX LLM (e.g. Qwen3.5 9B or Gemma 4 E4B)
uv run --python 3.12 --with mlx-lm --with mlx-audio --with piper-tts \
  .agents/skills/language-lesson-builder/scripts/serve.py \
  --llm-model mlx-community/gemma-4-e4b-it-4bit

# Sync-only mode (Python stdlib, no LLM/TTS)
python3 .agents/skills/language-lesson-builder/scripts/serve.py --no-llm --no-tts
```

Then open `http://127.0.0.1:8765/vocab/` or any lesson under `http://127.0.0.1:8765/lessons/...`.

---

## Repository Structure

```text
.agents/skills/language-lesson-builder/
├── SKILL.md                      # Main AI skill instructions
├── references/
│   ├── exercise-catalog.md       # Pedagogical guidelines for all 10 formats
│   ├── lesson-schema.json        # Formal JSON Schema for lesson.json
│   └── tts-setup.md              # Qwen3-TTS, Chatterbox & Piper TTS setup guide
├── resources/
│   ├── lesson-engine.html        # Self-contained interactive lesson engine
│   └── vocab-hub.html            # Master cross-lesson vocabulary hub template
└── scripts/
    ├── build_lesson.py           # Validation, TTS synthesis, vocab sync & HTML build
    ├── generate_audio.py         # Pluggable Qwen3-TTS / Chatterbox / Piper TTS generator
    ├── vocab_bank.py             # Personal vocabulary lexicon & hub builder
    └── serve.py                  # Optional local auto-sync + LLM/TTS re-voice server

.claude/skills/language-lesson-builder -> ../../.agents/skills/language-lesson-builder
examples/berlin-coffee-shop/      # Original copyright-free A1–A2 sample lesson
lessons/                          # Your generated lessons (gitignored)
vocab/                            # Your personal vocabulary banks & hubs (gitignored)
tests/test_pipeline.py            # Automated unit & HTTP API tests
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
