# Open-Source TTS Setup & Switching Guide (macOS Apple Silicon)

`generate_audio.py`, `build_lesson.py`, and `serve.py` support three local open-source TTS engines and let you switch freely via `--engine qwen | chatterbox | piper | auto | none`, or re-voice any individual clip live from the browser (waveform button on every audio player when running `serve.py`).

## Quick Comparison

| Flag | Model | Languages | Best For |
| :--- | :--- | :--- | :--- |
| `--engine qwen` | **Qwen3-TTS** (`0.6b`, `1.7b`, `1.7b-design`; Apache 2.0) | 10 languages: DE, EN, FR, ES, IT, PT, RU, ZH, JA, KO | Expressive intonation, 9 preset speakers, or text-described native voices via `1.7b-design` |
| `--engine chatterbox` | **Chatterbox Multilingual** (`chatterbox-multilingual-v3`; MIT) | 23 languages (incl. DE, EN, ES, FR, IT, NL, PL, PT, RU, SV, TR, JA, KO, ZH) | Expressive conversational delivery and optional zero-shot voice cloning (`--chatterbox-ref`) |
| `--engine piper` | **Piper TTS** (MIT, ONNX CPU) | 50+ languages | Blazing fast (~3–5 sec/lesson), ~60 MB voice files, crisp learner diction |
| `--engine auto` | Auto-select | All | Uses `qwen` -> `chatterbox` -> `piper` depending on installed packages and target language |
| `--engine none` | Skip synthesis | All | Fast HTML rebuild (reuses existing `audio/manifest.json` if present) |

List all built-in sizes, speakers, and curated Piper voices at any time:
```bash
python3 .agents/skills/language-lesson-builder/scripts/generate_audio.py --list-voices
```

---

## 1. Qwen3-TTS (`mlx-audio`) — Size & Voice Options

Choose size via `--qwen-size`:
- `0.6b` *(default)* -> `mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` (fast)
- `1.7b` -> `mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit` (richer, cleaner intonation)
- `1.7b-design` -> `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit` (custom voice from `--qwen-instruct` text description, great for native non-English accents)

9 built-in `CustomVoice` speakers (`--qwen-speaker` / `--qwen-female-speaker`):
- **Male:** `Ryan`, `Aiden`, `Uncle_Fu`, `Dylan`, `Eric`
- **Female:** `Serena`, `Vivian`, `Ono_Anna`, `Sohee`

```bash
# Fast 0.6B with custom speakers
uv run --python 3.12 --with mlx-audio \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson examples/berlin-coffee-shop/lesson.json \
  --engine qwen --qwen-size 0.6b --qwen-speaker Aiden --qwen-female-speaker Vivian

# Higher quality 1.7B
uv run --python 3.12 --with mlx-audio \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson examples/berlin-coffee-shop/lesson.json \
  --engine qwen --qwen-size 1.7b

# VoiceDesign 1.7B (describe ideal native narrator voice)
uv run --python 3.12 --with mlx-audio \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson examples/berlin-coffee-shop/lesson.json \
  --engine qwen --qwen-size 1.7b-design \
  --qwen-instruct "Native German studio narrator, warm and crystal-clear pronunciation"
```

---

## 2. Chatterbox Multilingual (`mlx-audio`)

Supports 23 languages (`ar, da, de, el, en, es, fi, fr, he, hi, it, ja, ko, ms, nl, no, pl, pt, ru, sv, sw, tr, zh`) with zero-shot voice cloning from a 5–10 sec WAV clip. If `--chatterbox-ref` is omitted, a clean ~6-second studio reference voice is automatically generated and cached under `~/.cache/language-lesson-builder/chatterbox-refs/` (using Piper if installed, or macOS `say`):

```bash
uv run --python 3.12 --with mlx-audio --with piper-tts \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson examples/berlin-coffee-shop/lesson.json \
  --engine chatterbox

# Optional custom zero-shot voice cloning:
#   --chatterbox-ref path/to/sample.wav
# Optional checkpoint override:
#   --chatterbox-model mlx-community/chatterbox-multilingual-v3
```

---

## 3. Piper TTS (`piper-tts`)

Fast ONNX CPU synthesis across 50+ languages. Voices auto-download to `~/.cache/language-lesson-builder/piper-voices/`.

```bash
uv run --python 3.12 --with piper-tts \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson examples/berlin-coffee-shop/lesson.json \
  --engine piper --piper-voice de_DE-thorsten-high
```

Popular German Piper voices: `de_DE-thorsten-high`, `de_DE-thorsten_emotional-medium`, `de_DE-eva_k-x_low`, `de_DE-kerstin-low`, `de_DE-ramona-low`, `de_DE-karlsson-low`.

---

## Live Per-Clip Re-Voicing in the Browser (`serve.py`)

If one specific sentence or word sounds off, start `serve.py` with all TTS engines enabled and click the **waveform voice button** on that clip's audio player to regenerate just that clip with another model or voice (the chosen model/voice is remembered per clip):

```bash
uv run --python 3.12 --with mlx-lm --with mlx-audio --with piper-tts \
  .agents/skills/language-lesson-builder/scripts/serve.py
```

---

## Packaging Modes (Folder vs. Single-File `--embed`)

- **Default (Folder):** writes `<out-dir>/index.html` + `<out-dir>/audio/*.m4a` (macOS `afconvert` 48 kbps AAC) or `*.mp3` (if `ffmpeg` is installed).
- **Standalone (`--embed`):** also writes `<out-dir>/<lesson-id>-standalone.html` with every audio clip embedded as a base64 data URI.

## Audio Caching
Every clip is hashed by `(engine, voice, format, gender, text)` in `audio/.audio-cache.json`. Switching engines, Qwen sizes, or voices automatically invalidates the cache signature and regenerates cleanly.
