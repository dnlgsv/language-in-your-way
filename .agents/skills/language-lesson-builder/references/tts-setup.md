# Open-Source TTS Setup & Switching Guide

`generate_audio.py` and `build_lesson.py` support two local open-source TTS engines and let you switch freely via `--engine qwen | piper | auto | none`.

## Quick Comparison & When to Pick Which

| Flag | Model | Languages | Best For |
| :--- | :--- | :--- | :--- |
| `--engine qwen` | **Qwen3-TTS** (Apache 2.0) | 10 languages: DE, EN, FR, ES, IT, PT, RU, ZH, JA, KO | Highest naturalness, multi-character dialogue voices (male/female), Apple Silicon (`mlx-audio`) or NVIDIA GPU (`qwen-tts`) |
| `--engine piper` | **Piper TTS** (MIT, ONNX) | 50+ languages | Blazing fast CPU synthesis (~3–5 sec per lesson), tiny ~60 MB voice files, languages outside Qwen's top 10 |
| `--engine auto` | Auto-select | All | Uses Qwen3-TTS when installed and language is supported; otherwise uses Piper TTS |
| `--engine none` | Skip TTS | All | Rebuilds HTML fast (reuses existing `audio/manifest.json` if present, or falls back to browser TTS) |

---

## Running Without Global Installs (Recommended: `uv`)

`uv` creates cached, isolated Python 3.12 environments automatically (recommended on macOS where system Python may be 3.14+):

### Option A — Piper TTS (fast CPU, works everywhere)
```bash
uv run --python 3.12 --with piper-tts \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson examples/berlin-coffee-shop/lesson.json \
  --engine piper
```

Override voice if desired (full list on `huggingface.co/rhasspy/piper-voices`):
```bash
uv run --python 3.12 --with piper-tts \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson examples/berlin-coffee-shop/lesson.json \
  --engine piper --piper-voice de_DE-eva_k-x_low
```

### Option B — Qwen3-TTS on Apple Silicon Mac (`mlx-audio`)
```bash
uv run --python 3.12 --with mlx-audio \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson examples/berlin-coffee-shop/lesson.json \
  --engine qwen
```

Pick the larger 1.7B model or custom preset speakers (`Ryan`, `Aiden`, `Vivian`, `Serena`, `Uncle_Fu`, `Dylan`, `Eric`, `Ono_Anna`, `Sohee`):
```bash
uv run --python 3.12 --with mlx-audio \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson examples/berlin-coffee-shop/lesson.json \
  --engine qwen \
  --qwen-model mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit \
  --qwen-speaker Ryan \
  --qwen-female-speaker Serena
```

---

## Packaging Modes (Folder vs. Single-File `--embed`)

- **Default (Folder):** writes `<out-dir>/index.html` + `<out-dir>/audio/*.m4a` (macOS `afconvert`) or `*.mp3` (if `ffmpeg` is installed) or `*.wav`.
- **Standalone (`--embed`):** *also* writes `<out-dir>/<lesson-id>-standalone.html` with every audio clip embedded as a base64 `data:audio/...` URI so you can share or open a single file anywhere.

```bash
# Example: Piper + single-file standalone HTML
uv run --python 3.12 --with piper-tts \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson examples/berlin-coffee-shop/lesson.json \
  --engine piper --embed
```

## Audio Caching & Compression
- Every clip is hashed by `(engine, voice, format, gender, text)` in `audio/.audio-cache.json`. Re-running after editing 2 lines only regenerates those 2 clips!
- Switching `--engine piper` ↔ `--engine qwen` automatically updates the cache signature and re-synthesizes with the new engine.
- Compression priority (`--format auto`): `ffmpeg` → `.mp3` (48 kbps) → macOS `afconvert` → `.m4a` (AAC 48 kbps) → `.wav`.
