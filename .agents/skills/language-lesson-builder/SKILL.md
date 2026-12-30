---
name: language-lesson-builder
description: >-
  Turns foreign-language content (book page photos, texts, articles, dialogues,
  subtitles, or vocabulary lists) into interactive offline HTML lessons with 10
  exercise formats and open-source TTS audio (Qwen3-TTS, Chatterbox Multilingual,
  or Piper TTS). Use when the user wants to create a language learning HTML page,
  interactive workbook, or exercises from foreign-language material.
---

# Language Lesson Builder

Convert any foreign-language source material into a polished, self-contained interactive HTML lesson folder (`index.html` + `audio/*`, with optional `--embed` single-file HTML) using a **JSON-driven engine** and **open-source TTS** (**Qwen3-TTS**, **Chatterbox Multilingual**, or **Piper TTS**).

## Workflow

### Step 1 — Extract, Scope & Check Personal Vocabulary Bank
1. Read/transcribe the source carefully (images, pasted text, articles, dialogues, or subtitles). Preserve authentic orthography, punctuation, and bolded/highlighted target vocabulary.
2. Detect:
   - `targetLang` (BCP-47, e.g. `de-DE`, `en-US`, `es-ES`, `fr-FR`)
   - `nativeLang` (language of explanations/translations — match the user's language, e.g. `ru`)
   - Estimated CEFR level (`A1`, `A1–A2`, `B1`, etc.)
3. **Check the auto-populating vocabulary bank BEFORE choosing words:**
   ```bash
   python3 .agents/skills/language-lesson-builder/scripts/vocab_bank.py summary --lang <targetLang>
   ```
   - If the user attached a `vocab-progress-<lang>.json` file or told you words they already know, import/update them first via `vocab_bank.py import-progress` or `vocab_bank.py set-status`.
   - **`KNOWN` words:** keep in `reader` as quiet clickable hints (the engine automatically dims them and excludes them from Flashcards), and **do NOT** include them in `matchingRounds`.
   - **`REVIEW` / `LEARNING` words:** if they reappear naturally in the new text, reuse their exact `id`/`lemma` so they surface as spaced review (`↻ Review`) with the new example sentence appended to `vocab/<targetLang>.json`.
   - **Focus Flashcards & Matching on genuinely NEW words** (plus 2–4 returning `review` words).
4. **Chunking rule for long inputs:** If the source exceeds ~5 book pages (~1,200–1,500 words), **split it into a series of lessons** of **3–5 pages each** (e.g., `lessons/<slug>-part-1/`, `lessons/<slug>-part-2/`) and link them via `meta.series` (`current`, `total`, `seriesTitle`, `prevUrl`, `nextUrl`). Confirm the split with the user before generating all parts.

### Step 2 — Author `lesson.json`
Create `lessons/<lesson-slug>/lesson.json` following:
- Schema: [lesson-schema.json](./references/lesson-schema.json)
- Exercise design rules: [exercise-catalog.md](./references/exercise-catalog.md)

Ensure every lesson includes all 10 interactive formats with free navigation:
1. **Interactive Reader** (`reader` + `wordGlossary`) — source text with `{{vocabId|surface}}` annotations, natural paragraph translations, AND a compact `wordGlossary` mapping remaining content words (lowercase → `{ lemma, tr, pos }`) so **every** word is clickable offline and any highlighted phrase can be added to the personal vocabulary bank (with optional instant local **Qwen3.5 4B** analysis + **Piper TTS** via `serve.py`).
2. **Flashcards** (`vocab`) — 12–28 target words/phrases with base forms, articles/POS tags, concise grammar notes, and exact examples from the text.
3. **Word Matching** (`matchingRounds`) — 2–3 rounds of 6 pairs each.
4. **Gap Fill** (`gapFill`) — 6–8 contextual sentences (supports both Word Bank and Keyboard Typing with `meta.specialChars`).
5. **Sentence Builder** (`sentenceBuilder`) — 5–6 word-order sentences targeting key syntax of the target language.
6. **Grammar Sorting** (`sortingModes`) — 2 language-specific sorting modes (e.g. for German: `der/die/das` + Perfekt `haben/sein`; for English: prepositions / verb forms).
7. **Reading Check** (`readingCheck`) — 5–6 True/False/Not Given statements with exact quote proof + 3 multiple-choice plot questions.
8. **Listening Lab** (`listening`) — 4 audio comprehension choices + 2 short dictations.
9. **Dialogue Role-play** (`dialogues`) — 2 scenes with `gender: "male" | "female"` hints per turn (so Qwen3-TTS assigns distinct character voices).
10. **Spot the Mistake** (`spotMistake`) — 5–6 realistic learner errors with clickable token repair and rule explanation.

### Step 3 — Validate, Generate Open-Source TTS Audio & Build Automatically
You MUST run [build_lesson.py](./scripts/build_lesson.py) yourself so the user receives a ready-to-open lesson with real generated audio — **never** leave audio generation as manual CLI commands for the user to run.

Engine selection rules:
- Honor the user's explicit choice (`--engine qwen`, `--engine chatterbox`, or `--engine piper`, plus `--qwen-size 0.6b|1.7b|1.7b-design`, `--qwen-speaker`, `--qwen-female-speaker`, `--qwen-instruct`, `--piper-voice`, `--chatterbox-ref`, and `--embed`).
- Otherwise default to **Qwen3-TTS** (`--engine qwen --qwen-size 0.6b`) on Apple Silicon Macs when `targetLang` is one of Qwen's 10 languages (`de, en, fr, es, it, pt, ru, zh, ja, ko`), **Chatterbox Multilingual** (`--engine chatterbox`) for its 23 languages when desired, and **Piper TTS** (`--engine piper`) for all other languages (50+ supported) or fastest synthesis.
- If the user dislikes a voice or pronunciation, immediately re-run `build_lesson.py` with another `--qwen-size` (`1.7b` or `1.7b-design`), another speaker, `--engine chatterbox`, or `--engine piper` — `lesson.json` stays untouched and the audio cache automatically regenerates for the new engine/voice.
- If the preferred engine fails in the environment, automatically fall back to another open-source engine rather than shipping a silent lesson. Only use `--engine none` if the user explicitly asks to skip audio.

Run validation first, then build with `uv run` (isolated Python 3.12 env, zero global installs):

```bash
# 1. Validate lesson.json
python3 .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson lessons/<slug>/lesson.json --validate-only

# 2a. Qwen3-TTS (choose --qwen-size 0.6b | 1.7b | 1.7b-design and speakers)
uv run --python 3.12 --with mlx-audio \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson lessons/<slug>/lesson.json --engine qwen --qwen-size 1.7b --qwen-speaker Ryan --qwen-female-speaker Serena

# 2b. Chatterbox Multilingual (23 languages, optional --chatterbox-ref ref.wav)
uv run --python 3.12 --with mlx-audio --with piper-tts \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson lessons/<slug>/lesson.json --engine chatterbox

# 2c. Piper TTS (fast CPU ONNX, 50+ languages, optional --piper-voice)
uv run --python 3.12 --with piper-tts \
  .agents/skills/language-lesson-builder/scripts/build_lesson.py \
  --lesson lessons/<slug>/lesson.json --engine piper

# Add --embed when the user wants a single self-contained HTML file as well
```

For full TTS options, custom voices, and troubleshooting, read [tts-setup.md](./references/tts-setup.md).

### Step 4 — Verify the Output
1. Confirm `build_lesson.py` exited with code `0` and zero validation errors. Notice it automatically updates `vocab/<targetLang>.json` and rebuilds the master vocabulary hub `vocab/<targetLang>.html`.
2. Confirm `<out-dir>/index.html`, `<out-dir>/audio/*`, `vocab/<targetLang>.json`, and `vocab/<targetLang>.html` exist and are non-empty.
3. Verify embedded JS syntax (e.g., via `node` or macOS `jsc`) if you modified a template.
4. Report clickable `file://` paths to `index.html`, `vocab/<targetLang>.html` (and standalone HTML if `--embed` was used), plus the TTS engine/voice and vocab bank counts (`new` / `repeat` / `known`).
