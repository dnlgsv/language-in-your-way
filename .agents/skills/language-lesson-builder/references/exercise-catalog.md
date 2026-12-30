# Exercise Catalog & Pedagogical Guidelines

Every generated lesson uses all **10 exercise formats** with free navigation, grounded 100% in the source material.

## 1. Interactive Reader (`reader`)
- Split text into logical pages/scenes (`pageLabel`) and readable paragraphs (3–8 lines per paragraph).
- Wrap every target vocabulary item inside the text with `{{vocabId|exact surface form}}`.
- Every `vocabId` used in `reader` **must** exist in `vocab`.
- Provide an idiomatic, natural translation in `nativeLang` for each paragraph.

## 2. Vocabulary & Flashcards (`vocab`) + Personal Vocabulary Bank
- Aim for **12–28 items** per 3–5 page lesson. Prioritize bolded words from graded readers, high-frequency expressions, separable/phrasal verbs, and collocations.
- Always run `vocab_bank.py summary --lang <targetLang>` before finalizing `vocab`:
  - **Known words (`status: "known"`)**: keep in `reader` only if helpful as a quiet tooltip hint (rendered subtly and excluded from Flashcards & Matching automatically).
  - **Review/Learning words**: if they naturally recur in the new text, reuse their existing `id`/`lemma` so the learner gets spaced review in a fresh context (`↻ Review`) and `vocab/<targetLang>.json` collects multiple real examples.
- Include `audioText` whenever `word` contains parentheses or ellipses that would sound awkward in TTS (e.g., `word: "vorbereiten (bereiten ... vor)"` → `audioText: "vorbereiten"`).
- Always include a concise, memorable `note` (grammar rule, case, preposition, or false friend) and the verbatim `example` from the source.

## 3. Word Matching (`matchingRounds`)
- Group into **2–3 rounds of 6 pairs** each (by theme or story progression). Never dump 20 pairs onto one screen.
- Avoid near-synonyms in the same round so every pair is unambiguous.

## 4. Gap Fill (`gapFill`)
- **6–8 sentences** drawn from or closely modeled on the source.
- Keep blanks unambiguous: each blank should have one clear right answer (especially important for Keyboard Typing mode!).
- Include `meta.specialChars` for diacritics:
  - German: `["ä","ö","ü","ß","Ä","Ö","Ü"]`
  - Spanish: `["á","é","í","ó","ú","ü","ñ","¿","¡"]`
  - French: `["é","è","ê","ë","à","â","ç","î","ï","ô","ù","û","œ"]`
  - English: `[]`

## 5. Sentence Builder (`sentenceBuilder`)
- **5–6 sentences** (6–11 tokens each; attach trailing punctuation to the last token or comma to the preceding token).
- Target the hardest syntax patterns in the text (e.g. German separable verbs & `weil/dass/bevor`; English questions/conditionals; French negation/object pronouns).

## 6. Grammar Sorting (`sortingModes`)
- Provide **2 language-specific sorting modes** (8–12 unambiguous items each):
  - **German:** (a) Articles `der / die / das` (singular nouns only — never mix plural-only nouns!) + (b) Perfekt auxiliary `haben / sein` (or `Akkusativ / Dativ` prepositions).
  - **English:** (a) Prepositions `in / on / at` or `for / since` + (b) Regular vs. irregular past forms / countable vs. uncountable.
  - **Spanish / French / Italian:** (a) Gender `el / la` (`le / la`) + (b) `ser / estar` or `avoir / être` in Passé Composé.
- Use bucket classes `bucket-blue`, `bucket-pink`, `bucket-green`, `bucket-purple`, `bucket-amber`.

## 7. Reading Check (`readingCheck`)
- **5–6 True / False / Not Given** statements (`tfng`) — include at least 1 genuine `Not Given` item (plausible detail not stated in the text) so the learner truly reads carefully. Always supply the verbatim `quote` proof.
- Customize `tfLabels` to match the target language (e.g. `Richtig / Falsch / Steht nicht im Text` for German; `True / False / Not Mentioned` for English).
- **3 Multiple Choice** comprehension questions (`mcq`) testing cause/effect and plot details.

## 8. Listening Lab (`listening`)
- **4 comprehension items** (`type: "choice"`): short natural sentences (5–14 words) from the chapter; options in `nativeLang` (or target language for B1+).
- **2 short dictation items** (`type: "dictation"`): either a 1-word fill-in template or a crisp 4–6 word sentence.

## 9. Dialogue Role-play (`dialogues`)
- **2 scenes** (2–4 interactive learner turns per scene).
- Every interactive turn has 3 options: 1 natural correct line (`ok: true`), 1 grammatically flawed distractor, and 1 contextually wrong distractor — each with an instructive `note`.
- Add `"gender": "male"` or `"female"` on turns so Qwen3-TTS voices different characters cleanly.

## 10. Spot the Mistake (`spotMistake`)
- **5–6 sentences** with **one** clear, realistic learner mistake (word order, auxiliary verb, article/case, preposition, separable prefix, tense).
- Verify `errorIndex` matches the exact 0-based index in `words` and exactly one option has `ok: true`.

## Splitting Long Source Material
- Target **3–5 book pages (~600–1,400 words)** per lesson.
- For longer chapters/books, create sibling folders:
  - `lessons/<book>-ch1-part-1/`
  - `lessons/<book>-ch1-part-2/`
- Populate `meta.series` with `prevUrl` (`../<prev>/index.html`) and `nextUrl` (`../<next>/index.html`) so learners can step through the series seamlessly.
