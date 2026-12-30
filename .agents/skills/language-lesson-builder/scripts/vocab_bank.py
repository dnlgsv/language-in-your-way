#!/usr/bin/env python3
"""Auto-populating personal vocabulary bank for language-lesson-builder.

Maintains one persistent JSON lexicon per target language at:
  <project_root>/vocab/<targetLang>.json   (e.g. vocab/de-DE.json)
and compiles a unified interactive Master Vocabulary Hub at:
  <project_root>/vocab/<targetLang>.html   (e.g. vocab/de-DE.html)

Subcommands:
  summary         Print a concise token-efficient summary for the AI before authoring a lesson
  sync-lesson     Merge a lesson.json into vocab/<lang>.json and rebuild vocab/<lang>.html
  import-progress Merge exported browser progress JSON into vocab/<lang>.json
  set-status      Manually mark lemmas as known | review | learning | new
  build-page      Rebuild vocab/<lang>.html from vocab/<lang>.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_ROOT = SCRIPT_DIR.parent
HUB_TEMPLATE_PATH = SKILL_ROOT / "resources" / "vocab-hub.html"

VALID_STATUSES = ("new", "learning", "review", "known")


def find_project_root(start: Path | None = None) -> Path:
    """Locate project root (directory containing .agents/ or vocab/ or lessons/)."""
    cur = (start or Path.cwd()).resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in [cur, *cur.parents]:
        if (candidate / ".agents").is_dir() or (candidate / "vocab").is_dir() or (candidate / "lessons").is_dir():
            return candidate
    return Path.cwd().resolve()


def vocab_json_path(target_lang: str, project_root: Path | None = None) -> Path:
    root = find_project_root(project_root)
    return root / "vocab" / f"{target_lang}.json"


def vocab_html_path(target_lang: str, project_root: Path | None = None) -> Path:
    root = find_project_root(project_root)
    return root / "vocab" / f"{target_lang}.html"


def normalize_lemma_key(raw: str) -> str:
    """Create a canonical case-insensitive lookup key for cross-lesson deduplication."""
    s = re.sub(r"\(.*?\)", "", raw or "")
    s = s.replace("...", " ")
    s = re.sub(r"[„“\"«»!?,.;:]", "", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    # Strip leading German/French/Spanish/English articles so "der Flughafen" == "Flughafen"
    s = re.sub(r"^(der|die|das|ein|eine|the|a|an|el|la|los|las|le|les|un|une|il|lo|gli|le)\s+", "", s)
    return s.strip()


def derive_lemma(vocab_item: dict[str, Any]) -> tuple[str, str]:
    """Return (canonical_key, display_lemma) for a lesson vocab item."""
    explicit = (vocab_item.get("lemma") or "").strip()
    if explicit:
        return normalize_lemma_key(explicit), explicit
    base = (vocab_item.get("audioText") or vocab_item.get("word") or "").strip()
    base_clean = re.sub(r"\(.*?\)", "", base).replace("...", " ")
    base_clean = re.sub(r"\s+", " ", base_clean).strip()
    key = normalize_lemma_key(base_clean) or vocab_item["id"]
    return key, base_clean or vocab_item["word"]


def load_bank(target_lang: str, native_lang: str = "en", project_root: Path | None = None) -> dict[str, Any]:
    path = vocab_json_path(target_lang, project_root)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("version", 1)
        data.setdefault("targetLang", target_lang)
        data.setdefault("nativeLang", native_lang)
        data.setdefault("exportedToAnki", [])
        data.setdefault("lessons", {})
        data.setdefault("entries", {})
        return data
    return {
        "version": 1,
        "targetLang": target_lang,
        "nativeLang": native_lang,
        "updatedAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        "exportedToAnki": [],
        "lessons": {},
        "entries": {},
    }


def save_bank(bank: dict[str, Any], project_root: Path | None = None) -> Path:
    target_lang = bank["targetLang"]
    path = vocab_json_path(target_lang, project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    bank["updatedAt"] = dt.datetime.now(dt.timezone.utc).isoformat()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(bank, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def sync_lesson_into_bank(
    lesson: dict[str, Any],
    lesson_dir: Path,
    audio_map: dict[str, str] | None = None,
    project_root: Path | None = None,
    rebuild_hub: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge lesson vocab into vocab/<targetLang>.json and return annotated lesson copy + bank."""
    root = find_project_root(project_root or lesson_dir)
    meta = lesson["meta"]
    target_lang = meta["targetLang"]
    native_lang = meta.get("nativeLang", "en")
    lesson_id = meta["id"]
    lesson_title = meta["title"]
    today = dt.date.today().isoformat()

    bank = load_bank(target_lang, native_lang=native_lang, project_root=root)
    vocab_dir = root / "vocab"
    vocab_dir.mkdir(parents=True, exist_ok=True)

    # Compute relative link from vocab/<lang>.html to lesson index.html
    lesson_index = lesson_dir.resolve() / "index.html"
    try:
        rel_lesson_url = os.path.relpath(lesson_index, vocab_dir)
    except ValueError:
        rel_lesson_url = str(lesson_index)
    rel_lesson_url = rel_lesson_url.replace("\\", "/")

    bank["lessons"][lesson_id] = {
        "id": lesson_id,
        "title": lesson_title,
        "level": meta.get("level", ""),
        "url": rel_lesson_url,
        "vocabCount": len(lesson.get("vocab", [])),
        "updatedAt": today,
    }

    annotated_vocab: list[dict[str, Any]] = []
    new_count = 0
    repeat_count = 0
    known_count = 0

    for item in lesson.get("vocab", []):
        key, display_lemma = derive_lemma(item)
        existing = bank["entries"].get(key)

        # Resolve audio path relative to vocab/ directory if clip exists
        clip_id = f"vocab_{item['id']}"
        rel_audio: str | None = None
        if audio_map and clip_id in audio_map and not audio_map[clip_id].startswith("data:"):
            abs_audio = (lesson_dir.resolve() / audio_map[clip_id]).resolve()
            if abs_audio.exists():
                rel_audio = os.path.relpath(abs_audio, vocab_dir).replace("\\", "/")

        example_entry = {
            "lessonId": lesson_id,
            "lessonTitle": lesson_title,
            "text": item["example"],
        }

        if existing is None:
            status_for_lesson = "new"
            prev_lessons: list[str] = []
            seen_before = 0
            new_count += 1
            bank["entries"][key] = {
                "lemmaKey": key,
                "lemma": display_lemma,
                "id": item["id"],
                "word": item["word"],
                "audioText": item.get("audioText") or display_lemma,
                "translation": item["translation"],
                "pos": item["pos"],
                "posLabel": item["posLabel"],
                "note": item["note"],
                "status": "learning",
                "seenCount": 1,
                "lessons": [lesson_id],
                "examples": [example_entry],
                "audioPath": rel_audio,
                "firstSeen": today,
                "lastSeen": today,
            }
        else:
            prev_lessons = [lid for lid in existing.get("lessons", []) if lid != lesson_id]
            seen_before = len(prev_lessons)
            cur_status = existing.get("status", "learning")
            if cur_status == "known":
                status_for_lesson = "known"
                known_count += 1
            elif seen_before > 0:
                status_for_lesson = "review" if cur_status in ("review", "learning") else cur_status
                repeat_count += 1
            else:
                status_for_lesson = "new" if cur_status == "new" else cur_status
                new_count += 1

            if lesson_id not in existing["lessons"]:
                existing["lessons"].append(lesson_id)
                existing["seenCount"] = len(existing["lessons"])
            if not any(e.get("text") == item["example"] for e in existing.get("examples", [])):
                existing.setdefault("examples", []).append(example_entry)
            if rel_audio:
                existing["audioPath"] = rel_audio
            existing["lastSeen"] = today

        item_copy = dict(item)
        item_copy["lemmaKey"] = key
        item_copy["lemma"] = display_lemma
        item_copy["bankStatus"] = status_for_lesson
        item_copy["seenCount"] = bank["entries"][key]["seenCount"]
        item_copy["previousLessons"] = prev_lessons
        annotated_vocab.append(item_copy)

    save_bank(bank, project_root=root)

    if rebuild_hub:
        build_vocab_hub_page(target_lang, project_root=root)

    annotated_lesson = dict(lesson)
    annotated_lesson["vocab"] = annotated_vocab
    # Add relative URL from lesson folder to vocab hub
    hub_file = vocab_html_path(target_lang, root)
    rel_hub_url = os.path.relpath(hub_file, lesson_dir.resolve()).replace("\\", "/")
    annotated_meta = dict(meta)
    annotated_meta["vocabHubUrl"] = rel_hub_url
    annotated_lesson["meta"] = annotated_meta

    print(
        f"[vocab] Synced {len(annotated_vocab)} words into vocab/{target_lang}.json "
        f"(new={new_count}, repeat={repeat_count}, known={known_count}, bank_total={len(bank['entries'])})",
        file=sys.stderr,
    )
    return annotated_lesson, bank


def add_custom_entry(
    target_lang: str,
    entry_data: dict[str, Any],
    project_root: Path | None = None,
    rebuild_hub: bool = True,
) -> dict[str, Any]:
    """Insert or update a user-selected word/phrase in vocab/<targetLang>.json."""
    root = find_project_root(project_root)
    bank = load_bank(target_lang, native_lang=entry_data.get("nativeLang", "en"), project_root=root)
    today = dt.date.today().isoformat()

    raw_word = (entry_data.get("word") or entry_data.get("phrase") or "").strip()
    if not raw_word:
        raise ValueError("word/phrase is required")

    lemma_display = (entry_data.get("lemma") or raw_word).strip()
    key = normalize_lemma_key(lemma_display) or re.sub(r"[^a-z0-9_]+", "_", raw_word.lower()).strip("_") or "custom_word"
    slug_id = re.sub(r"[^a-z0-9]+", "_", key).strip("_")[:40] or "word"

    lesson_id = entry_data.get("lessonId") or "custom"
    lesson_title = entry_data.get("lessonTitle") or lesson_id
    example_text = (entry_data.get("example") or "").strip()
    audio_path = entry_data.get("audioPath") or None

    existing = bank["entries"].get(key)
    if existing:
        if entry_data.get("translation"):
            existing["translation"] = entry_data["translation"].strip()
        if entry_data.get("note"):
            existing["note"] = entry_data["note"].strip()
        if entry_data.get("pos"):
            existing["pos"] = entry_data["pos"]
        if entry_data.get("posLabel"):
            existing["posLabel"] = entry_data["posLabel"]
        if audio_path:
            existing["audioPath"] = audio_path
        existing["status"] = entry_data.get("status") or "learning"
        if lesson_id not in existing.get("lessons", []):
            existing.setdefault("lessons", []).append(lesson_id)
            existing["seenCount"] = len(existing["lessons"])
        if example_text and not any(e.get("text") == example_text for e in existing.get("examples", [])):
            existing.setdefault("examples", []).append(
                {"lessonId": lesson_id, "lessonTitle": lesson_title, "text": example_text}
            )
        existing["lastSeen"] = today
        entry = existing
    else:
        entry = {
            "lemmaKey": key,
            "lemma": lemma_display,
            "id": f"u_{slug_id}",
            "word": raw_word,
            "audioText": (entry_data.get("audioText") or lemma_display).strip(),
            "translation": (entry_data.get("translation") or "").strip() or "(pending AI translation)",
            "pos": entry_data.get("pos") or "phrase",
            "posLabel": entry_data.get("posLabel") or "phrase",
            "note": (entry_data.get("note") or "").strip() or "Added from reader.",
            "status": entry_data.get("status") or "learning",
            "needsEnrichment": not bool((entry_data.get("translation") or "").strip()),
            "seenCount": 1,
            "lessons": [lesson_id],
            "examples": (
                [{"lessonId": lesson_id, "lessonTitle": lesson_title, "text": example_text}]
                if example_text
                else []
            ),
            "audioPath": audio_path,
            "firstSeen": today,
            "lastSeen": today,
        }
        bank["entries"][key] = entry

    save_bank(bank, project_root=root)
    if rebuild_hub:
        build_vocab_hub_page(target_lang, project_root=root)
    return entry


def merge_progress(
    target_lang: str,
    payload: dict[str, Any],
    project_root: Path | None = None,
    rebuild_hub: bool = True,
) -> dict[str, Any]:
    """Merge browser progress payload ({ statuses, customWords, exportedToAnki })."""
    root = find_project_root(project_root)
    bank = load_bank(target_lang, project_root=root)
    entries = bank["entries"]
    updated = 0

    for cw in payload.get("customWords", []):
        if isinstance(cw, dict) and (cw.get("word") or cw.get("phrase")):
            add_custom_entry(target_lang, cw, project_root=root, rebuild_hub=False)
            updated += 1
    if payload.get("customWords"):
        bank = load_bank(target_lang, project_root=root)
        entries = bank["entries"]

    statuses = payload.get("statuses", {})
    for raw_key, st in statuses.items():
        if st not in VALID_STATUSES:
            continue
        key = raw_key if raw_key in entries else normalize_lemma_key(raw_key)
        if key in entries:
            if entries[key].get("status") != st:
                entries[key]["status"] = st
                updated += 1

    # Also support flat arrays { known: [...], review: [...], learning: [...] }
    for st in ("known", "review", "learning"):
        for raw_key in payload.get(st, []):
            key = raw_key if raw_key in entries else normalize_lemma_key(raw_key)
            if key in entries and entries[key].get("status") != st:
                entries[key]["status"] = st
                updated += 1

    if isinstance(payload.get("exportedToAnki"), list):
        existing_anki = set(bank.get("exportedToAnki", []))
        for k in payload["exportedToAnki"]:
            existing_anki.add(k)
        bank["exportedToAnki"] = sorted(existing_anki)

    save_bank(bank, project_root=root)
    if rebuild_hub:
        build_vocab_hub_page(target_lang, project_root=root)
    return {"updated": updated, "total": len(entries), "bank": bank}


def build_vocab_hub_page(target_lang: str, project_root: Path | None = None) -> Path:
    root = find_project_root(project_root)
    bank = load_bank(target_lang, project_root=root)
    out_html = vocab_html_path(target_lang, root)
    if not HUB_TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"Missing vocab hub template: {HUB_TEMPLATE_PATH}")
    template = HUB_TEMPLATE_PATH.read_text(encoding="utf-8")
    payload = json.dumps(bank, ensure_ascii=False, indent=2).replace("</script>", "<\\/script>")
    title_safe = html.escape(f"My Vocabulary ({target_lang}) | Language in Your Way")
    rendered = template.replace("__HUB_TITLE__", title_safe)
    rendered = rendered.replace("/*__VOCAB_BANK_PLACEHOLDER__*/", payload, 1)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(rendered, encoding="utf-8")
    print(f"[vocab] Built master hub: {out_html}", file=sys.stderr)
    return out_html


def print_ai_summary(target_lang: str, project_root: Path | None = None) -> None:
    """Print a compact summary for AI models before authoring the next lesson."""
    root = find_project_root(project_root)
    path = vocab_json_path(target_lang, root)
    if not path.exists():
        print(f"No vocabulary bank yet for {target_lang} (first lesson — all words are new).")
        return

    bank = load_bank(target_lang, project_root=root)
    entries = bank.get("entries", {})
    by_status: dict[str, list[dict[str, Any]]] = {s: [] for s in VALID_STATUSES}
    for e in entries.values():
        by_status.setdefault(e.get("status", "learning"), []).append(e)

    print(f"=== Vocabulary Bank Summary: {target_lang} ===")
    print(f"Lessons tracked: {len(bank.get('lessons', {}))} ({', '.join(bank.get('lessons', {}).keys())})")
    print(
        f"Total words: {len(entries)} | "
        f"known={len(by_status['known'])}, review={len(by_status['review'])}, "
        f"learning={len(by_status['learning'])}, new={len(by_status['new'])}"
    )

    if by_status["known"]:
        known_list = ", ".join(f"{e['lemma']} [{e['id']}]" for e in by_status["known"])
        print(f"\nKNOWN (keep only as quiet Reader hints; EXCLUDE from Flashcards & Matching):\n  {known_list}")

    if by_status["review"]:
        rev_list = ", ".join(f"{e['lemma']} [{e['id']}]" for e in by_status["review"])
        print(f"\nREVIEW (prioritize including 2-4 if they appear in the new text):\n  {rev_list}")

    if by_status["learning"]:
        learn_list = ", ".join(f"{e['lemma']} [{e['id']}]" for e in by_status["learning"])
        print(f"\nLEARNING (reuse same id/lemma if encountered again):\n  {learn_list}")

    pending = [e for e in entries.values() if e.get("needsEnrichment")]
    if pending:
        pend_list = ", ".join(f"{e['word']} ({e['lemmaKey']})" for e in pending)
        print(f"\nPENDING ENRICHMENT (user highlighted offline without translation — enrich these!):\n  {pend_list}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage personal auto-populating vocabulary bank.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sum = sub.add_parser("summary", help="Print compact vocab bank summary for AI lesson planning")
    p_sum.add_argument("--lang", required=True, help="Target language BCP-47 tag (e.g. de-DE)")
    p_sum.add_argument("--root", default=None, help="Project root override")

    p_sync = sub.add_parser("sync-lesson", help="Merge a lesson.json into vocab/<lang>.json")
    p_sync.add_argument("--lesson", required=True, help="Path to lesson.json")
    p_sync.add_argument("--root", default=None)

    p_imp = sub.add_parser("import-progress", help="Import exported browser progress JSON")
    p_imp.add_argument("--lang", required=True)
    p_imp.add_argument("--file", required=True, help="Path to vocab-progress.json")
    p_imp.add_argument("--root", default=None)

    p_set = sub.add_parser("set-status", help="Set status for one or more words")
    p_set.add_argument("--lang", required=True)
    p_set.add_argument("--status", choices=VALID_STATUSES, required=True)
    p_set.add_argument("--words", nargs="+", required=True)
    p_set.add_argument("--root", default=None)

    p_build = sub.add_parser("build-page", help="Rebuild vocab/<lang>.html from vocab/<lang>.json")
    p_build.add_argument("--lang", required=True)
    p_build.add_argument("--root", default=None)

    args = parser.parse_args()
    root = Path(args.root).resolve() if getattr(args, "root", None) else None

    if args.cmd == "summary":
        print_ai_summary(args.lang, project_root=root)
        return 0

    if args.cmd == "sync-lesson":
        lp = Path(args.lesson).resolve()
        lesson = json.loads(lp.read_text(encoding="utf-8"))
        manifest = lp.parent / "audio" / "manifest.json"
        audio_map = json.loads(manifest.read_text(encoding="utf-8")).get("audio", {}) if manifest.exists() else {}
        sync_lesson_into_bank(lesson, lp.parent, audio_map=audio_map, project_root=root, rebuild_hub=True)
        return 0

    if args.cmd == "import-progress":
        payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
        res = merge_progress(args.lang, payload, project_root=root, rebuild_hub=True)
        print(f"[ok] Updated {res['updated']} word statuses (total={res['total']})")
        return 0

    if args.cmd == "set-status":
        res = merge_progress(args.lang, {args.status: args.words}, project_root=root, rebuild_hub=True)
        print(f"[ok] Marked {res['updated']} words as '{args.status}'")
        return 0

    if args.cmd == "build-page":
        build_vocab_hub_page(args.lang, project_root=root)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
