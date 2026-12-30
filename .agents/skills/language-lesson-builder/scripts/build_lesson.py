#!/usr/bin/env python3
"""Build an interactive language lesson HTML package from lesson.json.

Usage:
  # Folder output (index.html + audio/*.m4a or *.mp3) using Piper TTS
  python3 build_lesson.py --lesson lessons/kapitel-1/lesson.json --engine piper

  # Folder output using Qwen3-TTS (Apple Silicon MLX or PyTorch)
  python3 build_lesson.py --lesson lessons/kapitel-1/lesson.json --engine qwen

  # Single self-contained HTML file with embedded base64 audio
  python3 build_lesson.py --lesson lessons/kapitel-1/lesson.json --engine piper --embed

  # Build HTML only (skip audio generation; uses existing audio/manifest.json if present)
  python3 build_lesson.py --lesson lessons/kapitel-1/lesson.json --engine none
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_ROOT = SCRIPT_DIR.parent
TEMPLATE_PATH = SKILL_ROOT / "resources" / "lesson-engine.html"

sys.path.insert(0, str(SCRIPT_DIR))
import generate_audio  # noqa: E402
import vocab_bank  # noqa: E402

MIME_BY_EXT = {
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
}


def validate_lesson(lesson: dict[str, Any]) -> list[str]:
    """Validate structural integrity of lesson.json before rendering."""
    errors: list[str] = []

    required_top = [
        "meta",
        "vocab",
        "reader",
        "matchingRounds",
        "gapFill",
        "sentenceBuilder",
        "sortingModes",
        "readingCheck",
        "listening",
        "dialogues",
        "spotMistake",
    ]
    for key in required_top:
        if key not in lesson:
            errors.append(f"Missing top-level key: '{key}'")
    if errors:
        return errors

    meta = lesson["meta"]
    for mk in ("id", "title", "targetLang", "nativeLang"):
        if not meta.get(mk):
            errors.append(f"meta.{mk} is required")

    # Vocab IDs
    vocab_ids: set[str] = set()
    for i, v in enumerate(lesson["vocab"]):
        vid = v.get("id")
        if not vid or not re.match(r"^[a-z0-9_]+$", vid):
            errors.append(f"vocab[{i}].id must match ^[a-z0-9_]+$ (got {vid!r})")
        elif vid in vocab_ids:
            errors.append(f"Duplicate vocab id: {vid!r}")
        else:
            vocab_ids.add(vid)
        for req in ("word", "translation", "pos", "posLabel", "note", "example"):
            if not v.get(req):
                errors.append(f"vocab[{i}] ({vid}) missing '{req}'")

    # Reader markup references
    for pi, pg in enumerate(lesson["reader"]):
        for idx, p in enumerate(pg.get("paragraphs", [])):
            if not p.get("text") or not p.get("translation"):
                errors.append(f"reader[{pi}].paragraphs[{idx}] must have 'text' and 'translation'")
                continue
            for m in re.finditer(r"\{\{([a-z0-9_]+)\|([^}]+)\}\}", p["text"]):
                if m.group(1) not in vocab_ids:
                    errors.append(
                        f"reader[{pi}].paragraphs[{idx}] references unknown vocab id '{m.group(1)}'"
                    )

    # Gap fill
    for g in lesson["gapFill"]:
        parts = g.get("parts", [])
        answers = g.get("answers", [])
        if len(parts) != len(answers) + 1:
            errors.append(f"gapFill '{g.get('id')}': len(parts) must equal len(answers) + 1")

    # Sentence builder
    for sb in lesson["sentenceBuilder"]:
        if len(sb.get("tokens", [])) < 3:
            errors.append(f"sentenceBuilder '{sb.get('id')}': needs at least 3 tokens")

    # Sorting
    for mode in lesson["sortingModes"]:
        bkeys = {b["key"] for b in mode.get("buckets", [])}
        for item in mode.get("items", []):
            if item.get("answer") not in bkeys:
                errors.append(
                    f"sortingModes '{mode.get('id')}' item '{item.get('word')}': "
                    f"answer '{item.get('answer')}' not in buckets {sorted(bkeys)}"
                )

    # Reading check
    rc = lesson["readingCheck"]
    tf_keys = {x["key"] for x in rc.get("tfLabels", [{"key": "true"}, {"key": "false"}, {"key": "not_given"}])}
    for item in rc.get("tfng", []):
        if item.get("answer") not in tf_keys:
            errors.append(f"readingCheck.tfng '{item.get('id')}': answer '{item.get('answer')}' not in {sorted(tf_keys)}")
    for item in rc.get("mcq", []):
        opts = item.get("options", [])
        c = item.get("correct")
        if not isinstance(c, int) or c < 0 or c >= len(opts):
            errors.append(f"readingCheck.mcq '{item.get('id')}': invalid 'correct' index {c!r}")

    # Dialogues
    for scene in lesson["dialogues"]:
        for ti, t in enumerate(scene.get("turns", [])):
            if "options" in t:
                ok_count = sum(1 for o in t["options"] if o.get("ok"))
                if ok_count != 1:
                    errors.append(f"dialogues '{scene.get('id')}' turn {ti}: must have exactly 1 option with ok=true")

    # Spot the mistake
    for sm in lesson["spotMistake"]:
        words = sm.get("words", [])
        ei = sm.get("errorIndex")
        if not isinstance(ei, int) or ei < 0 or ei >= len(words):
            errors.append(f"spotMistake '{sm.get('id')}': invalid errorIndex {ei!r}")
        if sum(1 for o in sm.get("options", []) if o.get("ok")) != 1:
            errors.append(f"spotMistake '{sm.get('id')}': must have exactly 1 option with ok=true")

    return errors


def embed_audio_as_data_uris(audio_map: dict[str, str], base_dir: Path) -> dict[str, str]:
    embedded: dict[str, str] = {}
    for cid, rel_path in audio_map.items():
        fp = base_dir / rel_path
        if not fp.exists():
            continue
        mime = MIME_BY_EXT.get(fp.suffix.lower(), "application/octet-stream")
        b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
        embedded[cid] = f"data:{mime};base64,{b64}"
    return embedded


def build_html(lesson: dict[str, Any], out_html: Path) -> None:
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    payload = json.dumps(lesson, ensure_ascii=False, indent=2).replace("</script>", "<\\/script>")
    title_safe = html.escape(f"{lesson['meta']['title']} | Interactive Lesson")
    rendered = template.replace("__PAGE_TITLE__", title_safe)
    rendered = rendered.replace("/*__LESSON_DATA_PLACEHOLDER__*/", payload, 1)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(rendered, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate lesson.json, generate TTS audio, and build HTML lesson.")
    parser.add_argument("--lesson", required=True, help="Path to lesson.json")
    parser.add_argument("--out-dir", default=None, help="Output lesson folder (default: parent folder of lesson.json)")
    parser.add_argument("--engine", choices=["auto", "qwen", "piper", "chatterbox", "none"], default="auto",
                        help="TTS engine (qwen, piper, chatterbox, auto, or none to skip synthesis)")
    parser.add_argument("--format", choices=["auto", "mp3", "m4a", "wav"], default="auto")
    parser.add_argument("--qwen-size", choices=list(generate_audio.QWEN_SIZE_MODELS.keys()),
                        default=generate_audio.DEFAULT_QWEN_SIZE,
                        help="Qwen3-TTS preset size (0.6b, 1.7b, 1.7b-design)")
    parser.add_argument("--qwen-model", default=None)
    parser.add_argument("--qwen-speaker", default="Ryan")
    parser.add_argument("--qwen-female-speaker", default="Serena")
    parser.add_argument("--qwen-instruct", default=None)
    parser.add_argument("--piper-voice", default=None)
    parser.add_argument("--chatterbox-model", default=None)
    parser.add_argument("--chatterbox-ref", default=None)
    parser.add_argument("--embed", action="store_true",
                        help="Embed audio as base64 data URIs into a single self-contained HTML file")
    parser.add_argument("--embed-out", default=None,
                        help="Custom output path for --embed HTML (default: <out-dir>/<lesson-id>-standalone.html)")
    parser.add_argument("--no-vocab-sync", action="store_true",
                        help="Skip updating vocab/<targetLang>.json and vocab/<targetLang>.html")
    parser.add_argument("--validate-only", action="store_true", help="Only validate lesson.json and exit")
    args = parser.parse_args()

    lesson_path = Path(args.lesson).resolve()
    lesson = json.loads(lesson_path.read_text(encoding="utf-8"))

    errors = validate_lesson(lesson)
    if errors:
        print("Validation failed:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"[ok] Validated {lesson_path.name} ({len(lesson['vocab'])} vocab, "
          f"{len(generate_audio.collect_audio_clips(lesson))} audio clips)")
    if args.validate_only:
        return 0

    out_dir = Path(args.out_dir).resolve() if args.out_dir else lesson_path.parent
    audio_dir = out_dir / "audio"

    audio_map: dict[str, str] = {}
    audio_meta: dict[str, Any] = {"engine": "none", "voice": "", "embedded": False}

    if args.engine != "none":
        audio_map, audio_meta = generate_audio.generate_lesson_audio(
            lesson=lesson,
            out_dir=audio_dir,
            engine=args.engine,
            audio_format=args.format,
            qwen_size=args.qwen_size,
            qwen_model=args.qwen_model,
            qwen_speaker=args.qwen_speaker,
            qwen_female_speaker=args.qwen_female_speaker,
            qwen_instruct=args.qwen_instruct,
            piper_voice=args.piper_voice,
            chatterbox_model=args.chatterbox_model,
            chatterbox_ref=args.chatterbox_ref,
        )
        (audio_dir / "manifest.json").write_text(
            json.dumps({"audio": audio_map, "audioMeta": audio_meta}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        manifest = audio_dir / "manifest.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            audio_map = saved.get("audio", {})
            audio_meta = saved.get("audioMeta", audio_meta)
            print(f"[info] Reusing existing audio manifest ({len(audio_map)} clips)")

    # Auto-populate personal vocabulary bank & annotate known/new/review statuses
    compiled_lesson = lesson
    if not args.no_vocab_sync:
        compiled_lesson, bank = vocab_bank.sync_lesson_into_bank(
            lesson=lesson,
            lesson_dir=out_dir,
            audio_map=audio_map,
            rebuild_hub=True,
        )
        # Exclude already-known words from Matching rounds (keep them only as quiet Reader hints)
        known_keys = {
            k for k, e in bank.get("entries", {}).items() if e.get("status") == "known"
        }
        if known_keys:
            filtered_rounds = []
            for rnd in compiled_lesson.get("matchingRounds", []):
                kept = [
                    p for p in rnd.get("pairs", [])
                    if vocab_bank.normalize_lemma_key(p.get("audioText") or p.get("target", "")) not in known_keys
                ]
                if len(kept) >= 2:
                    filtered_rounds.append({**rnd, "pairs": kept})
            if filtered_rounds:
                compiled_lesson = {**compiled_lesson, "matchingRounds": filtered_rounds}

    # Build folder version (index.html + audio/*)
    folder_lesson = dict(compiled_lesson)
    folder_lesson["audio"] = audio_map
    folder_lesson["audioMeta"] = {**audio_meta, "embedded": False}
    folder_html = out_dir / "index.html"
    build_html(folder_lesson, folder_html)
    print(f"[ok] Built folder lesson: {folder_html}")

    # Optionally build single-file embedded HTML
    if args.embed:
        embedded_map = embed_audio_as_data_uris(audio_map, out_dir)
        embed_lesson = dict(compiled_lesson)
        embed_lesson["audio"] = embedded_map
        embed_lesson["audioMeta"] = {**audio_meta, "embedded": True}
        embed_html = Path(args.embed_out).resolve() if args.embed_out else (out_dir / f"{lesson['meta']['id']}-standalone.html")
        build_html(embed_lesson, embed_html)
        size_kb = embed_html.stat().st_size / 1024.0
        print(f"[ok] Built standalone embedded HTML: {embed_html} ({size_kb:.1f} KB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
