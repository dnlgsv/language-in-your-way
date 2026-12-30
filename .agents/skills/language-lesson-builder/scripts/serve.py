#!/usr/bin/env python3
"""Local auto-sync + Apple Silicon AI phrase-enrichment server for Language in Your Way.

Serves the project directory (lessons/ and vocab/) on http://127.0.0.1:8765
and exposes:
  GET  /api/health                -> reports autoSync, llmAvailable, llmModel, ttsAvailable
  GET  /api/vocab/<lang>          -> returns vocab/<lang>.json
  POST /api/vocab/<lang>/sync     -> merges browser statuses/customWords into vocab/<lang>.json
  POST /api/vocab/<lang>/add      -> analyzes ANY highlighted word/phrase with a local MLX LLM
                                     (default: mlx-community/Qwen3.5-4B-MLX-4bit), synthesizes
                                     instant audio via Piper TTS, saves to vocab/<lang>.json,
                                     rebuilds vocab/<lang>.html, and returns the ready card.

Usage:
  # Full mode (Apple Silicon Qwen3.5 4B via mlx-lm + instant Piper TTS)
  uv run --python 3.12 --with mlx-lm --with piper-tts \
    .agents/skills/language-lesson-builder/scripts/serve.py

  # Sync-only mode (Python stdlib, no LLM/TTS)
  python3 .agents/skills/language-lesson-builder/scripts/serve.py --no-llm --no-tts
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import http.server
import importlib.util
import json
import re
import socketserver
import sys
import tempfile
import threading
import urllib.parse
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import generate_audio  # noqa: E402
import vocab_bank  # noqa: E402

LANG_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})?$")
DEFAULT_MLX_MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"


def _build_analysis_messages(phrase: str, context: str, target_lang: str, native_lang: str) -> list[dict[str, str]]:
    system_msg = (
        "You are a concise, accurate foreign-language dictionary assistant. "
        "Return ONLY valid JSON with keys: "
        "lemma (canonical dictionary form; include article for gendered nouns, e.g. 'der Rucksack'), "
        "word (display form, e.g. 'der Rucksack' or 'vorbereiten (bereiten ... vor)'), "
        "audioText (clean pronunciation text without parentheses or ellipses), "
        f"translation (concise contextual translation into {native_lang}), "
        "pos (one of: noun-m, noun-f, noun-n, noun-pl, noun, verb, verb-sep, adj, adv, phrase), "
        f"posLabel (short label in {native_lang}, e.g. 'der · noun', 'sep. verb', 'phrase'), "
        f"note (1 short helpful grammar/usage tip in {native_lang}). "
        "Do not output markdown fences or any text outside the JSON object."
    )
    user_msg = (
        f"Target language: {target_lang}\n"
        f"Native language: {native_lang}\n"
        f"Highlighted phrase: {phrase}\n"
        f"Context sentence: {context or phrase}\n"
        "Return JSON:"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def _parse_json_object(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned).strip()
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if not m:
        print(f"[llm] Non-JSON output: {cleaned[:200]}", file=sys.stderr)
        return {}
    parsed = json.loads(m.group(0))
    return parsed if isinstance(parsed, dict) else {}


class LocalPhraseAnalyzer:
    """Lazy-loaded Apple Silicon MLX LLM for contextual translation, lemma/article, and grammar notes."""

    def __init__(self, model_id: str | None) -> None:
        self.model_id = model_id
        self.available = bool(model_id) and (importlib.util.find_spec("mlx_lm") is not None)
        self._model: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from mlx_lm import load

        print(f"[llm/mlx] Loading {self.model_id} ...", file=sys.stderr)
        self._model, self._tokenizer = load(self.model_id)
        print(f"[llm/mlx] Loaded {self.model_id}", file=sys.stderr)

    def analyze(
        self,
        phrase: str,
        context: str,
        target_lang: str,
        native_lang: str = "en",
    ) -> dict[str, Any]:
        if not self.available:
            return {}
        messages = _build_analysis_messages(phrase, context, target_lang, native_lang)
        with self._lock:
            self._ensure_loaded()
            from mlx_lm import generate

            try:
                prompt = self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt = self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            raw = generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=220,
                verbose=False,
            )
            return _parse_json_object(raw)


class InstantAudioMaker:
    """Lazy-loaded Piper TTS synthesizer for instant (~0.1-0.2s) custom phrase audio."""

    def __init__(self, enabled: bool = True, piper_voice: str | None = None) -> None:
        self.enabled = enabled and (
            importlib.util.find_spec("piper") is not None
            or importlib.util.find_spec("piper_tts") is not None
        )
        self.piper_voice = piper_voice
        self._synths: dict[str, Any] = {}
        self._lock = threading.Lock()

    def synthesize_custom(self, target_lang: str, text: str, project_root: Path) -> str | None:
        if not self.enabled or not text.strip():
            return None
        with self._lock:
            if target_lang not in self._synths:
                self._synths[target_lang] = generate_audio.PiperSynthesizer(
                    target_lang=target_lang, voice_name=self.piper_voice
                )
            synth = self._synths[target_lang]
            fmt = generate_audio.resolve_audio_format("auto")
            audio_dir = project_root / "vocab" / "audio"
            audio_dir.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256(f"{target_lang}|{text.strip()}".encode("utf-8")).hexdigest()[:12]
            fname = f"custom_{h}.{fmt}"
            dest = audio_dir / fname
            if not dest.exists():
                with tempfile.TemporaryDirectory() as td:
                    raw_wav = Path(td) / "clip.wav"
                    synth.synthesize(text.strip(), raw_wav)
                    generate_audio.convert_wav(raw_wav, dest, fmt)
            return f"audio/{fname}"


class SyncHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(
        self,
        *args,
        project_root: Path,
        analyzer: LocalPhraseAnalyzer,
        audio_maker: InstantAudioMaker,
        **kwargs,
    ):
        self.project_root = project_root
        self.analyzer = analyzer
        self.audio_maker = audio_maker
        super().__init__(*args, directory=str(project_root), **kwargs)

    def _send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "autoSync": True,
                    "llmAvailable": self.analyzer.available,
                    "llmModel": self.analyzer.model_id if self.analyzer.available else None,
                    "ttsAvailable": self.audio_maker.enabled,
                },
            )
            return
        if parsed.path.startswith("/api/vocab/"):
            lang = parsed.path[len("/api/vocab/") :].strip("/")
            if not LANG_RE.match(lang):
                self._send_json(400, {"error": "Invalid language code"})
                return
            bank = vocab_bank.load_bank(lang, project_root=self.project_root)
            self._send_json(200, bank)
            return
        super().do_GET()

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)

        m_sync = re.match(r"^/api/vocab/([^/]+)/sync$", parsed.path)
        if m_sync:
            lang = m_sync.group(1)
            if not LANG_RE.match(lang):
                self._send_json(400, {"error": "Invalid language code"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                res = vocab_bank.merge_progress(
                    target_lang=lang,
                    payload=payload,
                    project_root=self.project_root,
                    rebuild_hub=True,
                )
                self._send_json(200, {"ok": True, "updated": res["updated"], "total": res["total"]})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        m_add = re.match(r"^/api/vocab/([^/]+)/add$", parsed.path)
        if m_add:
            lang = m_add.group(1)
            if not LANG_RE.match(lang):
                self._send_json(400, {"error": "Invalid language code"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                phrase = (payload.get("phrase") or payload.get("word") or "").strip()
                if not phrase:
                    self._send_json(400, {"error": "phrase is required"})
                    return

                context = (payload.get("example") or payload.get("context") or phrase).strip()
                native_lang = payload.get("nativeLang") or "en"
                use_llm = payload.get("useLlm", True)

                ai_data: dict[str, Any] = {}
                if use_llm and self.analyzer.available and not payload.get("translation"):
                    try:
                        ai_data = self.analyzer.analyze(
                            phrase=phrase,
                            context=context,
                            target_lang=lang,
                            native_lang=native_lang,
                        )
                    except Exception as exc:
                        print(f"[llm] Fallback after error: {exc}", file=sys.stderr)

                merged: dict[str, Any] = {
                    "word": payload.get("word") or ai_data.get("word") or phrase,
                    "lemma": payload.get("lemma") or ai_data.get("lemma") or phrase,
                    "audioText": payload.get("audioText") or ai_data.get("audioText") or ai_data.get("lemma") or phrase,
                    "translation": payload.get("translation") or ai_data.get("translation") or "",
                    "pos": payload.get("pos") or ai_data.get("pos") or "phrase",
                    "posLabel": payload.get("posLabel") or ai_data.get("posLabel") or "phrase",
                    "note": payload.get("note") or ai_data.get("note") or "",
                    "example": context,
                    "lessonId": payload.get("lessonId") or "custom",
                    "lessonTitle": payload.get("lessonTitle") or payload.get("lessonId") or "custom",
                    "nativeLang": native_lang,
                    "status": "learning",
                }

                rel_audio = self.audio_maker.synthesize_custom(
                    target_lang=lang,
                    text=merged["audioText"],
                    project_root=self.project_root,
                )
                if rel_audio:
                    merged["audioPath"] = rel_audio

                entry = vocab_bank.add_custom_entry(
                    target_lang=lang,
                    entry_data=merged,
                    project_root=self.project_root,
                    rebuild_hub=True,
                )
                audio_url = f"/vocab/{rel_audio}" if rel_audio else None
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "entry": entry,
                        "audioUrl": audio_url,
                        "enrichedByLlm": bool(ai_data),
                    },
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        self._send_json(404, {"error": "Not found"})


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local auto-sync + Apple Silicon AI phrase-enrichment server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", default=None, help="Project root directory")
    parser.add_argument("--llm-model", default=DEFAULT_MLX_MODEL, help="MLX LLM repo for phrase analysis")
    parser.add_argument("--no-llm", action="store_true", help="Disable local MLX LLM")
    parser.add_argument("--no-tts", action="store_true", help="Disable instant Piper TTS")
    parser.add_argument("--piper-voice", default=None, help="Override Piper voice ID")
    args = parser.parse_args()

    root = vocab_bank.find_project_root(Path(args.root).resolve() if args.root else None)
    analyzer = LocalPhraseAnalyzer(None if args.no_llm else args.llm_model)
    audio_maker = InstantAudioMaker(enabled=not args.no_tts, piper_voice=args.piper_voice)

    handler = functools.partial(
        SyncHandler,
        project_root=root,
        analyzer=analyzer,
        audio_maker=audio_maker,
    )

    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer((args.host, args.port), handler) as httpd:
        print(f"Serving {root} at http://{args.host}:{args.port}/")
        print(f"  Master vocabulary hub : http://{args.host}:{args.port}/vocab/")
        print(f"  Local MLX LLM         : {analyzer.model_id if analyzer.available else 'disabled (install mlx-lm)'}")
        print(f"  Instant Piper TTS     : {'enabled' if audio_maker.enabled else 'disabled'}")
        print("  Press Ctrl+C to stop.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
