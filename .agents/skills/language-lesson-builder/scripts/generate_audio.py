#!/usr/bin/env python3
"""Open-source TTS audio generator for language-lesson-builder (macOS Apple Silicon).

Supports switching between:
  - qwen       : Qwen3-TTS via mlx-audio (sizes: 0.6b, 1.7b, 1.7b-design; 9 preset speakers + VoiceDesign)
  - piper      : Piper TTS (fast CPU ONNX, 50+ languages, auto-downloads voices)
  - chatterbox : Chatterbox Multilingual via mlx-audio (23 languages, optional zero-shot voice cloning)
  - auto       : Picks qwen if installed & language supported, else chatterbox, else piper

Outputs compressed .m4a (via macOS afconvert), .mp3 (if ffmpeg is installed),
or .wav (fallback) and caches clips by content+engine+voice hash so only changed
clips are regenerated.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import wave
from pathlib import Path
from typing import Any

# Qwen3-TTS natively supports these 10 languages
QWEN_LANG_MAP: dict[str, str] = {
    "de": "German",
    "en": "English",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
}

QWEN_SIZE_MODELS: dict[str, str] = {
    "0.6b": "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
    "1.7b": "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit",
    "1.7b-design": "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
}

QWEN_SPEAKERS: dict[str, str] = {
    "Ryan": "Dynamic male voice (EN native)",
    "Aiden": "Clear midrange male voice (EN native)",
    "Uncle_Fu": "Low mellow male voice (ZH native)",
    "Dylan": "Youthful clear male voice (ZH native)",
    "Eric": "Lively bright male voice (ZH native)",
    "Serena": "Warm gentle female voice (ZH native)",
    "Vivian": "Bright young female voice (ZH native)",
    "Ono_Anna": "Playful nimble female voice (JA native)",
    "Sohee": "Warm expressive female voice (KO native)",
}

# Chatterbox Multilingual natively supports these 23 ISO-639-1 language codes
CHATTERBOX_LANGS: set[str] = {
    "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja",
    "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh",
}

DEFAULT_CHATTERBOX_MODEL = "mlx-community/chatterbox-multilingual-v3"

# Curated high-quality Piper voices by BCP-47 tag or language prefix
PIPER_DEFAULT_VOICES: dict[str, str] = {
    "de-de": "de_DE-thorsten-high",
    "de": "de_DE-thorsten-high",
    "en-us": "en_US-lessac-medium",
    "en-gb": "en_GB-alan-medium",
    "en": "en_US-lessac-medium",
    "es-es": "es_ES-davefx-medium",
    "es-mx": "es_MX-ald-medium",
    "es": "es_ES-davefx-medium",
    "fr-fr": "fr_FR-siwis-medium",
    "fr": "fr_FR-siwis-medium",
    "it-it": "it_IT-paola-medium",
    "it": "it_IT-paola-medium",
    "pt-br": "pt_BR-faber-medium",
    "pt-pt": "pt_PT-tugao-medium",
    "pt": "pt_BR-faber-medium",
    "ru-ru": "ru_RU-dmitri-medium",
    "ru": "ru_RU-dmitri-medium",
    "nl-nl": "nl_NL-mls-medium",
    "nl": "nl_NL-mls-medium",
    "pl-pl": "pl_PL-gosia-medium",
    "pl": "pl_PL-gosia-medium",
    "tr-tr": "tr_TR-dfki-medium",
    "tr": "tr_TR-dfki-medium",
    "uk-ua": "uk_UA-ukrainian_tts-medium",
    "uk": "uk_UA-ukrainian_tts-medium",
    "sv-se": "sv_SE-nst-medium",
    "sv": "sv_SE-nst-medium",
    "cs-cz": "cs_CZ-jirka-medium",
    "cs": "cs_CZ-jirka-medium",
    "zh-cn": "zh_CN-huayan-medium",
    "zh": "zh_CN-huayan-medium",
}

PIPER_ALT_VOICES: dict[str, list[str]] = {
    "de": [
        "de_DE-thorsten-high",
        "de_DE-thorsten_emotional-medium",
        "de_DE-eva_k-x_low",
        "de_DE-kerstin-low",
        "de_DE-ramona-low",
        "de_DE-karlsson-low",
    ],
    "en": [
        "en_US-lessac-medium",
        "en_US-ryan-high",
        "en_US-amy-medium",
        "en_GB-alan-medium",
        "en_GB-alba-medium",
    ],
    "es": ["es_ES-davefx-medium", "es_ES-carlfm-x_low", "es_MX-ald-medium"],
    "fr": ["fr_FR-siwis-medium", "fr_FR-upmc-medium", "fr_FR-tom-medium"],
}

DEFAULT_QWEN_SIZE = "0.6b"
CACHE_ROOT = Path.home() / ".cache" / "language-lesson-builder" / "piper-voices"
CHATTERBOX_REF_CACHE = Path.home() / ".cache" / "language-lesson-builder" / "chatterbox-refs"

CHATTERBOX_REF_SENTENCES: dict[str, str] = {
    "de": "Guten Tag! Heute sprechen wir klar und deutlich, damit jedes einzelne Wort leicht zu verstehen ist.",
    "en": "Hello! Today we are speaking clearly and naturally so that every single word is easy to understand.",
    "fr": "Bonjour ! Aujourd'hui nous parlons clairement et naturellement afin que chaque mot soit facile à comprendre.",
    "es": "¡Hola! Hoy hablamos con claridad y naturalidad para que cada palabra sea fácil de entender.",
    "it": "Buongiorno! Oggi parliamo in modo chiaro e naturale affinché ogni parola sia facile da capire.",
    "pt": "Olá! Hoje falamos com clareza e naturalidade para que cada palavra seja fácil de entender.",
}


def strip_reader_markup(text: str) -> str:
    return re.sub(r"\{\{[^|]+\|([^}]+)\}\}", r"\1", text).strip()


def clean_vocab_for_speech(word: str) -> str:
    cleaned = re.sub(r"\(.*?\)", "", word)
    cleaned = cleaned.replace("...", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def collect_audio_clips(lesson: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract all deterministic (clip_id, text, gender) entries from lesson.json."""
    clips: list[dict[str, Any]] = []

    for v in lesson.get("vocab", []):
        text = v.get("audioText") or clean_vocab_for_speech(v["word"])
        clips.append({"id": f"vocab_{v['id']}", "text": text, "gender": "default"})

    for pi, pg in enumerate(lesson.get("reader", [])):
        for idx, para in enumerate(pg.get("paragraphs", [])):
            text = strip_reader_markup(para["text"])
            clips.append({"id": f"para_{pi}_{idx}", "text": text, "gender": "default"})

    for r_idx, rnd in enumerate(lesson.get("matchingRounds", [])):
        for p_idx, pair in enumerate(rnd.get("pairs", [])):
            text = pair.get("audioText") or pair["target"].replace("...", " ").strip()
            clips.append({"id": f"match_{r_idx}_{p_idx}", "text": text, "gender": "default"})

    for sb in lesson.get("sentenceBuilder", []):
        text = " ".join(sb.get("tokens", []))
        clips.append({"id": f"sb_{sb['id']}", "text": text, "gender": "default"})

    for mode in lesson.get("sortingModes", []):
        for idx, item in enumerate(mode.get("items", [])):
            text = item.get("audioText") or item["word"].split(" ")[0]
            clips.append({"id": f"sort_{mode['id']}_{idx}", "text": text, "gender": "default"})

    for item in lesson.get("listening", []):
        clips.append({
            "id": f"listen_{item['id']}",
            "text": item["audio"],
            "gender": item.get("gender", "default"),
        })

    for scene in lesson.get("dialogues", []):
        for t_idx, turn in enumerate(scene.get("turns", [])):
            gender = turn.get("gender", "default")
            if not turn.get("options"):
                clips.append({"id": f"dlg_{scene['id']}_{t_idx}", "text": turn["text"], "gender": gender})
            else:
                for o_idx, opt in enumerate(turn["options"]):
                    if opt.get("ok"):
                        clips.append({"id": f"dlg_{scene['id']}_{t_idx}_{o_idx}", "text": opt["text"], "gender": gender})

    for m in lesson.get("spotMistake", []):
        clips.append({"id": f"sm_{m['id']}", "text": m["corrected"], "gender": "default"})

    return clips


def detect_available_engines() -> dict[str, bool]:
    has_mlx_audio = importlib.util.find_spec("mlx_audio") is not None
    return {
        "mlx_audio": has_mlx_audio,
        "chatterbox": has_mlx_audio,
        "piper": (
            importlib.util.find_spec("piper") is not None
            or importlib.util.find_spec("piper_tts") is not None
        ),
    }


def resolve_qwen_model(qwen_size: str = DEFAULT_QWEN_SIZE, qwen_model: str | None = None) -> str:
    if qwen_model:
        return qwen_model
    if qwen_size not in QWEN_SIZE_MODELS:
        raise ValueError(f"Unknown --qwen-size '{qwen_size}'. Choose from: {', '.join(QWEN_SIZE_MODELS)}")
    return QWEN_SIZE_MODELS[qwen_size]


def resolve_engine(requested: str, target_lang: str) -> str:
    avail = detect_available_engines()
    lang_prefix = target_lang.split("-")[0].lower()

    if requested == "qwen":
        if lang_prefix not in QWEN_LANG_MAP:
            raise RuntimeError(
                f"Qwen3-TTS does not natively support '{target_lang}' "
                f"(supported: {', '.join(sorted(QWEN_LANG_MAP))}). Use --engine chatterbox or --engine piper."
            )
        if not avail["mlx_audio"]:
            raise RuntimeError("Qwen3-TTS requires mlx-audio. Run with: uv run --python 3.12 --with mlx-audio ...")
        return "qwen"

    if requested == "chatterbox":
        if lang_prefix not in CHATTERBOX_LANGS:
            raise RuntimeError(
                f"Chatterbox Multilingual does not support '{target_lang}' "
                f"(supported: {', '.join(sorted(CHATTERBOX_LANGS))}). Use --engine piper."
            )
        if not avail["mlx_audio"]:
            raise RuntimeError("Chatterbox Multilingual requires mlx-audio. Run with: uv run --python 3.12 --with mlx-audio ...")
        return "chatterbox"

    if requested == "piper":
        if not avail["piper"]:
            raise RuntimeError("Piper TTS requires piper-tts. Run with: uv run --python 3.12 --with piper-tts ...")
        return "piper"

    # auto
    if avail["mlx_audio"] and lang_prefix in QWEN_LANG_MAP:
        return "qwen"
    if avail["mlx_audio"] and lang_prefix in CHATTERBOX_LANGS:
        return "chatterbox"
    if avail["piper"]:
        return "piper"
    raise RuntimeError(
        "No open-source TTS engine found in current Python environment.\n"
        "Run via uv with --with mlx-audio (Qwen3-TTS / Chatterbox) or --with piper-tts (Piper)."
    )


def resolve_audio_format(requested: str) -> str:
    if requested != "auto":
        return requested
    if shutil.which("ffmpeg"):
        return "mp3"
    if shutil.which("afconvert"):
        return "m4a"
    return "wav"


def convert_wav(wav_path: Path, out_path: Path, fmt: str) -> None:
    if fmt == "wav":
        shutil.move(str(wav_path), str(out_path))
        return
    if fmt == "mp3":
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path), "-b:a", "48k", str(out_path)],
            check=True,
        )
        wav_path.unlink(missing_ok=True)
        return
    if fmt == "m4a":
        subprocess.run(
            ["afconvert", "-f", "m4af", "-d", "aac", "-b", "48000", str(wav_path), str(out_path)],
            check=True,
        )
        wav_path.unlink(missing_ok=True)
        return
    raise ValueError(f"Unsupported format: {fmt}")


def write_pcm16_wav(path: Path, samples: Any, sample_rate: int) -> None:
    """Write float [-1, 1] 1D audio array to 16-bit PCM WAV without extra deps."""
    flat = samples.tolist() if hasattr(samples, "tolist") else list(samples)
    while flat and isinstance(flat[0], list):
        flat = flat[0]
    pcm = array.array("h", (max(-32768, min(32767, int(float(x) * 32767.0))) for x in flat))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def _concat_mlx_chunks(results: list[Any], default_sr: int) -> tuple[Any, int]:
    sr = getattr(results[0], "sample_rate", default_sr) or default_sr
    chunks = [r.audio for r in results]
    if len(chunks) == 1:
        return chunks[0], sr
    import mlx.core as mx

    return mx.concatenate(chunks, axis=-1), sr


class QwenSynthesizer:
    """Qwen3-TTS via mlx-audio supporting 0.6B, 1.7B CustomVoice, and 1.7B VoiceDesign."""

    def __init__(
        self,
        target_lang: str,
        qwen_size: str = DEFAULT_QWEN_SIZE,
        model_id: str | None = None,
        male_speaker: str = "Ryan",
        female_speaker: str = "Serena",
        instruct: str | None = None,
    ) -> None:
        from mlx_audio.tts.utils import load_model

        self.lang_name = QWEN_LANG_MAP[target_lang.split("-")[0].lower()]
        self.model_id = resolve_qwen_model(qwen_size=qwen_size, qwen_model=model_id)
        self.is_voice_design = "voicedesign" in self.model_id.lower()
        self.male_speaker = male_speaker
        self.female_speaker = female_speaker
        self.instruct = instruct or (
            f"Native {self.lang_name} speaker, warm studio voice, clear articulation at a steady learning pace."
            if self.is_voice_design
            else "Clear, natural pronunciation at a steady pace for language learners."
        )
        print(f"[qwen/mlx] Loading {self.model_id} ...", file=sys.stderr)
        self.model = load_model(self.model_id)
        self.sample_rate = getattr(self.model, "sample_rate", 24000)

    @property
    def voice_label(self) -> str:
        short = self.model_id.split("/")[-1]
        if self.is_voice_design:
            return f"{short} (VoiceDesign)"
        return f"{short} ({self.male_speaker}/{self.female_speaker})"

    def synthesize(self, text: str, wav_path: Path, gender: str = "default") -> None:
        if self.is_voice_design and hasattr(self.model, "generate_voice_design"):
            gender_hint = "female" if gender == "female" else "male"
            prompt_instruct = f"{gender_hint.capitalize()} {self.instruct}"
            results = list(
                self.model.generate_voice_design(
                    text=text,
                    language=self.lang_name,
                    instruct=prompt_instruct,
                )
            )
        elif hasattr(self.model, "generate_custom_voice"):
            speaker = self.female_speaker if gender == "female" else self.male_speaker
            results = list(
                self.model.generate_custom_voice(
                    text=text,
                    speaker=speaker,
                    language=self.lang_name,
                    instruct=self.instruct,
                )
            )
        else:
            speaker = self.female_speaker if gender == "female" else self.male_speaker
            results = list(self.model.generate(text=text, voice=speaker, lang_code=self.lang_name.lower()))

        if not results:
            raise RuntimeError(f"Qwen3-TTS returned empty audio for: {text!r}")
        audio, sr = _concat_mlx_chunks(results, self.sample_rate)
        write_pcm16_wav(wav_path, audio, sr)


def _ensure_chatterbox_ref_audio(target_lang: str, explicit_ref: str | None = None) -> Path:
    """Return a reference voice WAV for Chatterbox Multilingual.

    Chatterbox Multilingual v3 requires a short voice reference because its HF repo
    does not ship pre-computed conds.safetensors. When the user does not supply
    --chatterbox-ref, generate and cache a clean ~6s reference WAV automatically
    (via Piper if installed, otherwise macOS built-in `say`).
    """
    if explicit_ref:
        ref_path = Path(explicit_ref).expanduser()
        if not ref_path.exists():
            raise FileNotFoundError(f"Chatterbox reference audio not found: {ref_path}")
        return ref_path

    lang_code = target_lang.split("-")[0].lower()
    CHATTERBOX_REF_CACHE.mkdir(parents=True, exist_ok=True)
    cached_ref = CHATTERBOX_REF_CACHE / f"ref_{lang_code}.wav"
    if cached_ref.exists() and cached_ref.stat().st_size > 8000:
        return cached_ref

    sentence = CHATTERBOX_REF_SENTENCES.get(lang_code, CHATTERBOX_REF_SENTENCES["en"])
    avail = detect_available_engines()
    if avail["piper"]:
        try:
            ref_lang = target_lang if (
                target_lang.lower() in PIPER_DEFAULT_VOICES or lang_code in PIPER_DEFAULT_VOICES
            ) else "en-US"
            ref_text = sentence if ref_lang == target_lang else CHATTERBOX_REF_SENTENCES["en"]
            piper = PiperSynthesizer(target_lang=ref_lang)
            piper.synthesize(ref_text, cached_ref)
            if cached_ref.exists() and cached_ref.stat().st_size > 8000:
                print(f"[chatterbox] Cached default reference voice via Piper: {cached_ref.name}", file=sys.stderr)
                return cached_ref
        except Exception as exc:
            print(f"[chatterbox] Piper ref synthesis skipped ({exc}); falling back to macOS say.", file=sys.stderr)

    if shutil.which("say"):
        subprocess.run(
            ["say", "-o", str(cached_ref), "--data-format=LEI16@24000", CHATTERBOX_REF_SENTENCES["en"]],
            check=True,
        )
        print(f"[chatterbox] Cached default reference voice via macOS say: {cached_ref.name}", file=sys.stderr)
        return cached_ref

    raise RuntimeError(
        "Chatterbox Multilingual requires a reference audio clip (conds.safetensors is not bundled). "
        "Pass --chatterbox-ref /path/to/voice.wav or install piper-tts for auto-generated reference audio."
    )


class ChatterboxSynthesizer:
    """Chatterbox Multilingual (23 languages) via mlx-audio on Apple Silicon."""

    def __init__(
        self,
        target_lang: str,
        model_id: str | None = None,
        ref_audio: str | None = None,
    ) -> None:
        from mlx_audio.tts.utils import load_model

        self.lang_code = target_lang.split("-")[0].lower()
        if self.lang_code not in CHATTERBOX_LANGS:
            raise RuntimeError(f"Chatterbox Multilingual does not support '{target_lang}'.")
        self.model_id = model_id or DEFAULT_CHATTERBOX_MODEL
        self.ref_audio = ref_audio
        print(f"[chatterbox/mlx] Loading {self.model_id} ...", file=sys.stderr)
        self.model = load_model(self.model_id)
        self.sample_rate = getattr(self.model, "sample_rate", 24000)

        self._conds = getattr(self.model, "_conds", None)
        if self.ref_audio or self._conds is None:
            ref_path = _ensure_chatterbox_ref_audio(target_lang, self.ref_audio)
            self.ref_audio = str(ref_path)
            print(f"[chatterbox/mlx] Preparing voice conditionals from {ref_path.name} ...", file=sys.stderr)
            self._conds = self.model.prepare_conditionals(str(ref_path), self.sample_rate)

    @property
    def voice_label(self) -> str:
        short = self.model_id.split("/")[-1]
        ref = f" ref={Path(self.ref_audio).name}" if self.ref_audio else ""
        return f"{short} ({self.lang_code}{ref})"

    def synthesize(self, text: str, wav_path: Path, gender: str = "default") -> None:
        kwargs: dict[str, Any] = {"text": text, "lang_code": self.lang_code}
        if self._conds is not None:
            kwargs["conds"] = self._conds
        elif self.ref_audio:
            kwargs["ref_audio"] = self.ref_audio
        results = list(self.model.generate(**kwargs))
        if not results:
            raise RuntimeError(f"Chatterbox returned empty audio for: {text!r}")
        audio, sr = _concat_mlx_chunks(results, self.sample_rate)
        write_pcm16_wav(wav_path, audio, sr)


class PiperSynthesizer:
    """Piper TTS (ONNX CPU, 50+ languages, auto-downloads voices)."""

    def __init__(self, target_lang: str, voice_name: str | None = None) -> None:
        key_full = target_lang.lower()
        key_short = key_full.split("-")[0]
        self.voice_name = (
            voice_name
            or PIPER_DEFAULT_VOICES.get(key_full)
            or PIPER_DEFAULT_VOICES.get(key_short)
        )
        if not self.voice_name:
            raise RuntimeError(
                f"No default Piper voice configured for '{target_lang}'. Pass --piper-voice <voice_id>."
            )
        model_path = self._ensure_voice_downloaded(self.voice_name)
        try:
            from piper import PiperVoice
        except ImportError:
            from piper_tts import PiperVoice  # type: ignore

        print(f"[piper] Loading {model_path.name} ...", file=sys.stderr)
        self.voice = PiperVoice.load(str(model_path))

    @property
    def voice_label(self) -> str:
        return self.voice_name

    @staticmethod
    def _ensure_voice_downloaded(voice_name: str) -> Path:
        CACHE_ROOT.mkdir(parents=True, exist_ok=True)
        onnx_path = CACHE_ROOT / f"{voice_name}.onnx"
        json_path = CACHE_ROOT / f"{voice_name}.onnx.json"
        if onnx_path.exists() and json_path.exists():
            return onnx_path

        parts = voice_name.split("-")
        if len(parts) < 3:
            raise RuntimeError(f"Unexpected Piper voice id format: {voice_name}")
        locale = parts[0]
        lang = locale.split("_")[0]
        quality = parts[-1]
        speaker = "-".join(parts[1:-1])
        base_url = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/{lang}/{locale}/{speaker}/{quality}"

        for fname, dest in [(f"{voice_name}.onnx", onnx_path), (f"{voice_name}.onnx.json", json_path)]:
            url = f"{base_url}/{fname}"
            print(f"[piper] Downloading {url} ...", file=sys.stderr)
            urllib.request.urlretrieve(url, dest)
        return onnx_path

    def synthesize(self, text: str, wav_path: Path, gender: str = "default") -> None:
        with wave.open(str(wav_path), "wb") as wf:
            if hasattr(self.voice, "synthesize_wav"):
                self.voice.synthesize_wav(text, wf)
            else:
                self.voice.synthesize(text, wf)


def create_synthesizer(
    engine: str,
    target_lang: str,
    qwen_size: str = DEFAULT_QWEN_SIZE,
    qwen_model: str | None = None,
    qwen_speaker: str = "Ryan",
    qwen_female_speaker: str = "Serena",
    qwen_instruct: str | None = None,
    piper_voice: str | None = None,
    chatterbox_model: str | None = None,
    chatterbox_ref: str | None = None,
) -> tuple[str, Any]:
    resolved = resolve_engine(engine, target_lang)
    if resolved == "qwen":
        return resolved, QwenSynthesizer(
            target_lang=target_lang,
            qwen_size=qwen_size,
            model_id=qwen_model,
            male_speaker=qwen_speaker,
            female_speaker=qwen_female_speaker,
            instruct=qwen_instruct,
        )
    if resolved == "chatterbox":
        return resolved, ChatterboxSynthesizer(
            target_lang=target_lang,
            model_id=chatterbox_model,
            ref_audio=chatterbox_ref,
        )
    return resolved, PiperSynthesizer(target_lang=target_lang, voice_name=piper_voice)


def generate_lesson_audio(
    lesson: dict[str, Any],
    out_dir: Path,
    engine: str = "auto",
    audio_format: str = "auto",
    qwen_size: str = DEFAULT_QWEN_SIZE,
    qwen_model: str | None = None,
    qwen_speaker: str = "Ryan",
    qwen_female_speaker: str = "Serena",
    qwen_instruct: str | None = None,
    piper_voice: str | None = None,
    chatterbox_model: str | None = None,
    chatterbox_ref: str | None = None,
    dry_run: bool = False,
) -> tuple[dict[str, str], dict[str, Any]]:
    target_lang = lesson["meta"]["targetLang"]
    clips = collect_audio_clips(lesson)
    fmt = resolve_audio_format(audio_format)

    if dry_run:
        avail = detect_available_engines()
        print(f"[dry-run] Target language: {target_lang}, clips: {len(clips)}, format: {fmt}")
        print(f"[dry-run] Available engines: {avail}")
        for c in clips[:10]:
            print(f"  - {c['id']} ({c['gender']}): {c['text'][:70]}")
        if len(clips) > 10:
            print(f"  ... and {len(clips) - 10} more clips")
        return {}, {"engine": engine, "voice": "dry-run", "format": fmt, "clipCount": len(clips)}

    resolved, synth = create_synthesizer(
        engine=engine,
        target_lang=target_lang,
        qwen_size=qwen_size,
        qwen_model=qwen_model,
        qwen_speaker=qwen_speaker,
        qwen_female_speaker=qwen_female_speaker,
        qwen_instruct=qwen_instruct,
        piper_voice=piper_voice,
        chatterbox_model=chatterbox_model,
        chatterbox_ref=chatterbox_ref,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / ".audio-cache.json"
    cache: dict[str, str] = {}
    if cache_file.exists():
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    audio_map: dict[str, str] = {}
    generated = 0
    reused = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for idx, clip in enumerate(clips, start=1):
            cid = clip["id"]
            text = clip["text"]
            gender = clip["gender"]
            sig = hashlib.sha256(
                f"{resolved}|{synth.voice_label}|{fmt}|{gender}|{text}".encode("utf-8")
            ).hexdigest()[:16]
            rel_name = f"audio/{cid}.{fmt}"
            dest_file = out_dir / f"{cid}.{fmt}"

            if cache.get(cid) == sig and dest_file.exists():
                audio_map[cid] = rel_name
                reused += 1
                continue

            raw_wav = tmp_path / f"{cid}.wav"
            print(f"[{resolved}] ({idx}/{len(clips)}) {cid}: {text[:60]}", file=sys.stderr)
            synth.synthesize(text, raw_wav, gender=gender)
            convert_wav(raw_wav, dest_file, fmt)
            cache[cid] = sig
            audio_map[cid] = rel_name
            generated += 1

    cache_file.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "engine": resolved,
        "voice": synth.voice_label,
        "format": fmt,
        "clipCount": len(audio_map),
        "generated": generated,
        "reused": reused,
    }
    print(
        f"[done] Engine={resolved}, voice={synth.voice_label}, format={fmt}, "
        f"generated={generated}, cached={reused}, total={len(audio_map)}",
        file=sys.stderr,
    )
    return audio_map, meta


def print_catalog() -> None:
    print("=== Supported Open-Source TTS Engines & Voices ===")
    print("\n1. Qwen3-TTS (--engine qwen, 10 languages: " + ", ".join(sorted(QWEN_LANG_MAP)) + ")")
    print("   Sizes (--qwen-size):")
    for k, repo in QWEN_SIZE_MODELS.items():
        print(f"     - {k:12s} -> {repo}")
    print("   Preset speakers (--qwen-speaker / --qwen-female-speaker):")
    for spk, desc in QWEN_SPEAKERS.items():
        print(f"     - {spk:10s} : {desc}")

    print("\n2. Chatterbox Multilingual (--engine chatterbox, 23 languages)")
    print(f"   Default model: {DEFAULT_CHATTERBOX_MODEL}")
    print("   Languages: " + ", ".join(sorted(CHATTERBOX_LANGS)))

    print("\n3. Piper TTS (--engine piper, 50+ languages, fast CPU ONNX)")
    for lang, voices in PIPER_ALT_VOICES.items():
        print(f"   {lang}: {', '.join(voices)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate open-source TTS audio for a language lesson.")
    parser.add_argument("--list-voices", action="store_true", help="List available TTS engines, sizes, and voices")
    parser.add_argument("--lesson", help="Path to lesson.json")
    parser.add_argument("--out-dir", help="Output audio directory (default: <lesson_dir>/audio)")
    parser.add_argument("--engine", choices=["auto", "qwen", "piper", "chatterbox"], default="auto")
    parser.add_argument("--format", choices=["auto", "mp3", "m4a", "wav"], default="auto")
    parser.add_argument("--qwen-size", choices=list(QWEN_SIZE_MODELS.keys()), default=DEFAULT_QWEN_SIZE)
    parser.add_argument("--qwen-model", default=None, help="Override Qwen3-TTS model repo/path")
    parser.add_argument("--qwen-speaker", default="Ryan", help="Default/male Qwen speaker")
    parser.add_argument("--qwen-female-speaker", default="Serena", help="Female Qwen speaker for dialogues")
    parser.add_argument("--qwen-instruct", default=None, help="Voice/style instruction (especially for 1.7b-design)")
    parser.add_argument("--piper-voice", default=None, help="Override Piper voice ID (e.g. de_DE-thorsten-high)")
    parser.add_argument("--chatterbox-model", default=None, help="Override Chatterbox MLX model repo")
    parser.add_argument("--chatterbox-ref", default=None, help="Optional reference WAV for Chatterbox voice cloning")
    parser.add_argument("--dry-run", action="store_true", help="List clips and resolved settings without synthesizing")
    args = parser.parse_args()

    if args.list_voices:
        print_catalog()
        return 0
    if not args.lesson:
        parser.error("--lesson is required unless --list-voices is specified")

    lesson_path = Path(args.lesson).resolve()
    lesson = json.loads(lesson_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (lesson_path.parent / "audio")

    audio_map, meta = generate_lesson_audio(
        lesson=lesson,
        out_dir=out_dir,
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
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps({"audio": audio_map, "audioMeta": meta}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
