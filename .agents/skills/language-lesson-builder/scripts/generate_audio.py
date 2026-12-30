#!/usr/bin/env python3
"""Open-source TTS audio generator for language-lesson-builder.

Supports switching between:
  - qwen  : Qwen3-TTS via mlx-audio (Apple Silicon) or qwen-tts (PyTorch/CUDA/CPU)
  - piper : Piper TTS (fast CPU ONNX, 50+ languages, auto-downloads voices)
  - auto  : Picks qwen if installed & language supported, else piper

Outputs compressed .mp3 (if ffmpeg is installed), .m4a (via macOS afconvert),
or .wav (fallback) and caches clips by content hash to avoid regenerating
unchanged lines.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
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

DEFAULT_QWEN_MLX_MODEL = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"
DEFAULT_QWEN_TORCH_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
CACHE_ROOT = Path.home() / ".cache" / "language-lesson-builder" / "piper-voices"


def strip_reader_markup(text: str) -> str:
    return re.sub(r"\{\{[^|]+\|([^}]+)\}\}", r"\1", text).strip()


def clean_vocab_for_speech(word: str) -> str:
    cleaned = re.sub(r"\(.*?\)", "", word)
    cleaned = cleaned.replace("...", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def collect_audio_clips(lesson: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract all deterministic (clip_id, text, gender) entries from lesson.json."""
    clips: list[dict[str, Any]] = []

    # 1. Vocab
    for v in lesson.get("vocab", []):
        text = v.get("audioText") or clean_vocab_for_speech(v["word"])
        clips.append({"id": f"vocab_{v['id']}", "text": text, "gender": "default"})

    # 2. Reader paragraphs
    for pi, pg in enumerate(lesson.get("reader", [])):
        for idx, para in enumerate(pg.get("paragraphs", [])):
            text = strip_reader_markup(para["text"])
            clips.append({"id": f"para_{pi}_{idx}", "text": text, "gender": "default"})

    # 3. Matching pairs
    for r_idx, rnd in enumerate(lesson.get("matchingRounds", [])):
        for p_idx, pair in enumerate(rnd.get("pairs", [])):
            text = pair.get("audioText") or pair["target"].replace("...", " ").strip()
            clips.append({"id": f"match_{r_idx}_{p_idx}", "text": text, "gender": "default"})

    # 4. Sentence builder
    for sb in lesson.get("sentenceBuilder", []):
        text = " ".join(sb.get("tokens", []))
        clips.append({"id": f"sb_{sb['id']}", "text": text, "gender": "default"})

    # 5. Sorting items
    for mode in lesson.get("sortingModes", []):
        for idx, item in enumerate(mode.get("items", [])):
            text = item.get("audioText") or item["word"].split(" ")[0]
            clips.append({"id": f"sort_{mode['id']}_{idx}", "text": text, "gender": "default"})

    # 6. Listening lab
    for item in lesson.get("listening", []):
        clips.append({
            "id": f"listen_{item['id']}",
            "text": item["audio"],
            "gender": item.get("gender", "default"),
        })

    # 7. Dialogue turns
    for scene in lesson.get("dialogues", []):
        for t_idx, turn in enumerate(scene.get("turns", [])):
            gender = turn.get("gender", "default")
            if not turn.get("options"):
                clips.append({
                    "id": f"dlg_{scene['id']}_{t_idx}",
                    "text": turn["text"],
                    "gender": gender,
                })
            else:
                for o_idx, opt in enumerate(turn["options"]):
                    if opt.get("ok"):
                        clips.append({
                            "id": f"dlg_{scene['id']}_{t_idx}_{o_idx}",
                            "text": opt["text"],
                            "gender": gender,
                        })

    # 8. Spot the mistake (corrected sentences)
    for m in lesson.get("spotMistake", []):
        clips.append({"id": f"sm_{m['id']}", "text": m["corrected"], "gender": "default"})

    return clips


def detect_available_engines() -> dict[str, bool]:
    import importlib.util

    return {
        "mlx_audio": importlib.util.find_spec("mlx_audio") is not None,
        "qwen_tts": importlib.util.find_spec("qwen_tts") is not None,
        "piper": (
            importlib.util.find_spec("piper") is not None
            or importlib.util.find_spec("piper_tts") is not None
        ),
    }


def resolve_engine(requested: str, target_lang: str) -> str:
    avail = detect_available_engines()
    lang_prefix = target_lang.split("-")[0].lower()
    qwen_ok = (avail["mlx_audio"] or avail["qwen_tts"]) and lang_prefix in QWEN_LANG_MAP
    piper_ok = avail["piper"]

    if requested == "qwen":
        if lang_prefix not in QWEN_LANG_MAP:
            raise RuntimeError(
                f"Qwen3-TTS does not natively support '{target_lang}' "
                f"(supported: {', '.join(sorted(QWEN_LANG_MAP))}). Use --engine piper instead."
            )
        if not (avail["mlx_audio"] or avail["qwen_tts"]):
            raise RuntimeError(
                "Qwen3-TTS backend not installed. Install with:\n"
                "  Apple Silicon: uv pip install mlx-audio soundfile\n"
                "  CUDA/CPU:      uv pip install qwen-tts soundfile"
            )
        return "qwen"

    if requested == "piper":
        if not piper_ok:
            raise RuntimeError(
                "Piper TTS is not installed. Install with:\n"
                "  uv pip install piper-tts"
            )
        return "piper"

    # auto
    if qwen_ok:
        return "qwen"
    if piper_ok:
        return "piper"
    raise RuntimeError(
        "No open-source TTS engine found in current Python environment.\n"
        "Install Qwen3-TTS (mlx-audio / qwen-tts) or Piper TTS (piper-tts).\n"
        "See references/tts-setup.md for one-command uv instructions."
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
    if hasattr(samples, "tolist"):
        flat = samples.tolist()
    else:
        flat = list(samples)
    # Flatten if nested (e.g. [[...]])
    while flat and isinstance(flat[0], list):
        flat = flat[0]
    pcm = array.array("h", (max(-32768, min(32767, int(float(x) * 32767.0))) for x in flat))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


class QwenSynthesizer:
    def __init__(
        self,
        target_lang: str,
        model_id: str | None = None,
        male_speaker: str = "Ryan",
        female_speaker: str = "Serena",
        instruct: str = "Clear, natural pronunciation at a steady pace for language learners.",
    ) -> None:
        self.lang_name = QWEN_LANG_MAP[target_lang.split("-")[0].lower()]
        self.male_speaker = male_speaker
        self.female_speaker = female_speaker
        self.instruct = instruct
        avail = detect_available_engines()

        if avail["mlx_audio"]:
            from mlx_audio.tts.utils import load_model

            self.backend = "mlx"
            self.model_id = model_id or DEFAULT_QWEN_MLX_MODEL
            print(f"[qwen/mlx] Loading {self.model_id} ...", file=sys.stderr)
            self.model = load_model(self.model_id)
            self.sample_rate = getattr(self.model, "sample_rate", 24000)
        else:
            import torch
            from qwen_tts import Qwen3TTSModel

            self.backend = "torch"
            self.model_id = model_id or DEFAULT_QWEN_TORCH_MODEL
            device = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            print(f"[qwen/torch] Loading {self.model_id} on {device} ...", file=sys.stderr)
            self.model = Qwen3TTSModel.from_pretrained(self.model_id, device_map=device)
            self.sample_rate = 24000

    @property
    def voice_label(self) -> str:
        return f"{self.model_id} ({self.male_speaker}/{self.female_speaker})"

    def synthesize(self, text: str, wav_path: Path, gender: str = "default") -> None:
        speaker = self.female_speaker if gender == "female" else self.male_speaker
        if self.backend == "mlx":
            if hasattr(self.model, "generate_custom_voice"):
                results = list(
                    self.model.generate_custom_voice(
                        text=text,
                        speaker=speaker,
                        language=self.lang_name,
                        instruct=self.instruct,
                    )
                )
            else:
                results = list(
                    self.model.generate(
                        text=text,
                        voice=speaker,
                        lang_code=self.lang_name.lower(),
                    )
                )
            if not results:
                raise RuntimeError(f"Qwen MLX returned empty audio for: {text!r}")
            sr = getattr(results[0], "sample_rate", self.sample_rate) or self.sample_rate
            audio_chunks = [r.audio for r in results]
            if len(audio_chunks) == 1:
                audio = audio_chunks[0]
            else:
                import mlx.core as mx

                audio = mx.concatenate(audio_chunks, axis=-1)
            write_pcm16_wav(wav_path, audio, sr)
        else:
            wavs, sr = self.model.generate_custom_voice(
                text=text,
                language=self.lang_name,
                speaker=speaker,
                instruct=self.instruct,
            )
            write_pcm16_wav(wav_path, wavs[0], sr)


class PiperSynthesizer:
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

        # Parse voice_name like de_DE-thorsten-high -> de/de_DE/thorsten/high/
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


def generate_lesson_audio(
    lesson: dict[str, Any],
    out_dir: Path,
    engine: str = "auto",
    audio_format: str = "auto",
    qwen_model: str | None = None,
    qwen_speaker: str = "Ryan",
    qwen_female_speaker: str = "Serena",
    piper_voice: str | None = None,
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

    resolved = resolve_engine(engine, target_lang)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / ".audio-cache.json"
    cache: dict[str, str] = {}
    if cache_file.exists():
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    if resolved == "qwen":
        synth: Any = QwenSynthesizer(
            target_lang=target_lang,
            model_id=qwen_model,
            male_speaker=qwen_speaker,
            female_speaker=qwen_female_speaker,
        )
    else:
        synth = PiperSynthesizer(target_lang=target_lang, voice_name=piper_voice)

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
        f"[done] Engine={resolved}, format={fmt}, generated={generated}, cached={reused}, total={len(audio_map)}",
        file=sys.stderr,
    )
    return audio_map, meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate open-source TTS audio for a language lesson.")
    parser.add_argument("--lesson", required=True, help="Path to lesson.json")
    parser.add_argument("--out-dir", help="Output audio directory (default: <lesson_dir>/audio)")
    parser.add_argument("--engine", choices=["auto", "qwen", "piper"], default="auto")
    parser.add_argument("--format", choices=["auto", "mp3", "m4a", "wav"], default="auto")
    parser.add_argument("--qwen-model", default=None, help="Override Qwen3-TTS model repo/path")
    parser.add_argument("--qwen-speaker", default="Ryan", help="Default/male Qwen speaker")
    parser.add_argument("--qwen-female-speaker", default="Serena", help="Female Qwen speaker for dialogues")
    parser.add_argument("--piper-voice", default=None, help="Override Piper voice ID (e.g. de_DE-thorsten-high)")
    parser.add_argument("--dry-run", action="store_true", help="List clips and resolved settings without synthesizing")
    args = parser.parse_args()

    lesson_path = Path(args.lesson).resolve()
    lesson = json.loads(lesson_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (lesson_path.parent / "audio")

    audio_map, meta = generate_lesson_audio(
        lesson=lesson,
        out_dir=out_dir,
        engine=args.engine,
        audio_format=args.format,
        qwen_model=args.qwen_model,
        qwen_speaker=args.qwen_speaker,
        qwen_female_speaker=args.qwen_female_speaker,
        piper_voice=args.piper_voice,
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
