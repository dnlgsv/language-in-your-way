"""End-to-end test suite for the language-lesson-builder skill pipeline."""

from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / ".agents" / "skills" / "language-lesson-builder" / "scripts"
EXAMPLE_LESSON = ROOT / "examples" / "berlin-coffee-shop" / "lesson.json"

sys.path.insert(0, str(SCRIPTS_DIR))
import build_lesson  # noqa: E402
import generate_audio  # noqa: E402
import serve  # noqa: E402
import vocab_bank  # noqa: E402


class TestPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.lesson = json.loads(EXAMPLE_LESSON.read_text(encoding="utf-8"))

    def test_example_lesson_validates(self) -> None:
        errors = build_lesson.validate_lesson(self.lesson)
        self.assertEqual(errors, [], f"Validation errors: {errors}")

    def test_collect_audio_clips(self) -> None:
        clips = generate_audio.collect_audio_clips(self.lesson)
        ids = [c["id"] for c in clips]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate clip IDs found")
        self.assertTrue(any(cid.startswith("vocab_") for cid in ids))
        self.assertTrue(any(cid.startswith("para_") for cid in ids))
        self.assertTrue(any(cid.startswith("listen_") for cid in ids))
        self.assertTrue(any(cid.startswith("dlg_") for cid in ids))

    def test_vocab_bank_cross_lesson_dedup_and_progress(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            lesson_dir = tr / "lessons" / "berlin-coffee-shop"
            lesson_dir.mkdir(parents=True)

            ann1, bank1 = vocab_bank.sync_lesson_into_bank(
                self.lesson, lesson_dir, project_root=tr, rebuild_hub=True
            )
            self.assertEqual(len(bank1["entries"]), len(self.lesson["vocab"]))
            self.assertTrue(all(v["bankStatus"] == "new" for v in ann1["vocab"]))
            self.assertTrue((tr / "vocab" / "de-DE.html").exists())

            # Mark one known, one review, and add a custom word
            res = vocab_bank.merge_progress(
                "de-DE",
                {
                    "statuses": {"bahnhof": "known", "auspacken": "review"},
                    "customWords": [
                        {
                            "word": "der Apfelkuchen",
                            "lemma": "der Apfelkuchen",
                            "translation": "apple cake",
                            "example": "Ein Stück Apfelkuchen, bitte.",
                            "lessonId": "berlin-coffee-shop",
                        }
                    ],
                },
                project_root=tr,
                rebuild_hub=True,
            )
            self.assertEqual(res["updated"], 3)
            self.assertEqual(res["total"], len(self.lesson["vocab"]) + 1)

            # Sync a second lesson reusing the same vocab
            lesson2 = json.loads(json.dumps(self.lesson))
            lesson2["meta"]["id"] = "berlin-coffee-shop-2"
            ann2, _ = vocab_bank.sync_lesson_into_bank(
                lesson2, lesson_dir, project_root=tr, rebuild_hub=True
            )
            by_id = {v["id"]: v for v in ann2["vocab"]}
            self.assertEqual(by_id["bahnhof"]["bankStatus"], "known")
            self.assertEqual(by_id["auspacken"]["bankStatus"], "review")
            self.assertEqual(by_id["auspacken"]["seenCount"], 2)

    def test_build_html_and_embed_audio(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            audio_dir = tr / "audio"
            audio_dir.mkdir()
            wav = audio_dir / "vocab_bahnhof.wav"
            samples = [0.2 * math.sin(2 * math.pi * 440 * i / 16000) for i in range(1600)]
            generate_audio.write_pcm16_wav(wav, samples, 16000)

            embedded = build_lesson.embed_audio_as_data_uris({"vocab_bahnhof": "audio/vocab_bahnhof.wav"}, tr)
            self.assertTrue(embedded["vocab_bahnhof"].startswith("data:audio/wav;base64,"))

            out_html = tr / "index.html"
            compiled = dict(self.lesson)
            compiled["audio"] = embedded
            compiled["audioMeta"] = {"engine": "piper", "voice": "test", "embedded": True}
            build_lesson.build_html(compiled, out_html)

            txt = out_html.read_text(encoding="utf-8")
            self.assertNotIn("__LESSON_DATA_PLACEHOLDER__", txt)
            self.assertNotIn("__PAGE_TITLE__", txt)
            self.assertIn("berlin-coffee-shop", txt)

    def test_qwen_sizes_and_chatterbox_langs(self) -> None:
        self.assertEqual(
            generate_audio.resolve_qwen_model("0.6b"),
            "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
        )
        self.assertEqual(
            generate_audio.resolve_qwen_model("1.7b"),
            "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit",
        )
        self.assertEqual(
            generate_audio.resolve_qwen_model("1.7b-design"),
            "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
        )
        self.assertIn("de", generate_audio.CHATTERBOX_LANGS)
        self.assertEqual(len(generate_audio.CHATTERBOX_LANGS), 23)
        self.assertEqual(len(generate_audio.QWEN_SPEAKERS), 9)

    def test_serve_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            (tr / "vocab").mkdir()
            analyzer = serve.LocalPhraseAnalyzer(model_id=None)
            audio_maker = serve.InstantAudioMaker(enabled=False)

            def invoke(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
                raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
                h = serve.SyncHandler.__new__(serve.SyncHandler)
                h.project_root = tr
                h.analyzer = analyzer
                h.audio_maker = audio_maker
                h.path = path
                h.headers = {"Content-Length": str(len(raw_body))}
                h.rfile = io.BytesIO(raw_body)
                captured: dict[str, object] = {}

                def fake_send_json(code: int, obj: dict) -> None:
                    captured["code"] = code
                    captured["obj"] = obj

                h._send_json = fake_send_json  # type: ignore[method-assign]
                if method == "GET":
                    h.do_GET()
                else:
                    h.do_POST()
                return int(captured["code"]), captured["obj"]  # type: ignore[return-value]

            code, health = invoke("GET", "/api/health")
            self.assertEqual(code, 200)
            self.assertTrue(health["ok"])
            self.assertTrue(health["autoSync"])

            code, added = invoke(
                "POST",
                "/api/vocab/de-DE/add",
                {
                    "phrase": "der Apfelkuchen",
                    "translation": "apple cake",
                    "example": "Ein Stück Apfelkuchen, bitte.",
                    "lessonId": "berlin-coffee-shop",
                    "useLlm": False,
                },
            )
            self.assertEqual(code, 200)
            self.assertTrue(added["ok"])
            self.assertEqual(added["entry"]["translation"], "apple cake")
            self.assertTrue((tr / "vocab" / "de-DE.json").exists())
            self.assertTrue((tr / "vocab" / "de-DE.html").exists())

            code, synced = invoke(
                "POST",
                "/api/vocab/de-DE/sync",
                {"statuses": {"apfelkuchen": "known"}},
            )
            self.assertEqual(code, 200)
            self.assertEqual(synced["updated"], 1)

            # Test /api/audio/revoice with a stubbed synthesizer
            class DummySynth:
                voice_label = "dummy-qwen-1.7b"

                def synthesize(self, text: str, wav_path: Path, gender: str = "default") -> None:
                    samples = [0.1 * math.sin(2 * math.pi * 440 * i / 16000) for i in range(1600)]
                    generate_audio.write_pcm16_wav(wav_path, samples, 16000)

            audio_maker._get_synth = lambda **kwargs: ("qwen", DummySynth())  # type: ignore[method-assign]
            code, rv = invoke(
                "POST",
                "/api/audio/revoice",
                {
                    "clipId": "vocab_bahnhof",
                    "text": "der Bahnhof",
                    "targetLang": "de-DE",
                    "engine": "qwen",
                    "qwenSize": "1.7b",
                    "qwenSpeaker": "Aiden",
                },
            )
            self.assertEqual(code, 200)
            self.assertTrue(rv["ok"])
            self.assertEqual(rv["engine"], "qwen")
            self.assertIn("/vocab/audio/revoice_vocab_bahnhof_", rv["audioUrl"])


if __name__ == "__main__":
    unittest.main()
