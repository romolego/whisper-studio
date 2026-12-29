from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from backend import app, longform, storage, transcriber


class GigaAMStudioTests(unittest.TestCase):
    def setUp(self) -> None:
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for key, path in {
            "DATA_DIR": root,
            "DB_PATH": root / "studio.db",
            "UPLOADS_DIR": root / "sessions",
            "TEMP_DIR": root / "temp",
            "DICTATIONS_DIR": root / "dictations",
            "COOKIES_DIR": root / "cookies",
        }.items():
            stack.enter_context(patch.object(storage, key, path))
        stack.enter_context(patch.dict(storage.DEFAULT_SETTINGS, {
            "managed_storage_root": str(storage.UPLOADS_DIR),
            "temporary_storage_root": str(storage.TEMP_DIR),
        }))
        storage.init_db()
        self.audio = root / "sample.wav"
        self.audio.write_bytes(b"fixture")
        self.project = storage.create_session("Проверка движка")

    def test_selects_gigaam_for_new_files_and_preserves_explicit_whisper(self):
        chosen = "gigaam-v4-ctc"
        item = {
            "id": "staged", "session_id": self.project["id"],
            "original_name": "sample.wav", "stored_path": str(self.audio),
            "duration_seconds": 18.0, "audio_streams": [{"index": 0}],
        }
        with patch("backend.app.gigaam.require_ready"), \
             patch.object(storage, "get_media", return_value=item), \
             patch.object(storage, "remove_media_record"), \
             patch.object(app.media, "clear_track_previews"), \
             patch.object(app, "enqueue_project_job"):
            self.assertEqual(app.settings()["default_transcription_model"], chosen)
            self.assertEqual(app.settings()["dictation_default_model"], chosen)
            response = app.edit_settings(app.SettingsPatch(default_transcription_model=chosen))
            self.assertEqual(response["default_transcription_model"], chosen)
            request = {"items": [{"media_id": "staged", "audio_stream_index": 0}]}
            queued = app.enqueue_staged_media(app.MediaEnqueue(**request))[0]
            self.assertEqual(queued["options"]["model"], chosen)
            self.assertEqual(queued["options"]["language"], "auto")
            explicit = app.enqueue_staged_media(app.MediaEnqueue(**request, model="studio"))[0]
            self.assertEqual(explicit["options"].get("model", "studio"), "studio")

    def test_both_variants_are_accepted_by_rerun_and_link_requests(self):
        for model in ("gigaam-v4-ctc", "gigaam-v4-rnnt"):
            with self.subTest(model=model):
                rerun = app.JobRerun(language="ru", quality="accurate", model=model)
                download = app.UrlDownloadStart(url="https://example.com/audio", transcription_model=model)
                self.assertEqual(rerun.model, model)
                self.assertEqual(download.transcription_model, model)

    def test_legacy_seeded_whisper_switches_to_ctc_and_new_choice_survives_restart(self):
        storage.update_settings({"default_transcription_model": "studio"})
        with storage.connect() as db:
            db.execute("PRAGMA user_version = 0")
        with patch.object(app.gigaam, "require_ready"):
            storage.init_db()
            self.assertEqual(storage.get_settings()["default_transcription_model"], "gigaam-v4-ctc")
            storage.update_settings({"default_transcription_model": "studio", "dictation_default_model": "studio"})
            storage.init_db()
            self.assertEqual(storage.get_settings()["default_transcription_model"], "studio")
            self.assertEqual(storage.get_settings()["dictation_default_model"], "studio")

    def test_missing_model_leaves_prior_default_and_upload_untouched(self):
        with patch("backend.app.gigaam.require_ready", side_effect=RuntimeError("GigaAM не установлена")):
            with self.assertRaises(HTTPException) as error:
                app.edit_settings(app.SettingsPatch(default_transcription_model="gigaam-v4-rnnt"))
            self.assertEqual(error.exception.status_code, 409)
            self.assertEqual(app.settings()["default_transcription_model"], "studio")
            with patch.object(storage, "get_media") as get_media:
                with self.assertRaises(HTTPException) as error:
                    app.enqueue_staged_media(app.MediaEnqueue(
                        model="gigaam-v4-rnnt", items=[{"media_id": "staged", "audio_stream_index": 0}],
                    ))
                self.assertEqual(error.exception.status_code, 409)
                get_media.assert_not_called()

    def test_gigaam_word_timestamps_use_original_scale_after_trim(self):
        model = "gigaam-v4-rnnt"
        job = storage.create_job(
            self.project["id"], "sample.wav", self.audio,
            {
                "model": model, "language": "ru", "quality": "fast",
                "audio_stream_index": 0, "trim_start_seconds": 6.0, "trim_end_seconds": 10.0,
                "timestamps": "words", "formatting": "formatted", "diarization": False,
            },
        )
        segment = SimpleNamespace(
            start=0.25, end=2.0, text="Проверка связи.",
            words=[
                SimpleNamespace(start=0.25, end=1.0, word="Проверка", probability=None),
                SimpleNamespace(start=1.1, end=2.0, word="связи.", probability=None),
            ],
        )
        with patch("backend.transcriber.gigaam.transcribe", return_value=([segment], "cuda")) as decode, \
             patch.object(transcriber, "_load_model") as whisper, \
             patch.object(transcriber, "_clip_duration", return_value=4.0), \
             patch.object(transcriber, "extract_audio", side_effect=lambda _src, _index, dst, *_args, **_kw: dst.write_bytes(b"fixture")):
            transcriber.transcribe_job(job["id"])
        whisper.assert_not_called()
        self.assertEqual(decode.call_args.args[0], model)
        complete = storage.get_job(job["id"])
        self.assertEqual(complete["status"], "completed", complete["error"])
        result = json.loads(Path(complete["outputs"]["json"]).read_text(encoding="utf-8-sig"))
        self.assertEqual(result["device"], "cuda")
        self.assertEqual(result["language"], "unknown")
        self.assertIsNone(result["language_probability"])
        self.assertEqual(result["model"], model)
        self.assertIn("00:00:06,250 --> 00:00:08,000", Path(complete["outputs"]["srt"]).read_text(encoding="utf-8"))
        word = result["segments"][0]["words"][0]
        self.assertEqual((word["word"], word["start"], word["end"]), ("Проверка", 6.25, 7.0))
        self.assertNotIn("probability", word)

    def test_gigaam_stitches_windows_using_word_boundaries(self):
        def word(text: str, start: float, end: float):
            return SimpleNamespace(word=text, start=start, end=end, probability=None)

        segment = SimpleNamespace(
            start=8.0, end=12.0, text="До после.",
            words=[word("До", 8.5, 9.5), word("после.", 10.1, 11.0)],
        )
        with patch.object(storage, "update_job"):
            first = transcriber._collect_segments(
                [segment], "job", 20, 0, 0, True, word_window_end=10,
            )
            second = transcriber._collect_segments(
                [segment], "job", 20, 0, 10, True, word_window_end=20,
            )
        self.assertEqual([s["text"] for s in first + second], ["До", "после."])
        self.assertEqual([s["start"] for s in first + second], [8.5, 10.1])

    def test_gigaam_resumes_and_rediarizes_without_losing_asr_metadata(self):
        model = "gigaam-v4-ctc"
        options = {
            "model": model, "language": "en", "quality": "accurate",
            "timestamps": "words", "formatting": "formatted", "diarization": False,
        }
        job = storage.create_job(self.project["id"], "sample.wav", self.audio, options)
        segment = {
            "start": 2.0, "end": 3.2, "text": "To be continued.",
            "words": [{"word": "To", "start": 2.0, "end": 2.2}],
        }
        longform.save(job, longform.signature(self.audio, options), 20.0, [segment], device="cuda")
        with patch.object(transcriber, "_clip_duration", return_value=20.0), \
             patch.object(longform, "plan", return_value=[(0.0, 20.0)]), \
             patch("backend.transcriber.gigaam.transcribe") as decode:
            transcriber.transcribe_job(job["id"])
        decode.assert_not_called()
        complete = storage.get_job(job["id"])
        self.assertEqual(complete["status"], "completed", complete["error"])
        result_path = Path(complete["outputs"]["json"])
        before = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertEqual((before["model"], before["device"], before["language_probability"]), (model, "cuda", None))

        storage.prepare_job_rerun(job["id"], {"diarization": True, "diarization_engine": "nemotron"}, "diarization")
        with patch.object(transcriber.diarization, "assign_speakers", side_effect=lambda _src, segments, *_args, **_kw: segments):
            transcriber.diarize_existing_job(job["id"])
        after = json.loads(result_path.read_text(encoding="utf-8"))
        for key in ("model", "device", "language_probability", "language", "segments"):
            self.assertEqual(after[key], before[key])

    def test_longform_checkpoints_distinguish_all_engines(self):
        models = ("studio", "large-v3", "gigaam-v4-ctc", "gigaam-v4-rnnt")
        signatures = {longform.signature(self.audio, {"model": model}) for model in models}
        self.assertEqual(len(signatures), len(models))


if __name__ == "__main__":
    unittest.main()
