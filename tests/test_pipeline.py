"""Automated unit and integration tests for the Viral Stream Highlight Editor pipeline."""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import time
import types
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import feedback_memory
import layout_detector
import main_pipeline
import pipeline_utils
import step1_audio_transcribe
import step2_llm_curator
import step3_resolve_exporter
import step4_preview_render
from scripts.calc_webcam_crop import compute_webcam_crop


def _make_test_config(tmp_dir: Path) -> dict:
    videos_dir = tmp_dir / "Videos"
    workspace_dir = tmp_dir / "Workspace"
    resolve_dir = tmp_dir / "Resolve_Imports"
    output_dir = tmp_dir / "Output_Shorts"
    history_file = tmp_dir / "processed_history.json"
    log_dir = tmp_dir / "logs"

    for d in (videos_dir, workspace_dir, resolve_dir, output_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    return {
        "paths": {
            "ffmpeg_bin": "ffmpeg",
            "ffprobe_bin": "ffprobe",
        },
        "resolved_paths": {
            "raw_videos_dir": videos_dir,
            "workspace_dir": workspace_dir,
            "resolve_imports_dir": resolve_dir,
            "output_shorts_dir": output_dir,
            "history_file": history_file,
            "log_dir": log_dir,
            "system_prompt_file": PROJECT_ROOT / "prompts" / "gemma4_editor_system.txt",
        },
        "ingestion": {
            "extensions": [".mkv", ".mp4"],
            "lookback_hours": 18,
            "lock_check_seconds": 0,
            "lock_poll_interval_seconds": 1,
        },
        "audio": {
            "mic_track": 2,
            "game_track": 3,
            "sample_rate": 16000,
            "game_mix_volume": 0.35,
            "spike_window_seconds": 0.5,
            "spike_prominence_db": 8.5,
            "min_spike_distance_seconds": 8.0,
        },
        "whisper": {
            "model_size": "large-v3-turbo",
            "device": "cuda",
            "compute_type": "float16",
            "language": "th",
            "word_timestamps": True,
            "vad_filter": True,
            "beam_size": 5,
            "min_candidates": 2,
            "max_candidates": 12,
            "min_clip_seconds": 25.0,
            "max_clip_seconds": 75.0,
            "merge_gap_seconds": 12.0,
        },
        "ollama": {
            "base_url": "http://127.0.0.1:11434/v1",
            "model": "gemma4:12b",
            "context_length": 32768,
            "temperature": 0.2,
            "timeout_seconds": 60,
            "max_pass1_clips": 5,
            "min_final_clips": 3,
            "max_final_clips": 5,
            "min_viral_score": 7.0,
            "keyframe_percentages": [0.0, 0.35, 0.70, 0.95],
            "keyframe_width": 960,
            "unload_after_use": True,
        },
        "obs_layout": {
            "source_width": 1920,
            "source_height": 1080,
            "mode": "split_webcam",
            "gameplay_crop": {"x": 420, "y": 0, "w": 1080, "h": 1080},
            "webcam_crop": {"x": 1420, "y": 780, "w": 480, "h": 270},
            "split_top_height": 1240,
            "split_bottom_height": 680,
        },
        "resolve_export": {
            "width": 1080,
            "height": 1920,
            "fps": 60,
            "silence_cut_threshold_seconds": 0.35,
            "speech_pad_seconds": 0.10,
            "enable_teaser_cold_open": True,
        },
        "render": {
            "video_codec": "h264_nvenc",
            "nvenc_preset": "p5",
            "nvenc_cq": 23,
            "audio_codec": "aac",
            "audio_bitrate": "192k",
            "font_name": "Tahoma",
            "subtitle_font_size": 64,
            "subtitle_margin_v": 420,
            "hook_font_size": 56,
            "hook_margin_v": 160,
            "allow_cpu_fallback": True,
        },
        "telegram": {
            "enabled": True,
            "bot_token": "test_token",
            "chat_id": "12345",
            "max_upload_mb": 48.0,
        },
        "cleanup": {
            "enabled": True,
            "retention_days": 7,
            "dry_run": False,
        },
    }


class TestPipelineUtils(unittest.TestCase):
    def test_windows_wsl_path_mapping(self) -> None:
        self.assertEqual(
            pipeline_utils.windows_to_wsl_path(r"D:\Streams\Workspace\clip.mp4"),
            "/mnt/d/Streams/Workspace/clip.mp4",
        )
        self.assertEqual(
            pipeline_utils.wsl_to_windows_path("/mnt/c/Users/ohm/Videos/live stream.mkv"),
            "C:/Users/ohm/Videos/live stream.mkv",
        )
        uri = pipeline_utils.to_windows_file_uri("/mnt/c/Users/ohm/Videos/live stream.mkv")
        self.assertEqual(uri, "file:///C:/Users/ohm/Videos/live%20stream.mkv")

    def test_history_tracking_and_size_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            vid = tmp / "stream.mkv"
            vid.write_bytes(b"1234567890")
            hist_path = tmp / "processed_history.json"

            hist = pipeline_utils.load_history(hist_path)
            self.assertFalse(pipeline_utils.is_video_processed(hist, vid))

            pipeline_utils.record_processed_video(hist_path, vid, "run_01", 3, ["out.mp4"])
            hist = pipeline_utils.load_history(hist_path)
            self.assertTrue(pipeline_utils.is_video_processed(hist, vid))

            # If file size changed (e.g., overwritten), history should not falsely match
            vid.write_bytes(b"12345")
            self.assertFalse(pipeline_utils.is_video_processed(hist, vid))

    def test_load_json_config_with_dotenv_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / ".env").write_text("TELEGRAM_BOT_TOKEN=secret_from_env\n", encoding="utf-8")
            cfg_file = tmp / "config.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "paths": {
                            "raw_videos_dir": "./videos",
                            "workspace_dir": "./ws",
                        },
                        "telegram": {"bot_token": ""},
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("TELEGRAM_BOT_TOKEN", None)
                cfg = pipeline_utils.load_config(cfg_file)
                self.assertEqual(cfg["telegram"]["bot_token"], "secret_from_env")
                self.assertEqual(cfg["resolved_paths"]["workspace_dir"], (tmp / "ws").resolve())


class TestStep1AudioTranscribe(unittest.TestCase):
    def test_file_lock_check_detects_growing_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            vid = tmp / "recording.mkv"
            vid.write_bytes(b"abc")

            self.assertTrue(step1_audio_transcribe.is_file_unlocked(vid, lock_check_seconds=0))

            # Simulate OBS actively writing bytes during the stability poll
            def append_during_sleep(_seconds: float) -> None:
                with vid.open("ab") as fh:
                    fh.write(b"more_obs_stream_bytes")

            with mock.patch("time.sleep", side_effect=append_during_sleep):
                self.assertFalse(
                    step1_audio_transcribe.is_file_unlocked(
                        vid, lock_check_seconds=10.0, poll_interval_seconds=5.0
                    )
                )

    def test_probe_media_multitrack_vs_singletrack(self) -> None:
        multitrack_json = {
            "format": {"duration": "300.5"},
            "streams": [
                {"codec_type": "video", "width": 1920, "height": 1080, "avg_frame_rate": "60/1"},
                {"codec_type": "audio", "index": 1, "codec_name": "aac", "channels": 2, "sample_rate": "48000"},
                {"codec_type": "audio", "index": 2, "codec_name": "aac", "channels": 1, "sample_rate": "48000"},
                {"codec_type": "audio", "index": 3, "codec_name": "aac", "channels": 2, "sample_rate": "48000"},
            ],
        }
        singletrack_json = {
            "format": {"duration": "120.0"},
            "streams": [
                {"codec_type": "video", "width": 1920, "height": 1080, "avg_frame_rate": "60/1"},
                {"codec_type": "audio", "index": 1, "codec_name": "aac", "channels": 2, "sample_rate": "48000"},
            ],
        }

        with mock.patch(
            "step1_audio_transcribe.run_command",
            return_value=mock.Mock(stdout=json.dumps(multitrack_json)),
        ):
            info = step1_audio_transcribe.probe_media(
                Path("test.mkv"), audio_cfg={"mic_track": 2, "game_track": 3}
            )
            self.assertTrue(info["is_multitrack"])
            self.assertEqual(info["mic_audio_order"], 1)  # 0-based track 2
            self.assertEqual(info["game_audio_order"], 2)  # 0-based track 3

        with mock.patch(
            "step1_audio_transcribe.run_command",
            return_value=mock.Mock(stdout=json.dumps(singletrack_json)),
        ):
            info_single = step1_audio_transcribe.probe_media(
                Path("single.mp4"), audio_cfg={"mic_track": 2, "game_track": 3}
            )
            self.assertFalse(info_single["is_multitrack"])
            self.assertEqual(info_single["mic_audio_order"], 0)
            self.assertIsNone(info_single["game_audio_order"])

    def test_whisper_transcription_and_vram_cleanup(self) -> None:
        fake_word = types.SimpleNamespace(start=1.0, end=1.4, word="แตกหนึ่ง", probability=0.95)
        fake_seg = types.SimpleNamespace(start=1.0, end=2.5, text="แตกหนึ่ง สวยพี่", words=[fake_word])
        fake_info = types.SimpleNamespace(language="th", language_probability=0.99)

        fake_model_instance = mock.Mock()
        fake_model_instance.transcribe.return_value = (iter([fake_seg]), fake_info)
        fake_whisper_mod = types.SimpleNamespace(
            WhisperModel=mock.Mock(return_value=fake_model_instance)
        )

        with mock.patch.dict(sys.modules, {"faster_whisper": fake_whisper_mod}):
            with mock.patch("step1_audio_transcribe.release_cuda_memory") as release_mock:
                segments = step1_audio_transcribe.transcribe_audio_with_whisper(
                    Path("mic_clean.wav"),
                    whisper_cfg={"model_size": "large-v3-turbo", "compute_type": "float16", "language": "th"},
                )

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["text"], "แตกหนึ่ง สวยพี่")
        self.assertEqual(segments[0]["words"][0]["word"], "แตกหนึ่ง")
        fake_whisper_mod.WhisperModel.assert_called_once_with(
            "large-v3-turbo", device="cuda", compute_type="float16"
        )
        release_mock.assert_called_once()

    def test_build_candidate_windows_bounds_and_markers(self) -> None:
        transcript = [
            {"start": 10.0, "end": 14.0, "text": "เฮ้ยมาแล้วว", "words": []},
            {"start": 14.5, "end": 18.0, "text": "โลว์แล้ว ยิงเลย", "words": []},
            {"start": 20.0, "end": 25.0, "text": "แตกหนึ่ง ชุบหน่อย", "words": []},
            {"start": 120.0, "end": 135.0, "text": "ตีป้อมเลยเพื่อน", "words": []},
        ]
        spikes = {
            "baseline_db": -35.0,
            "window_seconds": 0.5,
            "db_series": [-35.0] * 400,
            "spikes": [
                {"time": 16.0, "db": -12.0, "prominence": 23.0, "relative_db": 23.0},
                {"time": 125.0, "db": -15.0, "prominence": 20.0, "relative_db": 20.0},
            ],
        }
        markers = [{"time": 16.5, "note": "CLUTCH"}]
        cands = step1_audio_transcribe.build_candidate_windows(
            transcript_segments=transcript,
            spike_result=spikes,
            video_duration=200.0,
            obs_markers=markers,
            min_candidates=2,
            max_candidates=8,
            min_clip_sec=25.0,
            max_clip_sec=75.0,
        )
        self.assertGreaterEqual(len(cands), 2)
        for cand in cands:
            self.assertGreaterEqual(cand["duration"], 25.0)
            self.assertLessEqual(cand["duration"], 75.0)
        self.assertEqual(cands[0]["obs_markers"], markers)

    def test_detect_audio_spikes_with_real_wav(self) -> None:
        try:
            import numpy as np
            from scipy.io import wavfile
        except ImportError:
            self.skipTest("numpy/scipy not installed in current interpreter")

        sr = 16000
        duration = 20
        t = np.linspace(0, duration, sr * duration, endpoint=False)
        # Quiet baseline (~ -32 dBFS) plus two loud spikes at 5s and 14s
        signal = 0.02 * np.sin(2 * np.pi * 220 * t)
        signal[sr * 5 : int(sr * 5.8)] += 0.65 * np.sin(2 * np.pi * 440 * t[: int(sr * 0.8)])
        signal[sr * 14 : int(sr * 14.8)] += 0.70 * np.sin(2 * np.pi * 520 * t[: int(sr * 0.8)])
        pcm = np.clip(signal * 32767.0, -32768, 32767).astype(np.int16)

        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "mic_clean.wav"
            wavfile.write(str(wav_path), sr, pcm)
            res = step1_audio_transcribe.detect_audio_spikes(
                wav_path, window_seconds=0.5, prominence_db=8.5, min_distance_seconds=4.0
            )
            self.assertGreaterEqual(len(res["spikes"]), 2)
            spike_times = [s["time"] for s in res["spikes"]]
            self.assertTrue(any(4.5 <= st <= 6.5 for st in spike_times))
            self.assertTrue(any(13.5 <= st <= 15.5 for st in spike_times))

    def test_project_config_yaml_loads_cleanly(self) -> None:
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("PyYAML not installed in current interpreter")

        cfg = pipeline_utils.load_config(PROJECT_ROOT / "config.yaml")
        self.assertEqual(cfg["ollama"]["model"], "gemma4:12b")
        self.assertEqual(cfg["resolve_export"]["width"], 1080)
        self.assertEqual(cfg["resolve_export"]["height"], 1920)
        self.assertEqual(cfg["resolve_export"]["fps"], 60)


class TestStep2LlmCurator(unittest.TestCase):
    def test_extract_json_payload_handles_fences_and_trailing_commas(self) -> None:
        raw = 'Here is the output:\n```json\n{"selected_clips": [{"clip_id": "clip_01",}],}\n```'
        parsed = step2_llm_curator.extract_json_payload(raw)
        self.assertEqual(parsed["selected_clips"][0]["clip_id"], "clip_01")

    def test_filter_verified_clips_threshold_and_fallback(self) -> None:
        clips_high = [
            {"clip_id": "a", "viral_score": 8.5},
            {"clip_id": "b", "viral_score": 7.2},
            {"clip_id": "c", "viral_score": 9.1},
            {"clip_id": "d", "viral_score": 5.0},
        ]
        filtered = step2_llm_curator.filter_verified_clips(clips_high, min_viral_score=7.0, min_final_clips=3)
        self.assertEqual(len(filtered), 3)
        self.assertEqual([c["viral_score"] for c in filtered], [9.1, 8.5, 7.2])

        # Fewer than 3 clips >= 7.0 -> keeps top 3 overall
        clips_low = [
            {"clip_id": "a", "viral_score": 8.0},
            {"clip_id": "b", "viral_score": 6.5},
            {"clip_id": "c", "viral_score": 6.1},
            {"clip_id": "d", "viral_score": 4.0},
        ]
        filtered_low = step2_llm_curator.filter_verified_clips(clips_low, min_viral_score=7.0, min_final_clips=3)
        self.assertEqual(len(filtered_low), 3)
        self.assertEqual([c["viral_score"] for c in filtered_low], [8.0, 6.5, 6.1])

    def test_run_step2_two_pass_multimodal_and_unload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_test_config(tmp)
            run_dir = cfg["resolved_paths"]["workspace_dir"] / "run_01"
            run_dir.mkdir(parents=True, exist_ok=True)

            step1_data = {
                "run_id": "run_01",
                "media_info": {"video_path": str(tmp / "Videos" / "stream.mkv"), "duration": 180.0},
                "transcript_segments": [
                    {"start": 10.0, "end": 14.0, "text": "โลวแล้ว", "words": []},
                    {"start": 15.0, "end": 42.0, "text": "แตกหนึ่ง สวยพี่", "words": []},
                ],
                "spikes": [{"time": 38.0, "prominence": 15.0}],
                "candidates": [
                    {
                        "candidate_id": "cand_01",
                        "start": 10.0,
                        "end": 45.0,
                        "duration": 35.0,
                        "peak_db": -10.0,
                        "relative_db": 22.0,
                        "spike_score": 25.0,
                        "obs_markers": [],
                        "chat_bursts": [],
                        "segments": [{"start": 10.0, "end": 42.0, "text": "โลวแล้ว แตกหนึ่ง"}],
                    }
                ],
            }

            pass1_resp = {
                "selected_clips": [
                    {
                        "clip_id": "clip_01",
                        "viral_score": 8.0,
                        "category": "intense_clutch",
                        "start_time": 10.0,
                        "end_time": 42.0,
                        "teaser_segment": {"start": 37.5, "end": 39.3},
                        "hook_options": ["ช็อตนี้ตึงจัด!"],
                        "caption_and_hashtags": "คลัทช์สวย #Gaming",
                        "edit_markers": [{"timestamp": 38.0, "type": "ZOOM_IN_120", "note": "หน้าเหวอ"}],
                        "corrected_segments": [{"start": 10.0, "end": 14.0, "text": "โลว์แล้ว"}],
                    }
                ]
            }
            pass2_resp = {
                "selected_clips": [
                    {
                        **pass1_resp["selected_clips"][0],
                        "viral_score": 9.2,
                    }
                ]
            }

            fake_client = mock.Mock(spec=step2_llm_curator.OllamaClient)
            fake_client.model = "gemma4:12b"
            fake_client.chat_json.side_effect = [pass1_resp, pass2_resp]

            def fake_ffmpeg(cmd, **kwargs):
                Path(cmd[-1]).write_bytes(b"FAKEJPEG")
                return mock.Mock(returncode=0)

            with mock.patch("step2_llm_curator.run_command", side_effect=fake_ffmpeg):
                res = step2_llm_curator.run_step2(cfg, step1_data, run_dir, client=fake_client)

            self.assertEqual(len(res["selected_clips"]), 1)
            self.assertEqual(res["selected_clips"][0]["viral_score"], 9.2)
            # Whisper-anchored merging preserves BOTH segments even though LLM only corrected 1
            self.assertEqual(len(res["selected_clips"][0]["corrected_segments"]), 2)
            self.assertEqual(res["selected_clips"][0]["corrected_segments"][0]["text"], "โลว์แล้ว")
            self.assertEqual(res["selected_clips"][0]["corrected_segments"][1]["text"], "แตกหนึ่ง สวยพี่")
            self.assertEqual(len(res["selected_clips"][0]["keyframes"]), 4)
            # Verify Pass 2 received multimodal list content with 4 image_url frames
            p2_call_content = fake_client.chat_json.call_args_list[1].kwargs["user_content"]
            image_parts = [p for p in p2_call_content if p["type"] == "image_url"]
            self.assertEqual(len(image_parts), 4)
            fake_client.unload_model.assert_called_once()

    def test_verify_and_proofread_subtitles_two_step_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_test_config(tmp)
            cfg["ollama"]["subtitle_verification"] = {
                "enabled": True,
                "two_step": True,
                "pass3a_temperature": 0.15,
                "pass3b_temperature": 0.05,
                "max_hook_chars": 26,
                "max_length_expansion_ratio": 2.5,
            }
            run_dir = cfg["resolved_paths"]["workspace_dir"] / "run_p3"
            run_dir.mkdir(parents=True, exist_ok=True)

            transcript_segments = [
                {
                    "start": 10.0,
                    "end": 12.0,
                    "text": "เปิดSTEEMแล้วโบร",
                    "avg_prob": 0.45,
                    "min_prob": 0.30,
                    "low_confidence": True,
                    "detected_language": "th",
                    "words": [{"start": 10.0, "end": 12.0, "word": "เปิดSTEEMแล้วโบร", "probability": 0.30}],
                },
                {
                    "start": 12.5,
                    "end": 15.0,
                    "text": "nice try bro",
                    "avg_prob": 0.95,
                    "min_prob": 0.92,
                    "low_confidence": False,
                    "detected_language": "en",
                    "words": [{"start": 12.5, "end": 15.0, "word": "nice try bro", "probability": 0.95}],
                },
                {
                    "start": 15.5,
                    "end": 18.0,
                    "text": "ฟลอว์เลสเลยนะ",
                    "avg_prob": 0.91,
                    "min_prob": 0.88,
                    "low_confidence": False,
                    "detected_language": "th",
                    "words": [{"start": 15.5, "end": 18.0, "word": "ฟลอว์เลสเลยนะ", "probability": 0.91}],
                },
            ]
            clips = [
                {
                    "clip_id": "clip_01",
                    "viral_score": 8.9,
                    "category": "intense_clutch",
                    "start_time": 10.0,
                    "end_time": 18.0,
                    "hook_options": ["เมื่อเพื่อนเปิดสตรีม", "จังหวะนี้คือที่สุด!"],
                    "caption_and_hashtags": "เล่นตึงจัด #Valorant",
                    "edit_markers": [{"timestamp": 16.0, "type": "ZOOM_IN_120", "note": "หน้าเหวอ"}],
                    "corrected_segments": [
                        {"start": 10.0, "end": 12.0, "text": "เปิด STEEM แล้วโบร"},
                        {"start": 12.5, "end": 15.0, "text": "nice try bro"},
                        {"start": 15.5, "end": 18.0, "text": "ฟลอว์เลสเลยนะ"},
                    ],
                }
            ]
            step2_json = run_dir / "step2_output.json"
            step2_json.write_text(json.dumps({"selected_clips": clips}, ensure_ascii=False), encoding="utf-8")

            pass3a_resp = {
                "repairs": [
                    {"id": 0, "text": "เปิดSteamแล้วโบร"},
                    {"id": 1, "text": "nice try bro"},
                    {"id": 2, "text": "ฟลอว์เลสเลยนะ"},
                ],
                "hook_options": ["เมื่อเพื่อนเปิดสตรีม", "เปิด Steam ปุ๊บโหดปั๊บ 😂"],
            }
            pass3b_resp = {
                "verified_lines": [
                    {"id": 0, "text": "เปิด Steam แล้วโบร"},
                    {"id": 1, "text": "nice try bro"},
                    # Hallucinated huge expansion should be rejected in favor of Pass 3a's line
                    {"id": 2, "text": "ฟลอว์เลสเลยนะ " + ("คำมั่วที่ถูกสร้างขึ้นมาเองยาวมากกก " * 5)},
                ],
                "hook_options": [
                    "จังหวะนี้คือที่สุด!",
                    "เปิด Steam ปุ๊บโหดปั๊บ 😂",
                    "นี่คือพาดหัวที่ยาวเกินยี่สิบหกตัวอักษรแน่นอนครับ",
                ],
            }

            fake_client = mock.Mock(spec=step2_llm_curator.OllamaClient)
            fake_client.model = "gemma4:12b"
            fake_client.chat_json.side_effect = [pass3a_resp, pass3b_resp]

            with mock.patch("step2_llm_curator.release_cuda_memory") as release_mock:
                result = step2_llm_curator.refine_curated_clips_transcripts(
                    config=cfg,
                    clips=clips,
                    refined_segments=transcript_segments,
                    client=fake_client,
                    run_dir=run_dir,
                )

            self.assertEqual(len(result), 1)
            segs = result[0]["corrected_segments"]
            # Strict 1-to-1 count & exact timestamps preserved
            self.assertEqual(len(segs), 3)
            self.assertEqual([(s["start"], s["end"]) for s in segs], [(10.0, 12.0), (12.5, 15.0), (15.5, 18.0)])
            # Thai+English spacing & NFC normalization applied; hallucination rejected
            self.assertEqual(segs[0]["text"], "เปิด Steam แล้วโบร")
            self.assertEqual(segs[1]["text"], "nice try bro")
            self.assertEqual(segs[2]["text"], "ฟลอว์เลสเลยนะ")
            # Cliché hooks rejected and <= 26 chars enforced
            self.assertEqual(result[0]["hook_options"][0], "เปิด Steam ปุ๊บโหดปั๊บ 😂")
            self.assertTrue(all(len(h) <= 26 for h in result[0]["hook_options"]))
            self.assertFalse(any(h.startswith("เมื่อ") or "จังหวะนี้คือที่สุด" in h for h in result[0]["hook_options"]))
            # Verification metadata & persistence
            meta = result[0]["subtitle_verification"]
            self.assertTrue(meta["enabled"])
            self.assertTrue(meta["two_step"])
            self.assertEqual(meta["passes_run"], ["3a", "3b"])
            self.assertEqual(meta["lines_total"], 3)
            self.assertEqual(meta["lines_modified"], 1)
            persisted = json.loads(step2_json.read_text(encoding="utf-8"))
            self.assertEqual(persisted["selected_clips"][0]["corrected_segments"][0]["text"], "เปิด Steam แล้วโบร")
            # Temperature forwarded to Pass 3a & Pass 3b + VRAM unloaded
            self.assertEqual(fake_client.chat_json.call_args_list[0].kwargs["temperature"], 0.15)
            self.assertEqual(fake_client.chat_json.call_args_list[1].kwargs["temperature"], 0.05)
            fake_client.unload_model.assert_called_once()
            release_mock.assert_called_once()

    def test_verify_and_proofread_subtitles_disabled_and_error_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_test_config(Path(td))
            clips = [
                {
                    "clip_id": "clip_01",
                    "start_time": 10.0,
                    "end_time": 15.0,
                    "hook_options": ["ช็อตตึงจัด"],
                    "corrected_segments": [{"start": 10.0, "end": 15.0, "text": "ตีป้อมเลย"}],
                }
            ]
            t_segs = [{"start": 10.0, "end": 15.0, "text": "ตีป้อมเลย", "words": []}]

            cfg["ollama"]["subtitle_verification"] = {"enabled": False}
            fake_client = mock.Mock(spec=step2_llm_curator.OllamaClient)
            out_disabled = step2_llm_curator.verify_and_proofread_subtitles(
                cfg, clips, t_segs, client=fake_client
            )
            fake_client.chat_json.assert_not_called()
            self.assertFalse(out_disabled[0]["subtitle_verification"]["enabled"])
            self.assertEqual(out_disabled[0]["subtitle_verification"]["passes_run"], [])

            cfg["ollama"]["subtitle_verification"] = {"enabled": True, "two_step": True}
            fake_client.chat_json.side_effect = RuntimeError("Ollama offline")
            with mock.patch("step2_llm_curator.release_cuda_memory") as release_mock:
                out_fallback = step2_llm_curator.verify_and_proofread_subtitles(
                    cfg, clips, t_segs, client=fake_client
                )
            self.assertEqual(out_fallback[0]["corrected_segments"][0]["text"], "ตีป้อมเลย")
            self.assertEqual(out_fallback[0]["subtitle_verification"]["passes_run"], [])
            fake_client.unload_model.assert_called_once()
            release_mock.assert_called_once()

    def test_filter_verified_clips_drops_low_score_junk(self) -> None:
        clips = [
            {"clip_id": "a", "viral_score": 8.5},
            {"clip_id": "b", "viral_score": 2.0},
        ]
        filtered = step2_llm_curator.filter_verified_clips(
            clips, min_viral_score=7.0, min_final_clips=3, min_acceptable_score=5.0
        )
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["viral_score"], 8.5)


class TestStep3AndStep4ResolveRender(unittest.TestCase):
    def test_fcpxml_srt_ass_and_ffmpeg_filtergraph(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_test_config(tmp)
            run_dir = cfg["resolved_paths"]["workspace_dir"] / "run_02"
            run_dir.mkdir(parents=True, exist_ok=True)

            video_path = cfg["resolved_paths"]["raw_videos_dir"] / "stream_2026.mkv"
            video_path.write_bytes(b"FAKEVIDEO")

            step1_data = {
                "run_id": "run_02",
                "media_info": {
                    "video_path": str(video_path),
                    "filename": video_path.name,
                    "duration": 300.0,
                    "width": 1920,
                    "height": 1080,
                    "fps": 60.0,
                    "audio_streams": [
                        {"audio_order": 0, "channels": 2, "sample_rate": 48000},
                        {"audio_order": 1, "channels": 1, "sample_rate": 48000},
                        {"audio_order": 2, "channels": 2, "sample_rate": 48000},
                    ],
                    "is_multitrack": True,
                    "mic_audio_order": 1,
                    "game_audio_order": 2,
                },
                "transcript_segments": [
                    {
                        "start": 10.0,
                        "end": 12.5,
                        "text": "โลวแล้ว ยิงเลย",
                        "words": [
                            {"start": 10.0, "end": 11.2, "word": "โลวแล้ว"},
                            {"start": 11.3, "end": 12.5, "word": "ยิงเลย"},
                        ],
                    },
                    # 2.5s silence gap between 12.5 and 15.0 -> should be jump-cut!
                    {
                        "start": 15.0,
                        "end": 18.0,
                        "text": "แตกหนึ่ง ว้าวซ่า",
                        "words": [
                            {"start": 15.0, "end": 16.5, "word": "แตกหนึ่ง"},
                            {"start": 16.6, "end": 18.0, "word": "ว้าวซ่า"},
                        ],
                    },
                ],
            }
            step2_data = {
                "selected_clips": [
                    {
                        "clip_id": "clip_01",
                        "viral_score": 8.9,
                        "category": "intense_clutch",
                        "start_time": 10.0,
                        "end_time": 18.0,
                        "teaser_segment": {"start": 16.0, "end": 17.8},
                        "hook_options": ["ช็อตนี้ตึงจัด!"],
                        "caption_and_hashtags": "โคตรตึง #ValorantTH",
                        "edit_markers": [
                            {"timestamp": 11.5, "type": "ZOOM_IN_120", "note": "หน้าเหวอ"},
                            {"timestamp": 16.5, "type": "SFX_BOOM", "note": "ปิดเกม"},
                        ],
                        "corrected_segments": [
                            {"start": 10.0, "end": 12.5, "text": "โลว์แล้ว ยิงเลย"},
                            {"start": 15.0, "end": 18.0, "text": "แตกหนึ่ง ว้าวซ่า"},
                        ],
                    }
                ]
            }

            step3_out = step3_resolve_exporter.run_step3(
                cfg, step1_data, step2_data, run_dir, date_prefix="2026-12-15"
            )
            pkg = step3_out["packages"][0]
            plan = pkg["timeline_plan"]

            # 1 teaser + 2 speech chunks (silence gap 12.5..15.0 cut)
            self.assertEqual(len(plan["timeline_segments"]), 3)
            self.assertTrue(plan["timeline_segments"][0]["is_teaser"])

            fcpxml_text = Path(pkg["fcpxml_path"]).read_text(encoding="utf-8")
            self.assertIn('version="1.9"', fcpxml_text)
            self.assertIn("<!DOCTYPE fcpxml>", fcpxml_text)
            xml_body = fcpxml_text.split("<!DOCTYPE fcpxml>\n", 1)[1]
            root = ET.fromstring(xml_body)
            seq = root.find(".//sequence")
            self.assertIsNotNone(seq)
            self.assertEqual(root.find(".//format[@id='r1']").attrib["width"], "1080")
            self.assertEqual(root.find(".//format[@id='r1']").attrib["height"], "1920")

            # V2 webcam connected clips on lane="1" with -96dB mute
            v2_clips = root.findall(".//asset-clip[@lane='1']")
            self.assertEqual(len(v2_clips), 3)
            self.assertEqual(v2_clips[0].find("adjust-volume").attrib["amount"], "-96dB")

            # Timeline markers present
            markers = [m.attrib["value"] for m in root.findall(".//marker")]
            self.assertTrue(any("[HOOK]" in m for m in markers))
            self.assertTrue(any("[ZOOM_IN]" in m for m in markers))
            self.assertTrue(any("[SFX_HIT]" in m for m in markers))

            # Verify SRT & ASS files (animated floating Hook Pill only in preview_burn.ass)
            srt_text = Path(pkg["srt_path"]).read_text(encoding="utf-8")
            self.assertIn("โลว์แล้ว", srt_text)
            self.assertIn("ยิงเลย", srt_text)
            ass_text = Path(pkg["ass_path"]).read_text(encoding="utf-8")
            self.assertIn("PlayResX: 1080", ass_text)
            self.assertNotIn("ช็อตนี้ตึงจัด!", ass_text)
            burn_text = Path(pkg["burn_ass_path"]).read_text(encoding="utf-8")
            self.assertIn("HookPillBg", burn_text)
            self.assertIn("ช็อตนี้ตึงจัด!", burn_text)
            self.assertIn(r"\fscx65\fscy65", burn_text)
            self.assertIn("0:00:03.00,HookBanner", burn_text)

            # Verify FFmpeg filtergraph with BGM ducking, SFX delay & CPU fallback render flow
            fg = step4_preview_render.build_ffmpeg_filtergraph(
                timeline_segments=plan["timeline_segments"],
                media_info=step1_data["media_info"],
                obs_layout=cfg["obs_layout"],
                resolve_cfg=cfg["resolve_export"],
                audio_cfg=cfg["audio"],
                fonts_dir="../../../fonts",
                render_cfg=cfg["render"],
                total_duration=plan["total_duration"],
                has_bgm=True,
                sfx_events=[(1.2, tmp / "boom.wav")],
            )
            self.assertIn("highpass=f=80", fg)
            self.assertIn("loudnorm=I=-14:TP=-1.5:LRA=11", fg)
            self.assertIn("aresample=48000", fg)
            self.assertIn("sidechaincompress", fg)
            self.assertIn("adelay=1200|1200", fg)
            self.assertIn("afade=t=in", fg)
            self.assertIn("setsar=1", fg)
            self.assertIn("vstack=inputs=2", fg)
            self.assertIn("ass=preview_burn.ass:fontsdir=../../../fonts", fg)

            # Test NVENC failure -> libx264 fallback
            calls = []

            def fake_render_run(cmd, **kwargs):
                calls.append(cmd)
                if "h264_nvenc" in cmd:
                    raise pipeline_utils.SubprocessError("No NVENC", cmd=cmd, returncode=1)
                Path(cmd[-1]).write_bytes(b"MP4DATA")
                return mock.Mock(returncode=0)

            with mock.patch("step4_preview_render.run_command", side_effect=fake_render_run):
                step4_out = step4_preview_render.run_step4(cfg, step3_out, run_dir)

            self.assertEqual(len(calls), 2)
            self.assertIn("h264_nvenc", calls[0])
            self.assertIn("libx264", calls[1])
            self.assertTrue(Path(step4_out["rendered_clips"][0]["mp4_path"]).exists())

    def test_ass_animations_thai_english_wrapping_and_zoom_filtergraph(self) -> None:
        # Mixed Thai+English normalization, visual width, and balanced 2-line ASS wrapping
        mixed = step3_resolve_exporter._normalize_mixed_thai_english("เปิดSteamแล้วbro")
        self.assertEqual(mixed, "เปิด Steam แล้ว bro")
        self.assertTrue(step3_resolve_exporter._is_noise_thai_char("ะ"))
        self.assertFalse(step3_resolve_exporter._is_noise_thai_char("ก็"))

        subtitles = [
            {
                "start": 0.5,
                "end": 2.4,
                "text": "เปิด Steam แล้ว เล่น Valorant กัน bro วันนี้ตึงจัด",
                "words": [
                    {"start": 0.5, "end": 0.9, "text": "เปิด"},
                    {"start": 0.9, "end": 1.3, "text": "Steam"},
                    {"start": 1.3, "end": 1.7, "text": "แล้ว"},
                    {"start": 1.7, "end": 2.0, "text": "เล่น"},
                    {"start": 2.0, "end": 2.4, "text": "Valorant"},
                ],
            }
        ]
        ass_out = step3_resolve_exporter.generate_ass_content(
            subtitles=subtitles,
            render_cfg={
                "font_name": "IBM Plex Sans Thai",
                "subtitle_font_size": 66,
                "subtitle_pop_animation": True,
                "subtitle_highlight_color": "&H0038D4FF&",
            },
            resolve_cfg={"width": 1080, "height": 1920},
            hook_title="เปิด Steam ปุ๊บตึงปั๊บ 🔥",
            total_duration=5.0,
        )
        # Bold=0 and Spacing=0 keep bundled Bold .ttf fonts crisp with zero Thai vowel/tone overlap
        self.assertIn("Style: KaraokeWord,IBM Plex Sans Thai,66,&H00FFFFFF,&H0038D4FF,&H000A0A0A,&H90000000,0,0,0,0,100,100,0,0,1", ass_out)
        # Snappy 100% -> 114% -> 100% ease-out pop-in without vertical jitter
        self.assertIn(r"\fscx100\fscy100\t(0,30,\fscx114\fscy114)\t(30,85,0.6,\fscx100\fscy100)", ass_out)
        self.assertIn(r"{\c&H0038D4FF&}Steam{\c&H00FFFFFF&}", ass_out)
        self.assertIn(r"\N", ass_out)
        self.assertIn("HookPillBg", ass_out)
        self.assertIn("HookBanner", ass_out)

        # Zoom windows for split_webcam vs gameplay_only
        markers = [
            {"timeline_time": 1.2, "label": "[ZOOM_IN]", "note": "หน้าเหวอตอนโดนยิง"},
            {"timeline_time": 4.0, "label": "[ZOOM_IN]", "note": "คลัทช์ headshot"},
        ]
        gp_w, wc_w = step4_preview_render._collect_zoom_windows(
            timeline_markers=markers,
            mode="split_webcam",
            total_duration=8.0,
            render_cfg={"zoom_webcam_scale": 1.16, "zoom_gameplay_scale": 1.14, "zoom_companion_scale": 1.06},
        )
        self.assertEqual(len(gp_w), 2)
        self.assertEqual(len(wc_w), 2)
        self.assertAlmostEqual(wc_w[0][2], 0.16)
        self.assertAlmostEqual(gp_w[0][2], 0.06)
        self.assertAlmostEqual(gp_w[1][2], 0.14)
        self.assertAlmostEqual(wc_w[1][2], 0.06)

        gp_only_w, wc_only_w = step4_preview_render._collect_zoom_windows(
            timeline_markers=markers,
            mode="gameplay_only",
            total_duration=8.0,
            render_cfg={},
        )
        self.assertEqual(len(gp_only_w), 2)
        self.assertEqual(wc_only_w, [])

        # Dynamic punch-in filtergraph + divider + equalizer + teaser-end whoosh
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sfx_dir = tmp / "sfx"
            sfx_dir.mkdir()
            (sfx_dir / "boom.wav").write_bytes(b"RIFF")
            (sfx_dir / "whoosh.wav").write_bytes(b"RIFF")
            sfx_events = step4_preview_render.collect_sfx_events(
                sfx_dir=sfx_dir,
                timeline_markers=[{"timeline_time": 4.2, "label": "[SFX_HIT]", "note": "boom"}],
                total_duration=8.0,
                teaser_end=1.8,
            )
            self.assertEqual(len(sfx_events), 2)
            self.assertEqual(sfx_events[0][1].name, "whoosh.wav")
            self.assertAlmostEqual(sfx_events[0][0], 1.8)

            fg = step4_preview_render.build_ffmpeg_filtergraph(
                timeline_segments=[
                    {"source_start": 10.0, "source_end": 11.8, "duration": 1.8, "timeline_start": 0.0, "timeline_end": 1.8, "is_teaser": True},
                    {"source_start": 12.0, "source_end": 18.2, "duration": 6.2, "timeline_start": 1.8, "timeline_end": 8.0, "is_teaser": False},
                ],
                media_info={"mic_audio_order": 1, "game_audio_order": None},
                obs_layout={
                    "mode": "split_webcam",
                    "gameplay_crop": {"x": 260, "y": 0, "w": 1080, "h": 1080},
                    "webcam_crop": {"x": 1350, "y": 760, "w": 560, "h": 315},
                    "split_top_height": 1260,
                    "split_bottom_height": 660,
                },
                resolve_cfg={"width": 1080, "height": 1920, "fps": 60},
                audio_cfg={"game_mix_volume": 0.35},
                render_cfg={"zoom_enabled": True},
                total_duration=8.0,
                has_bgm=True,
                sfx_events=sfx_events,
                timeline_markers=markers,
            )
            self.assertIn("eval=frame:flags=bicubic", fg)
            self.assertIn("cos(PI*min(clip(", fg)
            self.assertIn("drawbox=x=0:y=1258:w=1080:h=4", fg)
            self.assertIn("equalizer=f=3200", fg)
            self.assertIn("highpass=f=120", fg)


class TestMainPipelineAndCleanup(unittest.TestCase):
    def test_storage_hygiene_7_day_retention_safety(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_test_config(tmp)
            videos_dir = cfg["resolved_paths"]["raw_videos_dir"]
            history_path = cfg["resolved_paths"]["history_file"]

            old_processed = videos_dir / "old_processed.mkv"
            old_unprocessed = videos_dir / "old_unprocessed.mkv"
            recent_processed = videos_dir / "recent_processed.mkv"

            for f in (old_processed, old_unprocessed, recent_processed):
                f.write_bytes(b"STREAMDATA")

            pipeline_utils.record_processed_video(history_path, old_processed, "r1", 2, [])
            pipeline_utils.record_processed_video(history_path, recent_processed, "r2", 1, [])

            ten_days_ago = os.path.getmtime(old_processed) - (10 * 86400)
            os.utime(old_processed, (ten_days_ago, ten_days_ago))
            os.utime(old_unprocessed, (ten_days_ago, ten_days_ago))

            deleted = main_pipeline.enforce_storage_hygiene(videos_dir, history_path, cfg)
            self.assertEqual(deleted, [old_processed])
            self.assertFalse(old_processed.exists())
            self.assertTrue(old_unprocessed.exists())
            self.assertTrue(recent_processed.exists())

    def test_storage_hygiene_highlights_resolve_workspace_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_test_config(tmp)
            videos_dir = cfg["resolved_paths"]["raw_videos_dir"]
            history_path = cfg["resolved_paths"]["history_file"]
            out_dir = cfg["resolved_paths"]["output_shorts_dir"]
            resolve_dir = cfg["resolved_paths"]["resolve_imports_dir"]
            ws_dir = cfg["resolved_paths"]["workspace_dir"]

            old_hl = out_dir / "2026-12-01_clip_01.mp4"
            recent_hl = out_dir / "2026-12-18_clip_01.mp4"
            old_hl.write_bytes(b"OLDMP4")
            recent_hl.write_bytes(b"NEWMP4")

            old_res_dir = resolve_dir / "2026-12-01_clip_01"
            old_res_dir.mkdir(parents=True)
            old_res_file = old_res_dir / "clip.fcpxml"
            old_res_file.write_text("<fcpxml/>", encoding="utf-8")

            # Folder itself is old, but contains a recently edited file -> must be preserved!
            active_res_dir = resolve_dir / "2026-12-01_edited_recently"
            active_res_dir.mkdir(parents=True)
            recent_res_file = active_res_dir / "clip.fcpxml"
            recent_res_file.write_text("<fcpxml/>", encoding="utf-8")

            old_ws_dir = ws_dir / "20261201_020000"
            old_ws_dir.mkdir(parents=True)
            old_ws_file = old_ws_dir / "step1_output.json"
            old_ws_file.write_text("{}", encoding="utf-8")

            current_ws_dir = ws_dir / "20261201_active_run"
            current_ws_dir.mkdir(parents=True)
            current_ws_file = current_ws_dir / "step1_output.json"
            current_ws_file.write_text("{}", encoding="utf-8")

            # Protected metadata files must never be removed even if backdated
            protected_hist = ws_dir / "processed_history.json"
            protected_hist.write_text("{}", encoding="utf-8")

            ten_days_ago = time.time() - (10 * 86400)
            for p in (old_hl, old_res_file, old_res_dir, active_res_dir, old_ws_file, old_ws_dir, current_ws_file, current_ws_dir, protected_hist):
                os.utime(p, (ten_days_ago, ten_days_ago))

            # 1. Dry-run reports all 3 expired targets without deleting anything
            dry_hits = main_pipeline.enforce_storage_hygiene(
                videos_dir, history_path, cfg, dry_run_override=True, active_run_dir=current_ws_dir
            )
            self.assertEqual(set(dry_hits), {old_hl, old_res_dir, old_ws_dir})
            self.assertTrue(old_hl.exists())
            self.assertTrue(old_res_dir.exists())
            self.assertTrue(old_ws_dir.exists())

            # 2. cleanup_highlights=False preserves old_hl while cleaning expired Resolve & Workspace dirs
            cfg["cleanup"] = {
                "enabled": True,
                "retention_days": 7,
                "highlight_retention_days": 7,
                "resolve_retention_days": 7,
                "workspace_retention_days": 7,
                "cleanup_highlights": False,
                "cleanup_resolve_imports": True,
                "cleanup_workspace": True,
                "dry_run": False,
            }
            deleted_no_hl = main_pipeline.enforce_storage_hygiene(
                videos_dir, history_path, cfg, active_run_dir=current_ws_dir
            )
            self.assertEqual(set(deleted_no_hl), {old_res_dir, old_ws_dir})
            self.assertTrue(old_hl.exists())
            self.assertFalse(old_res_dir.exists())
            self.assertFalse(old_ws_dir.exists())
            self.assertTrue(active_res_dir.exists())
            self.assertTrue(current_ws_dir.exists())
            self.assertTrue(protected_hist.exists())

            # 3. Enabling cleanup_highlights deletes old_hl while keeping recent_hl
            cfg["cleanup"]["cleanup_highlights"] = True
            deleted_hl = main_pipeline.enforce_storage_hygiene(
                videos_dir, history_path, cfg, active_run_dir=current_ws_dir
            )
            self.assertEqual(deleted_hl, [old_hl])
            self.assertFalse(old_hl.exists())
            self.assertTrue(recent_hl.exists())

            # 4. Verify live config.yaml cleanup defaults
            live_cfg = pipeline_utils.load_config(PROJECT_ROOT / "config.yaml")
            self.assertEqual(live_cfg["cleanup"]["retention_days"], 7)
            self.assertEqual(live_cfg["cleanup"]["highlight_retention_days"], 7)
            self.assertEqual(live_cfg["cleanup"]["resolve_retention_days"], 7)
            self.assertEqual(live_cfg["cleanup"]["workspace_retention_days"], 7)
            self.assertTrue(live_cfg["cleanup"]["cleanup_highlights"])
            self.assertTrue(live_cfg["cleanup"]["cleanup_resolve_imports"])
            self.assertTrue(live_cfg["cleanup"]["cleanup_workspace"])
            self.assertFalse(live_cfg["cleanup"]["dry_run"])

    def test_telegram_html_escaping_and_crop_helper(self) -> None:
        html_msg = main_pipeline.build_telegram_report_html(
            {"filename": "live_<test>&1.mkv", "duration": 3661.0},
            [
                {
                    "clip_id": "clip_01",
                    "viral_score": 9.0,
                    "category": "intense_clutch",
                    "duration": 35.0,
                    "hook_options": ["1v5 คลัทช์สุดจัด <3"],
                    "caption_and_hashtags": "#Valorant & #Shorts",
                    "fcpxml_path": "/mnt/d/Streams/Resolve_Imports/2026_clip_01.fcpxml",
                }
            ],
        )
        self.assertIn("live_&lt;test&gt;&amp;1.mkv", html_msg)
        self.assertIn("D:/Streams/Resolve_Imports/2026_clip_01.fcpxml", html_msg)

        crop = compute_webcam_crop(1920, 1080, 480, 270, "bottom-right", 20, 30)
        self.assertEqual(crop, {"x": 1420, "y": 780, "w": 480, "h": 270})

    def test_thai_combining_mark_merging(self) -> None:
        tokens = [
            {"start": 0.0, "end": 0.4, "text": "ยิง"},
            {"start": 0.4, "end": 0.6, "text": "\u0e48"},  # combining tone mark mai ek
            {"start": 0.6, "end": 1.0, "text": "เลย"},
        ]
        merged = step3_resolve_exporter._merge_thai_combining_tokens(tokens)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["text"], "ยิง\u0e48")

    def test_obs_markers_chat_bursts_and_video_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_test_config(tmp)
            videos_dir = cfg["resolved_paths"]["raw_videos_dir"]
            history = {"processed_files": {}}

            old_vid = videos_dir / "old_stream.mkv"
            new_vid = videos_dir / "new_stream.mkv"
            old_vid.write_bytes(b"OLD")
            new_vid.write_bytes(b"NEW")

            thirty_hours_ago = os.path.getmtime(old_vid) - (30 * 3600)
            os.utime(old_vid, (thirty_hours_ago, thirty_hours_ago))

            selected = step1_audio_transcribe.find_latest_eligible_video(
                videos_dir=videos_dir, config=cfg, history=history, skip_lock_check=True
            )
            self.assertEqual(selected, new_vid)

            # Test OBS markers & chat bursts parsing
            new_vid.with_suffix(".txt").write_text("00:01:25.5 CLUTCH_KILL\n125 EPIC_FAIL\n", encoding="utf-8")
            chat_lines = [json.dumps({"offset_seconds": 85.0 + i * 0.2}) for i in range(12)]
            new_vid.with_suffix(".jsonl").write_text("\n".join(chat_lines), encoding="utf-8")

            markers = step1_audio_transcribe.load_obs_markers(new_vid)
            bursts = step1_audio_transcribe.load_chat_bursts(new_vid)
            self.assertEqual(len(markers), 2)
            self.assertAlmostEqual(markers[0]["time"], 85.5)
            self.assertEqual(len(bursts), 1)
            self.assertEqual(bursts[0]["messages"], 12)

    def test_end_to_end_run_pipeline_orchestration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_test_config(tmp)
            cfg_path = tmp / "config.json"
            # Serialize resolved paths into JSON config cleanly
            json_cfg = {
                **{k: v for k, v in cfg.items() if k != "resolved_paths"},
                "paths": {
                    **cfg["paths"],
                    "raw_videos_dir": str(cfg["resolved_paths"]["raw_videos_dir"]),
                    "workspace_dir": str(cfg["resolved_paths"]["workspace_dir"]),
                    "resolve_imports_dir": str(cfg["resolved_paths"]["resolve_imports_dir"]),
                    "output_shorts_dir": str(cfg["resolved_paths"]["output_shorts_dir"]),
                    "history_file": str(cfg["resolved_paths"]["history_file"]),
                    "log_dir": str(cfg["resolved_paths"]["log_dir"]),
                    "system_prompt_file": str(cfg["resolved_paths"]["system_prompt_file"]),
                },
            }
            cfg_path.write_text(json.dumps(json_cfg), encoding="utf-8")

            raw_vid = cfg["resolved_paths"]["raw_videos_dir"] / "tonight.mkv"
            raw_vid.write_bytes(b"RAWSTREAM")

            fake_step1 = {
                "run_id": "test_run",
                "media_info": {
                    "video_path": str(raw_vid),
                    "filename": raw_vid.name,
                    "duration": 120.0,
                    "width": 1920,
                    "height": 1080,
                    "fps": 60.0,
                    "audio_streams": [{"audio_order": 0, "channels": 2, "sample_rate": 48000}],
                    "is_multitrack": False,
                    "mic_audio_order": 0,
                    "game_audio_order": None,
                },
                "transcript_segments": [
                    {
                        "start": 10.0,
                        "end": 42.0,
                        "text": "แตกหนึ่ง ชุบหน่อย",
                        "words": [
                            {"start": 10.0, "end": 11.0, "word": "แตกหนึ่ง"},
                            {"start": 11.2, "end": 12.5, "word": "ชุบหน่อย"},
                        ],
                    }
                ],
                "spikes": [{"time": 11.0, "prominence": 15.0}],
                "candidates": [],
            }
            fake_step2 = {
                "run_id": "test_run",
                "media_info": fake_step1["media_info"],
                "selected_clips": [
                    {
                        "clip_id": "clip_01",
                        "viral_score": 8.8,
                        "category": "intense_clutch",
                        "start_time": 10.0,
                        "end_time": 42.0,
                        "teaser_segment": {"start": 10.0, "end": 12.0},
                        "hook_options": ["คลัทช์โคตรโหด!"],
                        "caption_and_hashtags": "#Shorts #ThaiStreamer",
                        "edit_markers": [{"timestamp": 11.2, "type": "ZOOM_IN_120", "note": "reaction"}],
                        "corrected_segments": [{"start": 10.0, "end": 12.5, "text": "แตกหนึ่ง ชุบหน่อย"}],
                    }
                ],
            }

            def fake_render(cmd, **kwargs):
                Path(cmd[-1]).write_bytes(b"FAKE_MP4")
                return mock.Mock(returncode=0)

            fake_requests = types.SimpleNamespace(
                post=mock.Mock(return_value=mock.Mock(raise_for_status=mock.Mock()))
            )

            try:
                with mock.patch("main_pipeline.run_step1", return_value=fake_step1):
                    with mock.patch("main_pipeline.run_step2", return_value=fake_step2):
                        with mock.patch(
                            "main_pipeline.verify_and_proofread_subtitles",
                            side_effect=lambda **kw: kw["clips"],
                        ) as verify_mock:
                            with mock.patch("step4_preview_render.run_command", side_effect=fake_render):
                                with mock.patch.dict(sys.modules, {"requests": fake_requests}):
                                    exit_code = main_pipeline.run_pipeline(
                                        config_path=cfg_path,
                                        skip_lock_check=True,
                                    )
            finally:
                mp_logger = logging.getLogger("main_pipeline")
                for handler in list(mp_logger.handlers):
                    handler.close()
                    mp_logger.removeHandler(handler)

            self.assertEqual(exit_code, 0)
            verify_mock.assert_called_once()
            history = pipeline_utils.load_history(cfg["resolved_paths"]["history_file"])
            self.assertTrue(pipeline_utils.is_video_processed(history, raw_vid))
            # Verify Telegram sendMessage + sendVideo were both called with explicit 9:16 dimensions
            urls = [call.args[0] for call in fake_requests.post.call_args_list]
            self.assertTrue(any(u.endswith("/sendMessage") for u in urls))
            video_calls = [c for c in fake_requests.post.call_args_list if c.args[0].endswith("/sendVideo")]
            self.assertEqual(len(video_calls), 1)
            self.assertEqual(video_calls[0].kwargs["data"]["width"], 1080)
            self.assertEqual(video_calls[0].kwargs["data"]["height"], 1920)

    def test_split_segments_on_word_gaps_and_bgm_selector(self) -> None:
        raw_segs = [
            {
                "start": 10.0,
                "end": 18.0,
                "text": "โบร โหดจัด",
                "words": [
                    {"start": 10.0, "end": 10.3, "word": "โบร"},
                    {"start": 14.5, "end": 15.2, "word": " โหดจัด"},
                ],
            }
        ]
        split = step1_audio_transcribe.split_segments_on_word_gaps(raw_segs, max_gap_seconds=0.40)
        self.assertEqual(len(split), 2)
        self.assertEqual(split[0]["text"], "โบร")
        self.assertAlmostEqual(split[0]["end"], 10.3)
        self.assertEqual(split[1]["text"], "โหดจัด")
        self.assertAlmostEqual(split[1]["start"], 14.5)
        self.assertIn("avg_prob", split[0])
        self.assertIn("low_confidence", split[0])

        # Repetitive filler collapse + stray 'ะ' artifact filtering
        self.assertEqual(step1_audio_transcribe._sanitize_segment_text("ฮะ ฮะ ฮะ ฮะ ฮะ ฮะ"), "ฮะ ฮะ ฮะ")
        self.assertTrue(step1_audio_transcribe._is_artifact_only_text("ะ"))

        # Constrained th/en language gate
        fake_en_model = types.SimpleNamespace(
            detect_language=lambda audio: ("en", 0.92, [("en", 0.92), ("th", 0.03), ("fr", 0.02)])
        )
        fake_mixed_model = types.SimpleNamespace(
            detect_language=lambda audio: ("en", 0.55, [("en", 0.55), ("th", 0.30)])
        )
        self.assertEqual(step1_audio_transcribe._choose_chunk_language(fake_en_model, None, 1.2, "th"), "en")
        self.assertEqual(step1_audio_transcribe._choose_chunk_language(fake_mixed_model, None, 1.2, "th"), "th")

        # Merge refined clip segments without dropping non-clip segments
        base = [
            {"start": 2.0, "end": 5.0, "text": "intro"},
            {"start": 10.0, "end": 15.0, "text": "old clip line"},
            {"start": 50.0, "end": 55.0, "text": "later"},
        ]
        refined = [{"start": 10.2, "end": 14.8, "text": "refined clip line"}]
        merged = step1_audio_transcribe.merge_refined_clip_segments(
            base, refined, [{"start_time": 10.0, "end_time": 20.0}]
        )
        self.assertEqual([m["text"] for m in merged], ["intro", "refined clip line", "later"])

        with tempfile.TemporaryDirectory() as td:
            bgm_root = Path(td)
            (bgm_root / "funny").mkdir()
            (bgm_root / "clutch").mkdir()
            f_track = bgm_root / "funny" / "Monkeys.mp3"
            c_track = bgm_root / "clutch" / "Mountain.mp3"
            f_track.write_bytes(b"MP3")
            c_track.write_bytes(b"MP3")
            self.assertEqual(step4_preview_render.select_bgm_track(bgm_root, "funny_fail", "clip_01"), f_track)
            self.assertEqual(step4_preview_render.select_bgm_track(bgm_root, "intense_clutch", "clip_01"), c_track)


class TestV4SelfImprovingUpgrades(unittest.TestCase):
    def test_layout_detector_non_overlapping_and_camera_off_fallback(self) -> None:
        # Top-left webcam -> gameplay shifts right cleanly while keeping crosshair (960) inside
        gp_left = layout_detector.compute_non_overlapping_gameplay_crop(
            {"x": 80, "y": 120, "w": 450, "h": 252}, src_w=1920, src_h=1080
        )
        self.assertGreaterEqual(gp_left["x"], 538)
        self.assertLessEqual(gp_left["x"], 658)
        self.assertLess(gp_left["x"], 960)
        self.assertGreater(gp_left["x"] + gp_left["w"], 960)

        # Bottom-right webcam -> gameplay shifts left before webcam
        gp_right = layout_detector.compute_non_overlapping_gameplay_crop(
            {"x": 1350, "y": 760, "w": 560, "h": 315}, src_w=1920, src_h=1080
        )
        self.assertLessEqual(gp_right["x"], 262)

        # Solid black frames without faces -> graceful fallback to gameplay_only
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            blank = np.zeros((360, 640, 3), dtype=np.uint8)
            frame_paths = []
            for i in range(4):
                p = tmp / f"blank_{i}.jpg"
                cv2.imwrite(str(p), blank)
                frame_paths.append(p)
            layout = layout_detector.detect_obs_layout_from_frames(
                frame_paths, src_w=1920, src_h=1080, base_obs_layout={"mode": "auto"}
            )
            self.assertEqual(layout["mode"], "gameplay_only")

    def test_gibberish_filter_and_noise_floored_spikes(self) -> None:
        self.assertTrue(step1_audio_transcribe._is_gibberish_transcript("ฌ ฏ ภ ษ ฤ ฏ ฮ"))
        self.assertFalse(step1_audio_transcribe._is_gibberish_transcript("เฮ้ย กูแคมป์มิดไว้เพื่อน!"))
        self.assertTrue(
            step1_audio_transcribe._should_isolate_vocals({"vocal_isolation": "auto"}, {"game_audio_order": None})
        )
        self.assertFalse(
            step1_audio_transcribe._should_isolate_vocals(
                {"vocal_isolation": "auto"}, {"mic_audio_order": 1, "game_audio_order": 2}
            )
        )

        # Silent frames before a burst must NOT inflate prominence to +120 dB
        import wave
        import numpy as np  # type: ignore

        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "gap_spike.wav"
            sr = 16000
            rng = np.random.default_rng(7)
            samples = (0.004 * rng.standard_normal(sr * 10)).astype(np.float32)
            samples[0 : 2 * sr] = 0.0  # pure digital silence before burst
            t_arr = np.arange(sr // 2) / float(sr)
            # Moderate speech-band sine wave (1kHz) burst at 4.0..4.5s
            samples[4 * sr : 4 * sr + (sr // 2)] = 0.25 * np.sin(2.0 * np.pi * 1000.0 * t_arr)
            pcm = (samples * 32767.0).astype(np.int16)
            with wave.open(str(wav_p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())

            res = step1_audio_transcribe.detect_audio_spikes(wav_p, window_seconds=0.5, prominence_db=8.0)
            self.assertGreaterEqual(len(res["spikes"]), 1)
            self.assertLessEqual(res["spikes"][0]["prominence"], 45.0)
            self.assertGreater(res["spikes"][0]["speech_band_ratio"], 0.7)

        # Candidate selector discards empty / gibberish-only windows
        segs = [
            {"start": 5.0, "end": 7.0, "text": "ฌ ฏ ภ ษ ฤ ฏ ฮ"},
            {"start": 60.0, "end": 65.0, "text": "โคตรตึง 1v4 ช็อตนี้ได้จัดเลยเพื่อน"},
        ]
        cands = step1_audio_transcribe.build_candidate_windows(
            segs,
            {"baseline_db": -35.0, "window_seconds": 0.5, "db_series": [], "spikes": [{"time": 6.0, "prominence": 15.0}]},
            video_duration=90.0,
            min_candidates=1,
            max_candidates=5,
        )
        self.assertTrue(all("ฌ" not in c["transcript_text"] for c in cands))
        self.assertTrue(any("1v4" in c["transcript_text"] for c in cands))

    def test_scene_type_menu_cap_and_contact_sheet(self) -> None:
        menu_clip = step2_llm_curator._normalize_clip(
            {
                "clip_id": "clip_01",
                "viral_score": 9.1,
                "category": "chat_banter",
                "scene_type": "agent_select_or_menu",
                "start_time": 10.0,
                "end_time": 40.0,
                "hook_options": ["ทดสอบ"],
            },
            idx=1,
            video_duration=100.0,
            transcript_segments=[],
            spikes=[],
        )
        self.assertIsNotNone(menu_clip)
        self.assertLessEqual(menu_clip["viral_score"], 4.6)

        import cv2  # type: ignore
        import numpy as np  # type: ignore

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kfs = []
            for i in range(6):
                kp = tmp / f"kf_{i}.jpg"
                cv2.imwrite(str(kp), np.full((180, 320, 3), 40 + i * 25, dtype=np.uint8))
                kfs.append({"percentage": i * 0.2, "timestamp": 10.0 + i * 4.0, "path": str(kp)})
            sheet = step2_llm_curator.build_contact_sheet_image(kfs, tmp / "sheet.jpg")
            self.assertIsNotNone(sheet)
            self.assertTrue(sheet.exists())

    def test_feedback_memory_sync_and_learning_context(self) -> None:
        markup = json.loads(feedback_memory.build_clip_feedback_markup("20261217_023003", "clip_01"))
        for row in markup["inline_keyboard"]:
            for btn in row:
                self.assertLessEqual(len(btn["callback_data"].encode("utf-8")), 64)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            feedback_memory.record_delivered_clip(
                root / "delivered_clips.jsonl",
                run_id="20261217_023003",
                clip={
                    "clip_id": "clip_01",
                    "category": "intense_clutch",
                    "scene_type": "clutch_or_kill",
                    "viral_score": 8.9,
                    "hook_options": ["1v4 โคตรเดือด"],
                    "duration": 32.0,
                },
                telegram_message_id=777,
            )
            fake_updates = {
                "ok": True,
                "result": [
                    {
                        "update_id": 501,
                        "callback_query": {
                            "id": "cb_1",
                            "message": {"message_id": 777, "chat": {"id": "12345"}},
                            "data": "fb:like:20261217_023003:clip_01",
                        },
                    },
                    {
                        "update_id": 502,
                        "message": {
                            "message_id": 778,
                            "chat": {"id": "12345"},
                            "reply_to_message": {"message_id": 777},
                            "text": "แก้คำ: แคมป์มิด (camp mid), ฟลอว์เลส",
                        },
                    },
                ],
            }
            fake_req = types.SimpleNamespace(
                get=mock.Mock(return_value=mock.Mock(raise_for_status=mock.Mock(), json=lambda: fake_updates)),
                post=mock.Mock(return_value=mock.Mock(raise_for_status=mock.Mock())),
            )
            with mock.patch.dict(sys.modules, {"requests": fake_req}):
                stats = feedback_memory.sync_telegram_feedback(
                    {"enabled": True, "bot_token": "tok", "chat_id": "12345"},
                    data_root=root,
                )
            self.assertEqual(stats["synced"], 2)
            self.assertEqual(stats["glossary_added"], 2)
            self.assertIn("แคมป์มิด (camp mid)", feedback_memory.load_personal_glossary(root))

            # Add one more 'like' to trigger category bias computation
            feedback_memory._append_jsonl(
                root / "feedback_memory.jsonl",
                {"category": "intense_clutch", "verdict": "like", "hook": "ช็อตสอง", "scene_type": "clutch_or_kill"},
            )
            ctx = feedback_memory.build_feedback_prompt_context(root)
            self.assertIn("1v4 โคตรเดือด", ctx)
            self.assertIn("intense_clutch", ctx)

    def test_rms_normalization_outro_filter_and_coverage_merge_safety(self) -> None:
        import numpy as np  # type: ignore

        sr = 16000
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
        # Quiet -42 dBFS speech tone plus a brief 0.15 transient (soft-limited below 0.95)
        quiet = 0.011 * np.sin(2.0 * np.pi * 440.0 * t)
        quiet[sr // 2 : sr // 2 + 20] = 0.15
        norm = step1_audio_transcribe._normalize_speech_rms(
            quiet, sample_rate=sr, target_rms_db=-18.0, peak_ceiling=0.95
        )
        rms_db = 20.0 * float(np.log10(np.sqrt(np.mean(norm**2))))
        self.assertGreater(rms_db, -20.5)
        self.assertLessEqual(float(np.max(np.abs(norm))), 0.951)

        # Thai fine-tuned model detection & outro/burst hallucination filter
        self.assertTrue(
            step1_audio_transcribe._is_thai_finetuned_model("Vinxscribe/biodatlab-whisper-th-large-v3-faster")
        )
        self.assertTrue(step1_audio_transcribe._is_thai_finetuned_model("plan12345/pathumma-whisper-ct2"))
        self.assertFalse(step1_audio_transcribe._is_thai_finetuned_model("large-v3"))

        self.assertTrue(step1_audio_transcribe._is_short_chunk_hallucination("สวัสดีครับ ขอบคุณที่รับชมคลิปนี้", 0.5))
        self.assertTrue(step1_audio_transcribe._is_short_chunk_hallucination("สินค้า เป็น ยี่สิบ เจ็ด กล่อง", 0.6))
        self.assertTrue(step1_audio_transcribe._is_short_chunk_hallucination("กขคงจฉชซญฎฏฐฑฒณดตถทธน", 0.4))
        self.assertFalse(step1_audio_transcribe._is_short_chunk_hallucination("20 โรบัค ให้ผมที", 1.3))

        # Coverage & confidence safety in merge_refined_clip_segments
        base_segs = [
            {"start": 10.0, "end": 12.0, "text": "a1", "avg_prob": 0.70},
            {"start": 12.5, "end": 14.5, "text": "a2", "avg_prob": 0.72},
            {"start": 15.0, "end": 17.0, "text": "a3", "avg_prob": 0.68},
            {"start": 17.5, "end": 19.5, "text": "a4", "avg_prob": 0.75},
            {"start": 30.0, "end": 32.0, "text": "b1", "avg_prob": 0.65},
            {"start": 32.5, "end": 34.5, "text": "b2", "avg_prob": 0.66},
            {"start": 35.0, "end": 37.0, "text": "b3", "avg_prob": 0.67},
            {"start": 50.0, "end": 52.0, "text": "c1", "avg_prob": 0.60},
            {"start": 52.5, "end": 54.5, "text": "c2", "avg_prob": 0.62},
            {"start": 55.0, "end": 57.0, "text": "c3", "avg_prob": 0.64},
        ]
        clips = [
            {"start_time": 10.0, "end_time": 20.0},
            {"start_time": 30.0, "end_time": 38.0},
            {"start_time": 50.0, "end_time": 58.0},
        ]
        refined = [
            # Clip 1: <3 lines -> rejected vs 4 Stage 1 lines
            {"start": 10.2, "end": 11.5, "text": "nice", "avg_prob": 0.05},
            # Clip 2: >=3 lines but avg_prob < 0.25 -> rejected vs 0.66 Stage 1 lines
            {"start": 30.2, "end": 31.5, "text": "x1", "avg_prob": 0.10},
            {"start": 32.6, "end": 34.0, "text": "x2", "avg_prob": 0.12},
            {"start": 35.1, "end": 36.5, "text": "x3", "avg_prob": 0.15},
            # Clip 3: >=3 lines & healthy confidence -> accepted
            {"start": 50.1, "end": 51.9, "text": "new_c1", "avg_prob": 0.80},
            {"start": 52.6, "end": 54.4, "text": "new_c2", "avg_prob": 0.82},
            {"start": 55.1, "end": 56.9, "text": "new_c3", "avg_prob": 0.85},
        ]
        merged = step1_audio_transcribe.merge_refined_clip_segments(base_segs, refined, clips)
        texts = [m["text"] for m in merged]
        self.assertEqual(texts, ["a1", "a2", "a3", "a4", "b1", "b2", "b3", "new_c1", "new_c2", "new_c3"])

    def test_deepseek_env_loading_pass3_and_noise_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / ".env").write_text(
                "DEEPSEEK_API_KEY=ds-test-key\nDEEPSEEK_MODEL=deepseek-chat\n",
                encoding="utf-8",
            )
            cfg_file = tmp / "config.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "paths": {"workspace_dir": "./ws"},
                        "deepseek": {"enabled": True, "use_for_pass3": True, "api_key": ""},
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("DEEPSEEK_API_KEY", None)
                os.environ.pop("DEEPSEEK_MODEL", None)
                loaded = pipeline_utils.load_config(cfg_file)
                self.assertEqual(loaded["deepseek"]["api_key"], "ds-test-key")
                self.assertEqual(loaded["deepseek"]["model"], "deepseek-chat")

            # DeepSeekTextClient strips vision parts and uses Bearer auth + json_object
            ds_calls: list[dict] = []

            def fake_ds_post(url, json=None, headers=None, timeout=None):
                ds_calls.append({"url": url, "json": json, "headers": headers})
                return mock.Mock(
                    raise_for_status=mock.Mock(),
                    json=lambda: {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"repairs": [{"id": 0, "text": "ok"}]}',
                                }
                            }
                        ]
                    },
                )

            with mock.patch.dict(sys.modules, {"requests": types.SimpleNamespace(post=fake_ds_post)}):
                ds_client = step2_llm_curator.DeepSeekTextClient(api_key="ds-test-key")
                out = ds_client.chat_json(
                    "sys",
                    [
                        {"type": "text", "text": "hello"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}},
                    ],
                )
                self.assertEqual(out["repairs"][0]["text"], "ok")
                self.assertIsNone(ds_client.unload_model())
                self.assertTrue(ds_calls[0]["url"].endswith("/chat/completions"))
                self.assertEqual(ds_calls[0]["headers"]["Authorization"], "Bearer ds-test-key")
                self.assertEqual(ds_calls[0]["json"]["messages"][1]["content"], "hello")
                self.assertEqual(ds_calls[0]["json"]["thinking"], {"type": "disabled"})

                ds_client_think = step2_llm_curator.DeepSeekTextClient(
                    api_key="ds-test-key", disable_thinking=False
                )
                ds_client_think.chat_json("sys", "hello")
                self.assertNotIn("thinking", ds_calls[1]["json"])

            # Pass 3 via DeepSeek: converts Thai-phonetic loanwords & blocks NOISE_GUARD guesses
            cfg = _make_test_config(tmp)
            cfg["deepseek"] = {
                "enabled": True,
                "use_for_pass3": True,
                "base_url": "https://api.deepseek.com/v1",
                "model": "deepseek-chat",
                "api_key": "ds-live",
                "timeout_seconds": 30,
            }
            t_segs = [
                {
                    "start": 10.0,
                    "end": 12.0,
                    "text": "nice",
                    "avg_prob": 0.04,
                    "min_prob": 0.02,
                    "low_confidence": True,
                    "words": [{"start": 10.0, "end": 12.0, "word": "nice", "probability": 0.04}],
                },
                {
                    "start": 12.5,
                    "end": 15.0,
                    "text": "เติม20โรบัคในแวลอแรนต์",
                    "avg_prob": 0.82,
                    "min_prob": 0.78,
                    "low_confidence": False,
                    "words": [],
                },
            ]
            clips_ds = [
                {
                    "clip_id": "clip_01",
                    "start_time": 10.0,
                    "end_time": 15.0,
                    "hook_options": ["เมื่อเติมเกม"],
                    "corrected_segments": [
                        {"start": 10.0, "end": 12.0, "text": "nice"},
                        {"start": 12.5, "end": 15.0, "text": "เติม 20 โรบัค ใน แวลอแรนต์"},
                    ],
                }
            ]

            ds_responses = [
                {
                    "repairs": [
                        {"id": 0, "text": "ไอ้สัสมั่วแล้ว"},
                        {"id": 1, "text": "เติม 20 Robux ใน Valorant"},
                    ],
                    "hook_options": ["เติม 20 Robux เฉย 😂"],
                },
                {
                    "verified_lines": [
                        {"id": 0, "text": "ไอ้สัส"},
                        {"id": 1, "text": "เติม 20 Robux ใน Valorant"},
                    ],
                    "hook_options": ["เติม 20 Robux เฉย 😂"],
                },
            ]
            with mock.patch.object(step2_llm_curator.DeepSeekTextClient, "chat_json", side_effect=ds_responses):
                with mock.patch("step2_llm_curator.release_cuda_memory") as release_mock:
                    res_ds = step2_llm_curator.verify_and_proofread_subtitles(cfg, clips_ds, t_segs)

            self.assertEqual(res_ds[0]["subtitle_verification"]["provider"], "deepseek")
            self.assertEqual(res_ds[0]["corrected_segments"][0]["text"], "nice")
            self.assertEqual(res_ds[0]["corrected_segments"][1]["text"], "เติม 20 Robux ใน Valorant")
            release_mock.assert_not_called()

            # Fallback to local Ollama when DeepSeek fails
            clips_fb = [
                {
                    "clip_id": "clip_01",
                    "start_time": 10.0,
                    "end_time": 15.0,
                    "hook_options": ["เติมเกม"],
                    "corrected_segments": [{"start": 12.5, "end": 15.0, "text": "เติม 20 โรบัค"}],
                }
            ]
            ollama_resps = [
                {"repairs": [{"id": 0, "text": "เติม 20 Robux"}], "hook_options": ["เติม 20 Robux เฉย"]},
                {"verified_lines": [{"id": 0, "text": "เติม 20 Robux"}], "hook_options": ["เติม 20 Robux เฉย"]},
            ]
            with mock.patch.object(
                step2_llm_curator.DeepSeekTextClient,
                "chat_json",
                side_effect=RuntimeError("503 Service Unavailable"),
            ):
                with mock.patch.object(
                    step2_llm_curator.OllamaClient, "chat_json", side_effect=ollama_resps
                ):
                    with mock.patch.object(step2_llm_curator.OllamaClient, "unload_model") as unload_mock:
                        with mock.patch("step2_llm_curator.release_cuda_memory") as release_mock:
                            res_fb = step2_llm_curator.verify_and_proofread_subtitles(
                                cfg, clips_fb, [t_segs[1]]
                            )

            self.assertEqual(res_fb[0]["subtitle_verification"]["provider"], "ollama")
            self.assertEqual(res_fb[0]["corrected_segments"][0]["text"], "เติม 20 Robux")
            unload_mock.assert_called_once()
            release_mock.assert_called_once()

    def test_run_step2_deepseek_pass1_and_ollama_vision_pass2_with_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_test_config(tmp)
            cfg["deepseek"] = {
                "enabled": True,
                "use_for_pass1": True,
                "use_for_pass3": True,
                "disable_thinking": True,
                "base_url": "https://api.deepseek.com/v1",
                "model": "deepseek-chat",
                "api_key": "ds-live",
                "timeout_seconds": 30,
            }
            run_dir = cfg["resolved_paths"]["workspace_dir"] / "run_ds_p1"
            run_dir.mkdir(parents=True, exist_ok=True)

            step1_data = {
                "run_id": "run_ds_p1",
                "media_info": {"video_path": str(tmp / "Videos" / "stream.mkv"), "duration": 120.0},
                "transcript_segments": [{"start": 10.0, "end": 40.0, "text": "แตกหนึ่ง สวยพี่", "words": []}],
                "spikes": [{"time": 35.0, "prominence": 15.0}],
                "candidates": [
                    {
                        "candidate_id": "cand_01",
                        "start": 10.0,
                        "end": 42.0,
                        "duration": 32.0,
                        "peak_db": -12.0,
                        "relative_db": 20.0,
                        "spike_score": 24.0,
                        "obs_markers": [],
                        "chat_bursts": [],
                        "segments": [{"start": 10.0, "end": 40.0, "text": "แตกหนึ่ง สวยพี่"}],
                    }
                ],
            }
            pass1_resp = {
                "selected_clips": [
                    {
                        "clip_id": "clip_01",
                        "viral_score": 8.4,
                        "category": "intense_clutch",
                        "scene_type": "clutch_or_kill",
                        "start_time": 10.0,
                        "end_time": 40.0,
                        "teaser_segment": {"start": 34.0, "end": 35.8},
                        "hook_options": ["แตกหนึ่งสวยจัด!"],
                        "caption_and_hashtags": "คลัทช์ #Valorant",
                        "edit_markers": [],
                        "corrected_segments": [{"start": 10.0, "end": 40.0, "text": "แตกหนึ่ง สวยพี่"}],
                    }
                ]
            }
            pass2_resp = {
                "selected_clips": [{**pass1_resp["selected_clips"][0], "viral_score": 9.1}]
            }

            def fake_ffmpeg(cmd, **kwargs):
                Path(cmd[-1]).write_bytes(b"FAKEJPEG")
                return mock.Mock(returncode=0)

            # Case 1: DeepSeek handles Pass 1, Ollama handles Pass 2 vision + unload
            with mock.patch("step2_llm_curator.run_command", side_effect=fake_ffmpeg):
                with mock.patch.object(
                    step2_llm_curator.DeepSeekTextClient, "chat_json", return_value=pass1_resp
                ) as ds_p1_mock:
                    with mock.patch.object(
                        step2_llm_curator.OllamaClient, "chat_json", return_value=pass2_resp
                    ) as ol_p2_mock:
                        with mock.patch.object(step2_llm_curator.OllamaClient, "unload_model") as unload_mock:
                            with mock.patch("step2_llm_curator.release_cuda_memory") as release_mock:
                                res = step2_llm_curator.run_step2(cfg, step1_data, run_dir)

            self.assertEqual(res["pass1_provider"], "deepseek")
            self.assertEqual(res["selected_clips"][0]["viral_score"], 9.1)
            ds_p1_mock.assert_called_once()
            ol_p2_mock.assert_called_once()
            p2_imgs = [
                p for p in ol_p2_mock.call_args.kwargs["user_content"] if p.get("type") == "image_url"
            ]
            self.assertGreaterEqual(len(p2_imgs), 4)
            unload_mock.assert_called_once()
            release_mock.assert_called_once()
            persisted = json.loads((run_dir / "step2_output.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["pass1_provider"], "deepseek")

            # Case 2: DeepSeek Pass 1 fails -> falls back to Ollama for both Pass 1 and Pass 2
            with mock.patch("step2_llm_curator.run_command", side_effect=fake_ffmpeg):
                with mock.patch.object(
                    step2_llm_curator.DeepSeekTextClient,
                    "chat_json",
                    side_effect=RuntimeError("DeepSeek timeout"),
                ):
                    with mock.patch.object(
                        step2_llm_curator.OllamaClient,
                        "chat_json",
                        side_effect=[pass1_resp, pass2_resp],
                    ) as ol_both_mock:
                        with mock.patch.object(step2_llm_curator.OllamaClient, "unload_model") as unload_mock:
                            with mock.patch("step2_llm_curator.release_cuda_memory") as release_mock:
                                res_fb = step2_llm_curator.run_step2(cfg, step1_data, run_dir)

            self.assertEqual(res_fb["pass1_provider"], "ollama")
            self.assertEqual(ol_both_mock.call_count, 2)
            unload_mock.assert_called_once()
            release_mock.assert_called_once()

    def test_stage1_vad_demucs_dual_asr_alignment_and_fusion(self) -> None:
        import numpy as np  # type: ignore

        # 1. VAD batch merging & single-mix gating
        self.assertTrue(
            step1_audio_transcribe._should_isolate_stage1_vocals(
                {"stage1_vocal_isolation": "auto"}, {"mic_audio_order": 1, "game_audio_order": None}
            )
        )
        self.assertFalse(
            step1_audio_transcribe._should_isolate_stage1_vocals(
                {"stage1_vocal_isolation": "auto"}, {"mic_audio_order": 1, "game_audio_order": 2}
            )
        )
        batches = step1_audio_transcribe._merge_vad_batches(
            [{"start": 0, "end": 16000}, {"start": 24000, "end": 48000}, {"start": 200000, "end": 220000}],
            max_gap_samples=24000,
            max_batch_samples=160000,
        )
        self.assertEqual(batches, [(0, 48000), (200000, 220000)])

        # 2. isolate_vocals_demucs_vad with mocked Demucs & Silero VAD
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            wav_p = tmp / "mic.wav"
            sr = 16000
            samples = (0.02 * np.sin(2 * np.pi * 300 * np.linspace(0, 2.0, sr * 2, endpoint=False)) * 32767.0).astype(
                np.int16
            )
            import wave

            with wave.open(str(wav_p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(samples.tobytes())

            import torch  # type: ignore

            class FakeSep:
                samplerate = 16000

                def separate_tensor(self, stereo):
                    return None, {"vocals": stereo * 0.8}

            fake_demucs_mod = types.SimpleNamespace(api=types.SimpleNamespace(Separator=lambda **kw: FakeSep()))
            fake_vad_mod = types.SimpleNamespace(
                VadOptions=lambda **kw: kw,
                get_speech_timestamps=lambda audio, opts, sampling_rate=16000: [{"start": 1600, "end": 24000}],
            )
            with mock.patch.dict(sys.modules, {"demucs": fake_demucs_mod, "demucs.api": fake_demucs_mod.api, "faster_whisper.vad": fake_vad_mod}):
                with mock.patch("step1_audio_transcribe.release_cuda_memory") as rel_mock:
                    out_audio, stats = step1_audio_transcribe.isolate_vocals_demucs_vad(wav_p, sample_rate=sr)

            self.assertIsNotNone(out_audio)
            self.assertEqual(len(out_audio), sr * 2)
            self.assertEqual(stats["batches"], 1)
            self.assertEqual(float(np.max(np.abs(out_audio[:1600]))), 0.0)
            self.assertGreater(float(np.max(np.abs(out_audio[1600:24000]))), 0.05)
            rel_mock.assert_called_once()
            _ = torch

        # 3. Dual-ASR secondary alignment metadata + Pass 3a fusion + NOISE_GUARD
        primary = [
            {"start": 10.0, "end": 12.0, "text": "3 ลิงก์", "avg_prob": 0.72, "words": []},
            {"start": 12.5, "end": 15.0, "text": "ไอเจ็ตมันสมองผิดตัวเอง", "avg_prob": 0.65, "words": []},
            {"start": 15.5, "end": 17.0, "text": "uh", "avg_prob": 0.08, "words": []},
        ]
        secondary = [
            {"start": 10.1, "end": 11.9, "text": "3 left", "avg_prob": 0.88},
            {"start": 12.4, "end": 14.9, "text": "ไอ้เจ๊ มันสมบูรณ์ปิดตัวเอง", "avg_prob": 0.79},
            {"start": 15.6, "end": 16.9, "text": "hmm", "avg_prob": 0.11},
        ]
        attached = step1_audio_transcribe.attach_secondary_asr_metadata(primary, secondary)
        self.assertEqual(attached[0]["secondary_text"], "3 left")
        self.assertAlmostEqual(attached[0]["secondary_avg_prob"], 0.88)

        with tempfile.TemporaryDirectory() as td:
            cfg = _make_test_config(Path(td))
            cfg["deepseek"] = {"enabled": True, "use_for_pass3": True, "api_key": "ds-test", "disable_thinking": True}
            clips = [
                {
                    "clip_id": "clip_01",
                    "start_time": 10.0,
                    "end_time": 17.0,
                    "hook_options": ["ช็อตนี้ฮาจัด"],
                    "corrected_segments": [],
                }
            ]
            seen_prompts: list[str] = []

            def fake_ds_chat(self_client, system_prompt, user_content, temperature=None):
                seen_prompts.append(system_prompt + "\n" + str(user_content))
                if len(seen_prompts) == 1:
                    return {
                        "repairs": [
                            {"id": 0, "text": "3 left"},
                            {"id": 1, "text": "ไอ้ Jett มันสโมคปิดตัวเอง"},
                            {"id": 2, "text": "ประโยคมั่วที่แต่งขึ้นมาเองยาวมาก"},
                        ],
                        "hook_options": ["ไอ้ Jett สโมคปิดตัวเอง 😂"],
                    }
                return {
                    "verified_lines": [
                        {"id": 0, "text": "3 left"},
                        {"id": 1, "text": "ไอ้ Jett มันสโมคปิดตัวเอง"},
                        {"id": 2, "text": "ประโยคมั่วที่แต่งขึ้นมาเอง"},
                    ],
                    "hook_options": ["ไอ้ Jett สโมคปิดตัวเอง 😂"],
                }

            with mock.patch.object(step2_llm_curator.DeepSeekTextClient, "chat_json", new=fake_ds_chat):
                verified = step2_llm_curator.verify_and_proofread_subtitles(cfg, clips, attached)

            self.assertIn("primary_th=", seen_prompts[0])
            self.assertIn("secondary_bi=", seen_prompts[0])
            self.assertIn("Dual-ASR Fusion", seen_prompts[0])
            self.assertEqual(verified[0]["corrected_segments"][0]["text"], "3 left")
            self.assertEqual(verified[0]["corrected_segments"][1]["text"], "ไอ้ Jett มันสโมคปิดตัวเอง")
            # Both primary (0.08) and secondary (0.11) < 0.20 -> NOISE_GUARD blocks fabricated Thai line
            self.assertEqual(verified[0]["corrected_segments"][2]["text"], "uh")

    def test_quote_miner_manual_markers_force_include_and_cli_markers_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_test_config(tmp)
            cfg["deepseek"] = {"enabled": True, "use_for_quote_mining": True, "api_key": "ds-key"}
            cfg["quote_mining"] = {"enabled": True, "max_quote_candidates": 2, "batch_window_seconds": 900.0}
            run_dir = cfg["resolved_paths"]["workspace_dir"] / "run_qm"
            run_dir.mkdir(parents=True, exist_ok=True)

            # 1. Manual range + point marker parsing (00:14:25-00:15:02 and 00:22:10)
            vid_path = cfg["resolved_paths"]["raw_videos_dir"] / "stream_m.mkv"
            vid_path.write_bytes(b"VID")
            marker_file = tmp / "my_markers.txt"
            marker_file.write_text(
                "00:14:25-00:15:02 Boss fight clutch\n00:22:10 Funny reaction\n",
                encoding="utf-8",
            )
            markers = step1_audio_transcribe.load_obs_markers(vid_path, explicit_markers_path=marker_file)
            self.assertEqual(len(markers), 2)
            self.assertEqual(markers[0]["kind"], "range")
            self.assertAlmostEqual(markers[0]["start"], 865.0)
            self.assertAlmostEqual(markers[0]["end"], 902.0)
            self.assertTrue(markers[0]["force_include"])
            self.assertEqual(markers[1]["kind"], "point")
            self.assertAlmostEqual(markers[1]["time"], 1330.0)
            self.assertTrue(markers[1]["force_include"])

            # Pinning manual candidates ahead of auto cap in build_candidate_windows
            t_segs = [
                {"start": 100.0, "end": 135.0, "text": "spike chatter " * 5, "words": []},
                {"start": 870.0, "end": 895.0, "text": "ตีบอสเลยโบร", "words": []},
                {"start": 1310.0, "end": 1335.0, "text": "ฮ่าๆๆ โดนแกงจัด", "words": []},
                {"start": 2000.0, "end": 2035.0, "text": "เดี๋ยวบอก AI ไปก่อน ตลกจัด", "words": []},
                {"start": 3000.0, "end": 3035.0, "text": "สแปมโหดจังไหมเพื่อน", "words": []},
            ]
            cands = step1_audio_transcribe.build_candidate_windows(
                transcript_segments=t_segs,
                spike_result={"baseline_db": -35.0, "window_seconds": 0.5, "db_series": [], "spikes": [{"time": 115.0, "prominence": 20.0}]},
                video_duration=3500.0,
                obs_markers=markers,
                min_candidates=2,
                max_candidates=2,
            )
            self.assertTrue(all(c["force_include"] for c in cands[:2]))

            # 2. mine_quote_candidates deduplicates overlap with existing candidate & pins force_include upfront
            step1_data = {
                "run_id": "run_qm",
                "media_info": {"video_path": str(vid_path), "filename": vid_path.name, "duration": 3500.0},
                "baseline_db": -35.0,
                "spikes": [],
                "obs_markers": markers,
                "transcript_segments": t_segs,
                "candidates": cands,
            }
            (run_dir / "step1_output.json").write_text(json.dumps(step1_data, ensure_ascii=False), encoding="utf-8")

            quote_resp = {
                "quote_candidates": [
                    # Overlaps manual range 865..902 -> should be deduplicated out
                    {"start": 866.0, "end": 900.0, "quote_score": 9.5, "hook_quote": "ซ้ำมาร์กเกอร์"},
                    # Unique quote #1
                    {"start": 2000.0, "end": 2035.0, "quote_score": 8.4, "hook_quote": "เดี๋ยวบอก AI ไปก่อน", "reason": "meta joke"},
                    # Overlaps unique quote #1 -> deduplicated
                    {"start": 2002.0, "end": 2034.0, "quote_score": 8.1, "hook_quote": "ซ้ำโควตแรก"},
                    # Unique quote #2
                    {"start": 3000.0, "end": 3035.0, "quote_score": 7.9, "hook_quote": "สแปมโหดจังไหม", "reason": "banter"},
                ]
            }
            with mock.patch.object(step2_llm_curator.DeepSeekTextClient, "chat_json", return_value=quote_resp):
                updated_s1 = step2_llm_curator.mine_quote_candidates(cfg, step1_data, run_dir=run_dir)

            sources = [c["source"] for c in updated_s1["candidates"]]
            self.assertEqual(sources[:2], ["manual_marker", "manual_marker"])
            self.assertEqual(sources.count("quote_miner"), 2)
            self.assertEqual(updated_s1["candidates"][2]["highlight_quote"], "เดี๋ยวบอก AI ไปก่อน")

            # 3. force_include retention in run_step2 (even when omitted by Pass 1) & filter_verified_clips
            kept = step2_llm_curator.filter_verified_clips(
                [
                    {"clip_id": "a", "viral_score": 9.0, "force_include": False},
                    {"clip_id": "b", "viral_score": 8.5, "force_include": False},
                    {"clip_id": "c", "viral_score": 3.2, "force_include": True, "source": "manual_marker"},
                ],
                min_viral_score=7.0,
                min_final_clips=1,
                max_final_clips=2,
            )
            self.assertTrue(any(c.get("force_include") and c["viral_score"] == 3.2 for c in kept))
            self.assertEqual(len(kept), 2)

            # run_step2 synthesizes omitted force_include candidate into Pass 2
            p1_only_quote = {
                "selected_clips": [
                    {
                        "clip_id": "clip_01",
                        "viral_score": 8.2,
                        "category": "chat_banter",
                        "scene_type": "irl_chatting",
                        "start_time": 2000.0,
                        "end_time": 2035.0,
                        "hook_options": ["บอก AI ก่อน"],
                        "corrected_segments": [{"start": 2000.0, "end": 2035.0, "text": "เดี๋ยวบอก AI ไปก่อน"}],
                    }
                ]
            }
            p2_pass = {
                "selected_clips": [
                    {
                        "clip_id": "clip_x",
                        "viral_score": 4.2,
                        "category": "funny_fail",
                        "scene_type": "active_gameplay",
                        "start_time": 865.0,
                        "end_time": 902.0,
                        "hook_options": ["ตีบอสสุดมันส์"],
                        "corrected_segments": [{"start": 870.0, "end": 895.0, "text": "ตีบอสเลยโบร"}],
                    }
                ]
            }
            with mock.patch("step2_llm_curator.run_command", side_effect=lambda cmd, **kw: Path(cmd[-1]).write_bytes(b"JPG") or mock.Mock(returncode=0)):
                with mock.patch.object(step2_llm_curator.DeepSeekTextClient, "chat_json", return_value=p1_only_quote):
                    with mock.patch.object(step2_llm_curator.OllamaClient, "chat_json", return_value=p2_pass):
                        with mock.patch.object(step2_llm_curator.OllamaClient, "unload_model"):
                            with mock.patch("step2_llm_curator.release_cuda_memory"):
                                step2_out = step2_llm_curator.run_step2(cfg, updated_s1, run_dir)
            self.assertEqual(sum(1 for c in step2_out["selected_clips"] if c.get("force_include")), 2)

            # 4. CLI --markers / --markers-only parsing & Telegram badge rendering
            with mock.patch.object(sys, "argv", ["main_pipeline.py", "--markers", str(marker_file), "--markers-only"]):
                parsed_args = main_pipeline.parse_args()
                self.assertEqual(parsed_args.markers, str(marker_file))
                self.assertTrue(parsed_args.markers_only)

            html_report = main_pipeline.build_telegram_report_html(
                {"filename": "stream.mkv", "duration": 3600.0},
                [
                    {
                        "clip_id": "clip_01",
                        "viral_score": 8.0,
                        "category": "funny_fail",
                        "duration": 37.0,
                        "source": "manual_marker",
                        "marker_note": "Boss <1>",
                        "highlight_quote": "AI <quote>",
                        "hook_options": ["ตีบอส"],
                        "caption_and_hashtags": "#Shorts",
                        "fcpxml_path": "C:/out/clip_01.fcpxml",
                    }
                ],
            )
            self.assertIn("[Manual: Boss &lt;1&gt;] [Quote: AI &lt;quote&gt;]", html_report)

            # run_pipeline forwards markers_path & markers_only=True and skips quote miner
            cfg_json = {
                **{k: v for k, v in cfg.items() if k != "resolved_paths"},
                "paths": {
                    **cfg["paths"],
                    "raw_videos_dir": str(cfg["resolved_paths"]["raw_videos_dir"]),
                    "workspace_dir": str(cfg["resolved_paths"]["workspace_dir"]),
                    "resolve_imports_dir": str(cfg["resolved_paths"]["resolve_imports_dir"]),
                    "output_shorts_dir": str(cfg["resolved_paths"]["output_shorts_dir"]),
                    "history_file": str(cfg["resolved_paths"]["history_file"]),
                    "log_dir": str(cfg["resolved_paths"]["log_dir"]),
                    "system_prompt_file": str(cfg["resolved_paths"]["system_prompt_file"]),
                },
            }
            cfg_path = tmp / "cfg_markers.json"
            cfg_path.write_text(json.dumps(cfg_json), encoding="utf-8")

            fake_s1 = {"run_id": "r_mk", "media_info": {"video_path": str(vid_path), "filename": vid_path.name, "duration": 3500.0}, "transcript_segments": t_segs, "candidates": cands, "markers_only": True}
            fake_s2 = {"selected_clips": [{"clip_id": "clip_01", "viral_score": 8.0, "category": "funny_fail", "start_time": 865.0, "end_time": 902.0, "hook_options": ["h"], "caption_and_hashtags": "#s", "edit_markers": [], "corrected_segments": [], "source": "manual_marker", "marker_note": "Boss", "force_include": True}]}
            fake_s3 = {"packages": [{"package_name": "p1", "clip": fake_s2["selected_clips"][0], "fcpxml_path": "p.fcpxml", "timeline_plan": {"total_duration": 37.0}}]}
            try:
                with mock.patch("main_pipeline.run_step1", return_value=fake_s1) as s1_mock:
                    with mock.patch("main_pipeline.step2_llm_curator.mine_quote_candidates") as qm_mock:
                        with mock.patch("main_pipeline.run_step2", return_value=fake_s2):
                            with mock.patch("main_pipeline.verify_and_proofread_subtitles", side_effect=lambda **kw: kw["clips"]):
                                with mock.patch("main_pipeline.run_step3", return_value=fake_s3):
                                    rc = main_pipeline.run_pipeline(
                                        config_path=cfg_path,
                                        skip_lock_check=True,
                                        skip_render=True,
                                        skip_telegram=True,
                                        markers_path=marker_file,
                                        markers_only=True,
                                    )
            finally:
                mp_logger = logging.getLogger("main_pipeline")
                for handler in list(mp_logger.handlers):
                    handler.close()
                    mp_logger.removeHandler(handler)

            self.assertEqual(rc, 0)
            self.assertEqual(s1_mock.call_args.kwargs["markers_path"], marker_file)
            self.assertTrue(s1_mock.call_args.kwargs["markers_only"])
            qm_mock.assert_not_called()

    def test_multitrack_game_discord_events_timeline_preservation_and_normalized_mix(self) -> None:
        import numpy as np
        from scipy.io import wavfile

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sr = 16000
            dur = 45.0
            t = np.linspace(0, dur, int(sr * dur), endpoint=False)
            # Low desktop floor (-52 dBFS) with crisp gunfire & Discord peaks (-24 dBFS) at 18s and 24s
            rng = np.random.default_rng(7)
            signal = rng.normal(0.0, 0.0025, size=t.shape).astype(np.float32)
            for ts in (18.0, 24.0):
                s_idx = int((ts - 0.6) * sr)
                e_idx = int((ts + 0.6) * sr)
                signal[s_idx:e_idx] += (0.09 * np.sin(2 * np.pi * 800 * t[s_idx:e_idx])).astype(np.float32)
            game_wav = tmp / "game_clean.wav"
            wavfile.write(str(game_wav), sr, (np.clip(signal, -1.0, 1.0) * 32767.0).astype(np.int16))

            game_res = step1_audio_transcribe.detect_game_audio_events(game_wav)
            spike_times = [sp["time"] for sp in game_res["spikes"]]
            self.assertTrue(any(abs(st - 18.0) <= 1.0 for st in spike_times))
            self.assertTrue(any(abs(st - 24.0) <= 1.0 for st in spike_times))
            self.assertTrue(len(game_res["active_intervals"]) >= 2)

            # Silent-mic 3-kill combat (only post-kill speech at 27..30s) still kept as candidate via game_spikes
            segs = [{"start": 27.0, "end": 30.0, "text": "ได้ 3 สวย", "words": []}]
            mic_res = {"baseline_db": -45.0, "window_seconds": 0.5, "db_series": [-45.0] * 90, "spikes": []}
            cands = step1_audio_transcribe.build_candidate_windows(
                transcript_segments=segs,
                spike_result=mic_res,
                video_duration=dur,
                min_candidates=1,
                max_candidates=4,
                min_clip_sec=20.0,
                max_clip_sec=40.0,
                game_spike_result=game_res,
            )
            self.assertTrue(any(c["game_spike_count"] >= 2 for c in cands))

            # Step 3 preserves silent-mic gunfight [18..24s] before post-kill speech [27..30s]
            clip = {
                "clip_id": "clip_01",
                "start_time": 15.0,
                "end_time": 31.0,
                "teaser_segment": {"start": 27.0, "end": 29.0},
                "hook_options": ["เก็บสามอย่างตึง"],
                "force_include": False,
                "edit_markers": [],
            }
            plan = step3_resolve_exporter.build_timeline_plan(
                clip=clip,
                transcript_segments=segs,
                resolve_cfg={"fps": 60, "silence_cut_threshold_seconds": 1.5, "action_silence_threshold_seconds": 5.5},
                game_active_intervals=game_res["active_intervals"],
                game_spikes=game_res["spikes"],
            )
            main_segs = [s for s in plan["timeline_segments"] if not s["is_teaser"]]
            covered_dur = sum(s["duration"] for s in main_segs)
            self.assertGreaterEqual(covered_dur, 12.0)

            # Step 4 filtergraph normalizes Track 3 Game+Discord audio cleanly relative to -14 LUFS Mic
            fg = step4_preview_render.build_ffmpeg_filtergraph(
                timeline_segments=plan["timeline_segments"],
                media_info={"mic_audio_order": 1, "game_audio_order": 2},
                obs_layout={"mode": "gameplay_only"},
                resolve_cfg={"width": 1080, "height": 1920, "fps": 60},
                audio_cfg={"game_mix_volume": 0.85, "game_target_lufs": -20.0},
                render_cfg={"audio_sample_rate": 48000},
                total_duration=plan["total_duration"],
            )
            self.assertIn("loudnorm=I=-20.0:TP=-2.0:LRA=11", fg)
            self.assertIn("volume=0.85", fg)

            cfg = pipeline_utils.load_config(PROJECT_ROOT / "config.yaml")
            self.assertEqual(cfg["whisper"]["model_size"], "large-v3")

    def test_consistent_karaoke_animation_on_spaceless_thai_and_teasers(self) -> None:
        clip = {
            "clip_id": "clip_01",
            "start_time": 10.0,
            "end_time": 20.0,
            "teaser_segment": {"start": 16.0, "end": 18.0},
            "hook_options": ["ตึงจัด!"],
            "edit_markers": [],
            "corrected_segments": [
                {"start": 10.0, "end": 13.0, "text": "อันนี้ค่อนข้างหนาวมากเลยครับ"},
                {"start": 13.5, "end": 14.3, "text": "โอเค"},
                {"start": 16.0, "end": 18.0, "text": "สแปมมาสเตอร์"},
            ],
        }
        t_segs = [
            {"start": 10.0, "end": 13.0, "text": "อันนี้ค่อนข้างหนาวมากเลยครับ", "words": []},
            {"start": 13.5, "end": 14.3, "text": "โอเค", "words": []},
            {"start": 16.0, "end": 18.0, "text": "สแปมมาสเตอร์", "words": []},
        ]
        plan = step3_resolve_exporter.build_timeline_plan(
            clip=clip,
            transcript_segments=t_segs,
            resolve_cfg={"fps": 60, "silence_cut_threshold_seconds": 1.5, "enable_teaser_cold_open": True},
        )
        # Every cue (including teaser and long space-less Thai) produces crisp SRT without extra spaces
        srt_text = step3_resolve_exporter.generate_srt_content(plan["subtitles"])
        self.assertIn("สแปมมาสเตอร์", srt_text)
        self.assertIn("ค่อนข้าง", srt_text)
        self.assertNotIn("สแปม มาสเตอร์", srt_text)

        # Every KaraokeWord Dialogue event receives the active accent highlight consistently
        ass_text = step3_resolve_exporter.generate_ass_content(
            subtitles=plan["subtitles"],
            render_cfg={"subtitle_pop_animation": True, "subtitle_highlight_color": "&H0038D4FF&"},
            resolve_cfg={"width": 1080, "height": 1920},
            hook_title=plan["hook_title"],
            total_duration=plan["total_duration"],
        )
        karaoke_lines = [ln for ln in ass_text.splitlines() if ",KaraokeWord," in ln]
        self.assertGreaterEqual(len(karaoke_lines), 5)
        for ln in karaoke_lines:
            self.assertIn(r"{\c&H0038D4FF&}", ln)

        # Both teaser ("สแปมมาสเตอร์") and long space-less Thai sentence animate cleanly word-by-word
        self.assertTrue(any(r"{\c&H0038D4FF&}สแปม" in ln for ln in karaoke_lines))
        self.assertTrue(any(r"\fscx100\fscy100\t(0,30,\fscx114\fscy114)" in ln for ln in karaoke_lines))

    def test_extract_clip_wav_bytes_and_continuous_secondary_dual_asr(self) -> None:
        import io
        import wave
        import numpy as np  # type: ignore
        from scipy.io import wavfile

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            wav_p = tmp / "mic_clean.wav"
            sr = 16000
            t = np.linspace(0.0, 4.0, sr * 4, endpoint=False)
            sig = (0.02 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
            wavfile.write(str(wav_p), sr, sig)

            wav_bytes = step1_audio_transcribe.extract_clip_wav_bytes(wav_p, 1.0, 2.5, sample_rate=16000)
            self.assertTrue(len(wav_bytes) > 100)
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), 16000)
                self.assertEqual(wf.getnframes(), 24000)

            self.assertEqual(step1_audio_transcribe.extract_clip_wav_bytes(tmp / "missing.wav", 0.0, 1.0), b"")
            self.assertEqual(step1_audio_transcribe.extract_clip_wav_bytes(wav_p, 2.0, 1.0), b"")

            # Continuous multilingual secondary Dual-ASR vs chunked fallback
            recorded_calls: list[dict] = []

            class FakeWhisperModel:
                def __init__(self, model_arg, device="cuda", compute_type="float16"):
                    self.model_arg = model_arg

                def transcribe(self, audio, **kwargs):
                    recorded_calls.append({"model": self.model_arg, "samples": len(audio), "kwargs": kwargs})
                    if "biodatlab" in self.model_arg:
                        w = types.SimpleNamespace(start=0.1, end=0.9, word=" วาริจร", probability=0.55)
                        s = types.SimpleNamespace(start=0.1, end=0.9, text="วาริจร", words=[w])
                        return iter([s]), types.SimpleNamespace(language="th")
                    w = types.SimpleNamespace(start=0.1, end=0.9, word=" Valorant", probability=0.93)
                    s = types.SimpleNamespace(start=0.1, end=0.9, text="Valorant", words=[w])
                    return iter([s]), types.SimpleNamespace(language="en")

            fake_fw = types.SimpleNamespace(WhisperModel=FakeWhisperModel)
            fake_vad = types.SimpleNamespace(
                VadOptions=lambda **kw: kw,
                get_speech_timestamps=lambda audio, opts, sampling_rate=16000: [{"start": 1600, "end": 19200}],
            )
            clips = [{"clip_id": "clip_01", "start_time": 0.5, "end_time": 3.5, "category": "intense_clutch"}]

            with mock.patch.dict(sys.modules, {"faster_whisper": fake_fw, "faster_whisper.vad": fake_vad}):
                with mock.patch("step1_audio_transcribe.release_cuda_memory") as rel_mock:
                    segs_cont = step1_audio_transcribe.retranscribe_clip_windows(
                        wav_path=wav_p,
                        clips=clips,
                        whisper_cfg={
                            "precision_model_size": "Vinxscribe/biodatlab-whisper-th-large-v3-faster",
                            "precision_secondary_model_size": "large-v3",
                            "precision_secondary_continuous": True,
                            "precision_secondary_multilingual": True,
                            "precision_use_hotwords": True,
                            "vocal_isolation": "off",
                        },
                        context_terms=["Valorant", "Spray Master"],
                    )
            self.assertEqual(len(segs_cont), 1)
            self.assertEqual(segs_cont[0]["secondary_text"], "Valorant")
            self.assertAlmostEqual(segs_cont[0]["secondary_avg_prob"], 0.93)
            self.assertEqual(rel_mock.call_count, 2)
            sec_call = [c for c in recorded_calls if c["model"] == "large-v3"][0]
            self.assertIsNone(sec_call["kwargs"]["language"])
            self.assertTrue(sec_call["kwargs"]["multilingual"])
            self.assertTrue(sec_call["kwargs"]["condition_on_previous_text"])
            self.assertTrue(sec_call["kwargs"]["vad_filter"])
            self.assertIn("Valorant", sec_call["kwargs"]["hotwords"])
            self.assertEqual(sec_call["samples"], 48000)

            # Non-continuous fallback keeps chunked lang='th'
            recorded_calls.clear()
            with mock.patch.dict(sys.modules, {"faster_whisper": fake_fw, "faster_whisper.vad": fake_vad}):
                with mock.patch("step1_audio_transcribe.release_cuda_memory"):
                    step1_audio_transcribe.retranscribe_clip_windows(
                        wav_path=wav_p,
                        clips=clips,
                        whisper_cfg={
                            "precision_model_size": "Vinxscribe/biodatlab-whisper-th-large-v3-faster",
                            "precision_secondary_model_size": "large-v3",
                            "precision_secondary_continuous": False,
                            "precision_secondary_multilingual": False,
                            "vocal_isolation": "off",
                        },
                    )
            sec_chunked = [c for c in recorded_calls if c["model"] == "large-v3"][0]
            self.assertEqual(sec_chunked["kwargs"]["language"], "th")
            self.assertFalse(sec_chunked["kwargs"]["multilingual"])
            self.assertFalse(sec_chunked["kwargs"]["condition_on_previous_text"])
            self.assertEqual(sec_chunked["samples"], 17600)

    def test_gemini_audio_client_pass3_and_fallback_chain(self) -> None:
        import numpy as np  # type: ignore
        from scipy.io import wavfile

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. GeminiAudioClient x-goog-api-key header, thinkingConfig, thought filtering & transient retry
            gm_calls: list[dict] = []

            class FakeReqExc(Exception):
                pass

            def fake_gm_post(url, json=None, headers=None, timeout=None):
                gm_calls.append({"url": url, "json": json, "headers": headers})
                # Fail first attempt on gemini-2.5-flash with 503 -> retry succeeds;
                # Fail all attempts on gemini-2.5-pro-bad with 400 -> triggers fallback_model
                if "gemini-2.5-pro-bad" in url:
                    err = FakeReqExc("400 bad request with gm-key leaked")
                    err.response = types.SimpleNamespace(status_code=400)
                    raise err
                if len(gm_calls) == 4:
                    return types.SimpleNamespace(
                        status_code=503,
                        raise_for_status=mock.Mock(side_effect=RuntimeError("503 transient")),
                    )
                return types.SimpleNamespace(
                    status_code=200,
                    raise_for_status=mock.Mock(),
                    json=lambda: {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {"thought": True, "text": "internal thought should be skipped"},
                                        {"text": '{"repairs": [{"id": 0, "text": "ซีนคมๆ Valorant ACE"}]}'},
                                    ]
                                }
                            }
                        ]
                    },
                )

            fake_req_mod = types.SimpleNamespace(post=fake_gm_post, RequestException=FakeReqExc)
            with mock.patch.dict(sys.modules, {"requests": fake_req_mod}):
                with mock.patch("time.sleep") as sleep_mock:
                    gm = step2_llm_curator.GeminiAudioClient(
                        api_key="gm-key",
                        model="gemini-2.5-pro-bad",
                        fallback_model="gemini-3-flash-preview",
                    )
                    out = gm.chat_json(
                        "sys prompt",
                        [
                            {"type": "text", "text": "listen"},
                            {"type": "audio_wav", "audio_b64": "QUJD"},
                            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,REVGRw=="}},
                        ],
                    )
                    self.assertEqual(out["repairs"][0]["text"], "ซีนคมๆ Valorant ACE")
                    self.assertIsNone(gm.unload_model())
                    # 1 attempt on non-transient 400 primary + 2 attempts on transient 503 fallback (no sleep on 400, sleep on 503)
                    self.assertEqual(len(gm_calls), 2)
                    self.assertNotIn("key=", gm_calls[0]["url"])
                    self.assertEqual(gm_calls[0]["headers"]["x-goog-api-key"], "gm-key")
                    self.assertEqual(gm_calls[0]["json"]["generationConfig"]["thinkingConfig"], {"thinkingBudget": 0})
                    self.assertIn("gemini-3-flash-preview:generateContent", gm_calls[1]["url"])
                    self.assertNotIn("key=", gm_calls[1]["url"])
                    self.assertNotIn("thinkingConfig", gm_calls[1]["json"]["generationConfig"])
                    parts = gm_calls[1]["json"]["contents"][0]["parts"]
                    self.assertEqual(parts[1]["inlineData"]["mimeType"], "audio/wav")
                    self.assertEqual(parts[2]["inlineData"]["mimeType"], "image/jpeg")
                    self.assertEqual(gm_calls[1]["json"]["generationConfig"]["responseMimeType"], "application/json")

                    # Verify transient 503 retry + thought filtering on gemini-2.5-flash
                    gm_calls.clear()
                    gm_retry = step2_llm_curator.GeminiAudioClient(api_key="gm-key", model="gemini-2.5-flash")
                    # Force 1st call to return 503 by pre-seeding len(gm_calls)==3
                    gm_calls.extend([{}, {}, {}])
                    out_retry = gm_retry.chat_json("sys", "hi")
                    self.assertEqual(out_retry["repairs"][0]["text"], "ซีนคมๆ Valorant ACE")
                    self.assertEqual(len(gm_calls), 5)
                    sleep_mock.assert_called()

                    # Verify 401 raises PermissionError (key scrubbed) and skips fallback_model
                    def fake_401(url, **kw):
                        err = FakeReqExc("Unauthorized gm-key")
                        err.response = types.SimpleNamespace(status_code=401)
                        raise err

                    fake_req_mod.post = fake_401
                    gm_401 = step2_llm_curator.GeminiAudioClient(
                        api_key="gm-key",
                        model="gemini-2.5-flash",
                        fallback_model="gemini-3-flash-preview",
                    )
                    with self.assertRaises(PermissionError) as ctx_err:
                        gm_401.chat_json("sys", "hi")
                    self.assertNotIn("gm-key", str(ctx_err.exception))
                    self.assertIn("[REDACTED]", str(ctx_err.exception))

            # 2. Priority 1: Gemini Audio rescues low-prob Whisper lines without NOISE_GUARD blocking
            wav_p = tmp / "mic_clean.wav"
            sr = 16000
            sig = (0.03 * np.sin(2.0 * np.pi * 400.0 * np.linspace(0, 6.0, sr * 6, endpoint=False)) * 32767.0).astype(
                np.int16
            )
            wavfile.write(str(wav_p), sr, sig)

            cfg = _make_test_config(tmp)
            cfg["gemini"] = {"enabled": True, "use_for_pass3_audio": True, "model": "gemini-2.5-flash", "api_key": "gm-live"}
            cfg["deepseek"] = {"enabled": True, "use_for_pass3": True, "api_key": "ds-live"}
            cfg["ollama"]["pass3_model"] = "gemma4:12b-custom"

            t_segs = [
                {
                    "start": 1.0,
                    "end": 3.0,
                    "text": "วาริจร",
                    "avg_prob": 0.08,
                    "min_prob": 0.05,
                    "low_confidence": True,
                    "words": [{"start": 1.0, "end": 3.0, "word": "วาริจร", "probability": 0.08}],
                }
            ]
            base_clip = {
                "clip_id": "clip_01",
                "start_time": 1.0,
                "end_time": 3.5,
                "hook_options": ["ซีนคมๆ!"],
                "corrected_segments": [{"start": 1.0, "end": 3.0, "text": "วาริจร"}],
            }

            gm_seen_parts: list = []

            def fake_gm_pass3(self_client, system_prompt, user_content, temperature=None):
                gm_seen_parts.append(user_content)
                if len(gm_seen_parts) == 1:
                    return {
                        "repairs": [{"id": 0, "text": "Valorant ซีนคมๆ"}],
                        "hook_options": ["Valorant ซีนคมๆ 🎯"],
                    }
                return {
                    "verified_lines": [{"id": 0, "text": "Valorant ซีนคมๆ"}],
                    "hook_options": ["Valorant ซีนคมๆ 🎯"],
                }

            with mock.patch.object(step2_llm_curator.GeminiAudioClient, "chat_json", new=fake_gm_pass3):
                with mock.patch("step2_llm_curator.release_cuda_memory") as rel_mock:
                    res_gm = step2_llm_curator.verify_and_proofread_subtitles(
                        cfg, [dict(base_clip)], t_segs, mic_wav_path=wav_p
                    )

            self.assertEqual(res_gm[0]["subtitle_verification"]["provider"], "gemini_audio")
            self.assertTrue(res_gm[0]["subtitle_verification"]["audio_grounded"])
            self.assertEqual(res_gm[0]["corrected_segments"][0]["text"], "Valorant ซีนคมๆ")
            self.assertTrue(any(p.get("type") == "audio_wav" for p in gm_seen_parts[0]))
            rel_mock.assert_not_called()

            # 3. Fallback: Gemini fails -> DeepSeek runs text-only & re-engages NOISE_GUARD
            ds_resps = [
                {"repairs": [{"id": 0, "text": "ประโยคมั่วจากความเงียบ"}], "hook_options": ["ช็อตตึง"]},
                {"verified_lines": [{"id": 0, "text": "ประโยคมั่วจากความเงียบ"}], "hook_options": ["ช็อตตึง"]},
            ]
            with mock.patch.object(step2_llm_curator.GeminiAudioClient, "chat_json", side_effect=RuntimeError("Gemini 503")):
                with mock.patch.object(step2_llm_curator.DeepSeekTextClient, "chat_json", side_effect=ds_resps):
                    with mock.patch("step2_llm_curator.release_cuda_memory") as rel_mock:
                        res_ds = step2_llm_curator.verify_and_proofread_subtitles(
                            cfg, [dict(base_clip)], t_segs, mic_wav_path=wav_p
                        )
            self.assertEqual(res_ds[0]["subtitle_verification"]["provider"], "deepseek")
            self.assertFalse(res_ds[0]["subtitle_verification"]["audio_grounded"])
            self.assertEqual(res_ds[0]["corrected_segments"][0]["text"], "วาริจร")
            rel_mock.assert_not_called()

            # 4. Full fallback: Gemini + DeepSeek fail -> Ollama honors pass3_model & unloads VRAM
            ol_models_seen: list[str] = []

            def fake_ol_chat(self_client, system_prompt, user_content, temperature=None):
                ol_models_seen.append(self_client.model)
                if len(ol_models_seen) == 1:
                    return {"repairs": [{"id": 0, "text": "วาริจร"}], "hook_options": ["ช็อตตึง"]}
                return {"verified_lines": [{"id": 0, "text": "วาริจร"}], "hook_options": ["ช็อตตึง"]}

            with mock.patch.object(step2_llm_curator.GeminiAudioClient, "chat_json", side_effect=RuntimeError("Gemini down")):
                with mock.patch.object(step2_llm_curator.DeepSeekTextClient, "chat_json", side_effect=RuntimeError("DeepSeek down")):
                    with mock.patch.object(step2_llm_curator.OllamaClient, "chat_json", new=fake_ol_chat):
                        with mock.patch.object(step2_llm_curator.OllamaClient, "unload_model") as unload_mock:
                            with mock.patch("step2_llm_curator.release_cuda_memory") as rel_mock:
                                res_ol = step2_llm_curator.verify_and_proofread_subtitles(
                                    cfg, [dict(base_clip)], t_segs, mic_wav_path=wav_p
                                )
            self.assertEqual(res_ol[0]["subtitle_verification"]["provider"], "ollama")
            self.assertEqual(ol_models_seen, ["gemma4:12b-custom", "gemma4:12b-custom"])
            unload_mock.assert_called_once()
            rel_mock.assert_called_once()

            # 4b. Per-clip fresh fallback list: transient 503 on clip_01 does not exhaust Gemini for clip_02
            clip_02 = {**base_clip, "clip_id": "clip_02"}
            gm_clip_calls = {"count": 0}

            def fake_gm_flaky(self_client, system_prompt, user_content, temperature=None):
                gm_clip_calls["count"] += 1
                if gm_clip_calls["count"] == 1:
                    raise RuntimeError("transient 503 on clip_01")
                return {
                    "repairs": [{"id": 0, "text": "Valorant clip 2"}],
                    "verified_lines": [{"id": 0, "text": "Valorant clip 2"}],
                    "hook_options": ["ช็อตสอง"],
                }

            with mock.patch.object(step2_llm_curator.GeminiAudioClient, "chat_json", new=fake_gm_flaky):
                with mock.patch.object(
                    step2_llm_curator.DeepSeekTextClient,
                    "chat_json",
                    side_effect=[
                        {"repairs": [{"id": 0, "text": "วาริจร"}], "hook_options": ["ช็อตหนึ่ง"]},
                        {"verified_lines": [{"id": 0, "text": "วาริจร"}], "hook_options": ["ช็อตหนึ่ง"]},
                    ],
                ):
                    res_multi = step2_llm_curator.verify_and_proofread_subtitles(
                        cfg, [dict(base_clip), clip_02], t_segs, mic_wav_path=wav_p
                    )
            self.assertEqual(res_multi[0]["subtitle_verification"]["provider"], "deepseek")
            self.assertEqual(res_multi[1]["subtitle_verification"]["provider"], "gemini_audio")
            self.assertEqual(res_multi[1]["corrected_segments"][0]["text"], "Valorant clip 2")

            # 5. Config & Hermes modular sub-agent files check
            live_cfg = pipeline_utils.load_config(PROJECT_ROOT / "config.yaml")
            self.assertEqual(live_cfg["gemini"]["model"], "gemini-2.5-flash")
            self.assertEqual(live_cfg["gemini"]["fallback_model"], "gemini-3-flash-preview")
            self.assertTrue(live_cfg["gemini"]["use_for_pass3_audio"])
            self.assertTrue(live_cfg["whisper"]["precision_secondary_continuous"])
            self.assertTrue(live_cfg["whisper"]["precision_secondary_multilingual"])
            self.assertEqual(live_cfg["ollama"]["pass3_model"], "gemma4:12b")
            for agent_md in ("transcriber-asr.md", "curator-vision.md", "audio-proofreader.md", "editor-resolve-render.md"):
                self.assertTrue((PROJECT_ROOT / "hermes" / "agents" / agent_md).is_file())

    def test_game_profile_chunked_audio_first_pass3_and_game_ref_mix(self) -> None:
        import io
        import wave
        import numpy as np  # type: ignore
        from scipy.io import wavfile

        # 1. Dynamic game profile loading & IRL/Just Chatting bypass
        live_cfg = pipeline_utils.load_config(PROJECT_ROOT / "config.yaml")
        self.assertEqual(live_cfg["streamer"]["default_game"], "valorant")
        self.assertEqual(live_cfg["ollama"]["subtitle_verification"]["audio_chunk_seconds"], 20.0)
        self.assertTrue(live_cfg["ollama"]["subtitle_verification"]["include_game_reference_audio"])
        self.assertAlmostEqual(live_cfg["ollama"]["subtitle_verification"]["max_length_expansion_ratio"], 3.2)

        val_prof = step2_llm_curator.load_game_profile("Valorant", config=live_cfg)
        self.assertEqual(val_prof["game_id"], "valorant")
        self.assertIn("site A", val_prof["callouts_and_tactics"])
        self.assertIn("Jett", val_prof["agents"])
        self.assertEqual(step2_llm_curator.load_game_profile("Just Chatting", config=live_cfg), {})

        irl_clip = {"scene_type": "irl_chatting", "detected_game": "Just Chatting"}
        self.assertEqual(step2_llm_curator._resolve_clip_game_profile(irl_clip, config=live_cfg), {})
        val_clip = {"scene_type": "clutch_or_kill", "detected_game": "Valorant"}
        self.assertEqual(
            step2_llm_curator._resolve_clip_game_profile(val_clip, config=live_cfg)["game_id"], "valorant"
        )

        # 2. Pass 2 detected_game & visible_context extraction & preservation
        p2_content = step2_llm_curator._build_pass2_content({"clip_id": "clip_01"}, [])
        self.assertIn("detected_game", p2_content[0]["text"])
        self.assertIn("visible_context", p2_content[0]["text"])

        norm = step2_llm_curator._normalize_clip(
            {
                "clip_id": "clip_01",
                "viral_score": 8.8,
                "start_time": 1.0,
                "end_time": 35.0,
                "detected_game": "Valorant",
                "visible_context": ["Map: Ascent", "Site B", "Vandal"],
                "hook_options": ["ตึงจัด"],
            },
            idx=1,
            video_duration=60.0,
            transcript_segments=[],
            spikes=[],
        )
        self.assertEqual(norm["detected_game"], "Valorant")
        self.assertEqual(norm["visible_context"], ["Map: Ascent", "Site B", "Vandal"])
        dst_meta: dict = {}
        step2_llm_curator._copy_clip_metadata(norm, dst_meta)
        self.assertEqual(dst_meta["detected_game"], "Valorant")
        self.assertEqual(dst_meta["visible_context"], ["Map: Ascent", "Site B", "Vandal"])

        # 3. Track 3 soft reference mix in extract_clip_wav_bytes & _slice_clip_wav_base64
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sr = 16000
            dur = 36.0
            t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
            mic_wav = tmp / "mic_clean.wav"
            game_wav = tmp / "game_clean.wav"
            # Quiet mic in [25..28s], active Discord callout in game_wav at [25..28s]
            mic_sig = 0.015 * np.sin(2.0 * np.pi * 350.0 * t)
            mic_sig[int(25 * sr) : int(28 * sr)] = 0.0
            game_sig = 0.02 * np.sin(2.0 * np.pi * 900.0 * t)
            wavfile.write(str(mic_wav), sr, (mic_sig * 32767.0).astype(np.int16))
            wavfile.write(str(game_wav), sr, (game_sig * 32767.0).astype(np.int16))

            solo_bytes = step1_audio_transcribe.extract_clip_wav_bytes(mic_wav, 24.5, 28.5, sample_rate=16000)
            mix_bytes = step1_audio_transcribe.extract_clip_wav_bytes(
                mic_wav, 24.5, 28.5, sample_rate=16000, overlay_wav_path=game_wav, overlay_gain=0.25
            )
            with wave.open(io.BytesIO(solo_bytes), "rb") as wf_s, wave.open(io.BytesIO(mix_bytes), "rb") as wf_m:
                arr_s = np.frombuffer(wf_s.readframes(wf_s.getnframes()), dtype=np.int16).astype(np.float32)
                arr_m = np.frombuffer(wf_m.readframes(wf_m.getnframes()), dtype=np.int16).astype(np.float32)
            self.assertEqual(float(np.max(np.abs(arr_s[int(0.6 * sr) : int(3.4 * sr)]))), 0.0)
            self.assertGreater(float(np.max(np.abs(arr_m[int(0.6 * sr) : int(3.4 * sr)]))), 500.0)

            b64_mix = step2_llm_curator._slice_clip_wav_base64(
                mic_wav, 24.5, 28.5, game_wav_path=game_wav, game_ref_gain=0.25
            )
            self.assertTrue(len(b64_mix) > 100)

            # 4. Chunked <=20s audio-relative Pass 3a batching + anti-anchor Pass 3b
            cfg = _make_test_config(tmp)
            cfg["streamer"] = {"default_game": "valorant", "game_profiles_dir": str(PROJECT_ROOT / "prompts" / "game_profiles")}
            cfg["gemini"] = {"enabled": True, "use_for_pass3_audio": True, "model": "gemini-2.5-flash", "api_key": "gm-live"}
            cfg["ollama"]["subtitle_verification"] = {
                "enabled": True,
                "two_step": True,
                "audio_chunk_seconds": 20.0,
                "include_game_reference_audio": True,
                "max_length_expansion_ratio": 3.2,
            }

            t_segs = [
                {"start": 1.0, "end": 4.0, "text": "เบสแอ", "avg_prob": 0.40, "words": []},
                {"start": 14.0, "end": 18.0, "text": "บ่งมาแล้ว", "avg_prob": 0.55, "words": []},
                {"start": 24.0, "end": 28.0, "text": "เจ้าสามเอก", "avg_prob": 0.50, "words": []},
            ]
            clip = {
                "clip_id": "clip_01",
                "start_time": 1.0,
                "end_time": 29.0,
                "detected_game": "Valorant",
                "visible_context": ["Ascent", "B Main", "Omen"],
                "hook_options": ["เบสแอจัดๆ"],
                "corrected_segments": [
                    {"start": 1.0, "end": 4.0, "text": "เบสแอ"},
                    {"start": 14.0, "end": 18.0, "text": "บ่งมาแล้ว"},
                    {"start": 24.0, "end": 28.0, "text": "เจ้าสามเอก"},
                ],
            }

            gm_calls: list[tuple[str, object]] = []

            def fake_chunked_gm(self_client, system_prompt, user_content, temperature=None):
                gm_calls.append((system_prompt, user_content))
                if len(gm_calls) == 1:
                    # Batch 1: ids 0, 1 (expands short "เบสแอ" > 2.5x to test >= 3.0 audio expansion)
                    return {
                        "repairs": [
                            {"id": 0, "text": "ไป B site เลยเพื่อน เดี๋ยวผม bait ให้"},
                            {"id": 1, "text": "วาง spike แล้วนะ ระวัง flank"},
                        ],
                        "hook_options": ["ไป B site แล้ว bait ให้เพื่อน!"],
                    }
                if len(gm_calls) == 2:
                    # Batch 2: id 2
                    return {
                        "repairs": [{"id": 2, "text": "เก็บ 3 ตัวที่ site A แล้วสวย"}],
                        "hook_options": ["เก็บ 3 ตัว site A โคตรคม!"],
                    }
                # Pass 3b
                return {
                    "verified_lines": [
                        {"id": 0, "text": "ไป B site เลยเพื่อน เดี๋ยวผม bait ให้"},
                        {"id": 1, "text": "วาง spike แล้วนะ ระวัง flank"},
                        {"id": 2, "text": "เก็บ 3 ตัวที่ site A แล้วสวย"},
                    ],
                    "hook_options": ["เก็บ 3 ตัว site A โคตรคม!"],
                }

            with mock.patch.object(step2_llm_curator.GeminiAudioClient, "chat_json", new=fake_chunked_gm):
                verified = step2_llm_curator.verify_and_proofread_subtitles(
                    cfg, [clip], t_segs, mic_wav_path=mic_wav, game_wav_path=game_wav
                )

            # 2 Pass 3a audio batches + 1 Pass 3b coherence audit = 3 calls
            self.assertEqual(len(gm_calls), 3)
            b1_sys, b1_parts = gm_calls[0]
            b1_text = b1_parts[0]["text"]
            b2_text = gm_calls[1][1][0]["text"]
            self.assertIn("LISTEN FIRST", b1_sys)
            self.assertIn("AUDIO_FIRST", b1_text)
            self.assertNotIn("pass2_draft=", b1_text)
            self.assertIn("Game Context: Game=Valorant | Visible UI=Ascent, B Main, Omen", b1_text)
            self.assertIn("Phonetic Trap Hints:", b1_text)
            # Batch 1 slice starts at 0.5s (1.0 - 0.5) -> line 0 rel start = 00:00.50
            self.assertIn("(00:00.50-00:03.50", b1_text)
            # Batch 2 slice starts at 23.5s (24.0 - 0.5) -> line 2 rel start = 00:00.50
            self.assertIn("(00:00.50-00:04.50", b2_text)

            # Pass 3b omits raw Whisper & includes NO Whisper Reversion rule
            p3b_sys, p3b_text = gm_calls[2]
            self.assertIn("NO Whisper Reversion", p3b_sys)
            self.assertNotIn("raw=", p3b_text)
            self.assertNotIn("secondary_bi=", p3b_text)

            self.assertEqual(verified[0]["corrected_segments"][0]["text"], "ไป B site เลยเพื่อน เดี๋ยวผม bait ให้")
            self.assertEqual(verified[0]["corrected_segments"][1]["text"], "วาง spike แล้วนะ ระวัง flank")
            self.assertEqual(verified[0]["corrected_segments"][2]["text"], "เก็บ 3 ตัวที่ site A แล้วสวย")
            self.assertTrue(verified[0]["subtitle_verification"]["audio_grounded"])

    def test_speech_velocity_pacing_pythainlp_semantic_colors_and_safe_zone(self) -> None:
        # 1. Punctuation cleaning keeps ! / ? and decimals while dropping commas/periods
        cleaned = step3_resolve_exporter._clean_subtitle_punctuation("clutch 1.5, vequalir โหดมาก!...")
        self.assertEqual(cleaned, "clutch 1.5 vequalir โหดมาก!")

        # 2. Thai word-boundary segmentation preserves English gaming tokens (vequalir, 1v3, clutch)
        toks = step3_resolve_exporter._tokenize_thai_english_words("clutch 1v3 กับ vequalir สแปมมาสเตอร์.")
        texts = [t["text"] for t in toks]
        self.assertIn("clutch", texts)
        self.assertIn("1v3", texts)
        self.assertIn("vequalir", texts)
        self.assertIn("สแปม", texts)
        self.assertIn("มาสเตอร์", texts)
        self.assertNotIn(".", "".join(texts))

        # 3. Dynamic velocity pacing, >250ms pause split, -40ms anticipation, >=180ms clamp & non-overlap
        clip = {
            "clip_id": "clip_01",
            "start_time": 10.0,
            "end_time": 15.0,
            "hook_options": ["clutch ตึงจัด"],
            "edit_markers": [],
            "corrected_segments": [
                {"start": 10.2, "end": 14.5, "text": "เฮ้ย แตกหนึ่ง, เก็บ ace กับ vequalir!"}
            ],
        }
        # Whisper words have a 500ms silence gap between 11.40 and 11.90 (> 250ms -> must split!)
        t_segs = [
            {
                "start": 10.2,
                "end": 14.5,
                "text": "เฮ้ย แตกหนึ่ง เก็บ ace กับ vequalir",
                "words": [
                    {"start": 10.20, "end": 10.75, "word": "เฮ้ย"},
                    {"start": 10.80, "end": 11.40, "word": "แตกหนึ่ง"},
                    {"start": 11.90, "end": 12.60, "word": "เก็บ"},
                    {"start": 12.62, "end": 13.10, "word": "ace"},
                    {"start": 13.12, "end": 13.55, "word": "กับ"},
                    {"start": 13.58, "end": 14.40, "word": "vequalir"},
                ],
            }
        ]
        cfg = pipeline_utils.load_config(PROJECT_ROOT / "config.yaml")
        plan = step3_resolve_exporter.build_timeline_plan(
            clip=clip,
            transcript_segments=t_segs,
            resolve_cfg={"fps": 60, "silence_cut_threshold_seconds": 1.5, "enable_teaser_cold_open": False},
            render_cfg=cfg["render"],
        )
        subs = plan["subtitles"]
        # Pause > 250ms splits into multiple chunks, fast FPS chunk <= 2 words
        self.assertGreaterEqual(len(subs), 3)
        for idx in range(len(subs)):
            self.assertGreaterEqual(subs[idx]["end"] - subs[idx]["start"], 0.179)
            self.assertLessEqual(len(subs[idx]["words"]), 2)
            if idx + 1 < len(subs):
                self.assertLessEqual(subs[idx]["end"], subs[idx + 1]["start"] + 1e-6)
        self.assertGreaterEqual(subs[0]["start"], 0.0)

        # 4. ASS colors (#FFE600 accent, #FF4D4D danger, #00E5FF play, #0A0A0A outline 6.5) & 64% safe-zone Y (691)
        ass_out = step3_resolve_exporter.generate_ass_content(
            subtitles=subs,
            render_cfg=cfg["render"],
            resolve_cfg=cfg["resolve_export"],
            hook_title="ace",
            total_duration=plan["total_duration"],
        )
        self.assertIn("Style: KaraokeWord,IBM Plex Sans Thai,68,&H00FFFFFF,&H0000E6FF,&H000A0A0A,&H90000000,0,0,0,0,100,100,0,0,1,6.5,3.0,2,64,64,691,1", ass_out)
        self.assertIn(r"{\c&H004D4DFF&}", ass_out)  # #FF4D4D Coral Red on danger word ("แตก...")
        self.assertIn(r"{\c&H00FFE500&}", ass_out)  # #00E5FF Electric Cyan on play word ("ace" / "เก็บ")
        self.assertIn(r"\fscx100\fscy100\t(0,30,\fscx114\fscy114)\t(30,85,0.6,\fscx100\fscy100)", ass_out)
        # Zero overlapping ASS Dialogue events
        ev_times = []
        for ln in ass_out.splitlines():
            if ",KaraokeWord," in ln:
                parts = ln.split(",", 3)
                ev_times.append((parts[1], parts[2]))
        for i in range(len(ev_times) - 1):
            self.assertLessEqual(ev_times[i][1], ev_times[i + 1][0])

    def test_hook_zoom_choreography_onset_sync_and_borderless_filtergraph(self) -> None:
        cfg = pipeline_utils.load_config(PROJECT_ROOT / "config.yaml")
        hz = step4_preview_render.resolve_hook_zoom_config(cfg["render"])
        self.assertTrue(hz["enabled"])
        self.assertEqual(hz["easing_curve"], "exp_ease_out")
        self.assertAlmostEqual(hz["zoom_peak"], 1.18)
        self.assertAlmostEqual(hz["zoom_settle"], 1.04)
        self.assertAlmostEqual(hz["max_scale"], 1.28)
        self.assertAlmostEqual(hz["sfx_gain_db"], -16.0)

        # Clamping guardrails for oversized zoom_peak
        clamped = step4_preview_render.resolve_hook_zoom_config(
            {"hook_zoom": {"zoom_peak": 1.65, "max_scale": 1.25, "sfx_gain_db": -14.0}}
        )
        self.assertLessEqual(clamped["zoom_peak"], 1.25)
        self.assertAlmostEqual(clamped["sfx_gain_db"], -14.0)

        # 1. Step 3 leading silence trim + crosshair focal mapping when webcam shifts gameplay_crop right
        obs_layout_left_cam = {
            "source_width": 1920,
            "source_height": 1080,
            "mode": "split_webcam",
            "gameplay_crop": {"x": 558, "y": 0, "w": 1080, "h": 1080},
            "webcam_crop": {"x": 0, "y": 124, "w": 550, "h": 308},
            "split_top_height": 1260,
            "split_bottom_height": 660,
        }
        clip = {
            "clip_id": "clip_hook",
            "category": "intense_clutch",
            "scene_type": "active_gameplay",
            "start_time": 100.0,
            "end_time": 115.0,
            "teaser_segment": {"start": 109.0, "end": 111.2},
            "hook_options": ["คลัตช์ 1v3"],
            "edit_markers": [],
        }
        t_segs = [
            {
                "start": 109.45,
                "end": 111.10,
                "text": "ยิงหัวแตก",
                "words": [{"start": 109.50, "end": 109.85, "word": "ยิงหัวแตก"}],
            }
        ]
        plan = step3_resolve_exporter.build_timeline_plan(
            clip=clip,
            transcript_segments=t_segs,
            resolve_cfg=cfg["resolve_export"],
            render_cfg=cfg["render"],
            spikes=[{"time": 109.52, "db": -3.0}],
            obs_layout=obs_layout_left_cam,
        )
        # Leading dead air [109.0 .. 109.42] trimmed cleanly before opening onset
        self.assertGreater(plan["timeline_segments"][0]["source_start"], 109.30)
        choreo = plan["hook_choreography"]
        self.assertEqual(choreo["focal_layer"], "gameplay")
        self.assertLess(choreo["anchor_xy"][0], 0.42)  # Crosshair x=960 sits left-of-center inside shifted crop
        self.assertGreaterEqual(choreo["onset_time"], 0.18)
        self.assertLessEqual(choreo["onset_time"], 0.45)

        # Banter/fail highlights focus webcam facecam anchor
        banter_plan = step3_resolve_exporter.build_timeline_plan(
            clip={**clip, "category": "funny_fail"},
            transcript_segments=t_segs,
            resolve_cfg=cfg["resolve_export"],
            render_cfg=cfg["render"],
            obs_layout=obs_layout_left_cam,
        )
        self.assertEqual(banter_plan["hook_choreography"]["focal_layer"], "webcam")

        # 2. Step 4 filtergraph: zoompan 2x supersampling, exp ease-out, borderless clip pan, polish & -16dB SFX
        with tempfile.TemporaryDirectory() as td:
            sfx_dir = Path(td)
            (sfx_dir / "whoosh.wav").write_bytes(b"RIFF")
            (sfx_dir / "boom.wav").write_bytes(b"RIFF")
            sfx_events = step4_preview_render.collect_sfx_events(
                sfx_dir=sfx_dir,
                timeline_markers=plan["timeline_markers"],
                total_duration=plan["total_duration"],
                teaser_end=plan["timeline_segments"][0]["timeline_end"],
                include_hook_sfx=True,
                hook_onset_time=choreo["onset_time"],
            )
            self.assertEqual(sfx_events[0][1].name, "whoosh.wav")
            self.assertLessEqual(sfx_events[0][0], 0.22)

            fg = step4_preview_render.build_ffmpeg_filtergraph(
                timeline_segments=plan["timeline_segments"],
                media_info={"mic_audio_order": 1, "game_audio_order": None},
                obs_layout=obs_layout_left_cam,
                resolve_cfg=cfg["resolve_export"],
                audio_cfg={"game_mix_volume": 0.35},
                render_cfg=cfg["render"],
                total_duration=plan["total_duration"],
                sfx_events=sfx_events,
                timeline_markers=plan["timeline_markers"],
                hook_choreography=choreo,
            )
            self.assertIn("zoompan=z='min(1.280,max(1,", fg)
            self.assertIn("1-exp(-6*clip((it-", fg)
            self.assertIn("x='clip(", fg)
            self.assertIn("0,iw-iw/zoom)':y='clip(", fg)
            self.assertIn("eq=brightness='", fg)
            self.assertIn("vignette=angle=0.2400:enable='between(t,", fg)
            self.assertIn("[vtop_hout][vtop_rout]concat=n=2:v=1:a=0", fg)
            self.assertIn("volume=-16.0dB", fg)
            # Subtitles stay locked AFTER [vlayout] composition
            self.assertIn("[vlayout]setsar=1,fps=60,ass=preview_burn.ass", fg)


if __name__ == "__main__":
    unittest.main()
