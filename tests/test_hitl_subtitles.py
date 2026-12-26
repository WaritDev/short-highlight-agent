"""Comprehensive unit tests for the 2-Phase Human-in-the-Loop (HITL) Subtitle Pipeline.

Covers:
  1. config.yaml contract keys (`subtitles.*`, `render.vfx.*`, `render.remotion.*`)
  2. subtitle_aligner.py (VAD speech-island alignment, full-stream timeline slicing,
     `[MM:SS]`/`[SS.s]` anchors, stable_ts & whisper backends, offline fallback, 100% verbatim fidelity)
  3. step3_resolve_exporter.py (`rebuild_subtitles_from_human_script`, SRT/ASS/preview_burn.ass,
     Remotion props `remotion_captions.json` schema, persisted `mic_wav_path` & `clean_mp4_path`)
  4. feedback_memory.py (clean-draft inline button, unified `getUpdates` offset sharing,
     direct reply capture, `/sub <clip_id>` command, glossary separation, job status lifecycle)
  5. main_pipeline.py (Phase 1 Clean Draft mode skipping Step 2b/Pass 3 & rendering `_clean`,
     Phase 2 `--process-subtitle-replies`, `--apply-subtitles`, `--watch-subtitle-replies`,
     and `--subtitle-mode auto` backward compatibility)
"""

from __future__ import annotations

import json
import logging
import math
import re
import struct
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import feedback_memory
import main_pipeline
import step3_resolve_exporter
import step4_preview_render
import subtitle_aligner


def _write_test_wav(
    path: Path,
    duration_s: float,
    speech_bursts: list[tuple[float, float]],
    sample_rate: int = 16000,
    amp: float = 0.55,
) -> Path:
    """Create a deterministic mono 16-bit PCM WAV with sine-wave bursts on specified intervals."""
    n_frames = int(round(duration_s * sample_rate))
    samples = [0] * n_frames
    for bs, be in speech_bursts:
        i0 = max(0, int(round(bs * sample_rate)))
        i1 = min(n_frames, int(round(be * sample_rate)))
        for i in range(i0, i1):
            val = amp * math.sin(2.0 * math.pi * 440.0 * (i / float(sample_rate)))
            samples[i] = int(max(-32767, min(32767, round(val * 32767))))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return path


def _make_hitl_config(tmp_dir: Path, mode: str = "human_in_loop") -> dict:
    videos_dir = tmp_dir / "Videos"
    workspace_dir = tmp_dir / "Workspace"
    resolve_dir = tmp_dir / "Resolve_Imports"
    output_dir = tmp_dir / "Output_Shorts"
    history_file = tmp_dir / "processed_history.json"
    log_dir = tmp_dir / "logs"
    fonts_dir = tmp_dir / "fonts"
    for d in (videos_dir, workspace_dir, resolve_dir, output_dir, log_dir, fonts_dir):
        d.mkdir(parents=True, exist_ok=True)

    return {
        "paths": {
            "raw_videos_dir": str(videos_dir),
            "workspace_dir": str(workspace_dir),
            "resolve_imports_dir": str(resolve_dir),
            "output_shorts_dir": str(output_dir),
            "history_file": str(history_file),
            "log_dir": str(log_dir),
            "fonts_dir": str(fonts_dir),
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
            "fonts_dir": fonts_dir,
        },
        "subtitles": {
            "mode": mode,
            "skip_precision_asr_in_draft": True,
            "skip_pass3_in_draft": True,
            "aligner_backend": "auto",
            "reply_prefix_optional": True,
        },
        "obs_layout": {
            "source_width": 1920,
            "source_height": 1080,
            "mode": "split_webcam",
            "gameplay_crop": {"x": 260, "y": 0, "w": 1080, "h": 1080},
            "webcam_crop": {"x": 1350, "y": 760, "w": 560, "h": 315},
            "split_top_height": 1260,
            "split_bottom_height": 660,
        },
        "resolve_export": {
            "width": 1080,
            "height": 1920,
            "fps": 60,
            "silence_cut_threshold_seconds": 1.5,
            "speech_pad_seconds": 0.25,
            "enable_teaser_cold_open": False,
        },
        "render": {
            "video_codec": "h264_nvenc",
            "nvenc_preset": "p5",
            "nvenc_cq": 26,
            "audio_codec": "aac",
            "audio_bitrate": "192k",
            "font_name": "IBM Plex Sans Thai",
            "subtitle_font_size": 68,
            "allow_cpu_fallback": True,
            "vfx": {
                "profile": "prx_glitch",
                "rgb_glitch_enabled": True,
                "rgb_glitch_shift_px": 10,
                "impact_shake_enabled": True,
                "impact_shake_px": 14,
                "flash_cut_enabled": True,
                "flash_strength": 0.14,
                "speed_ramp_enabled": True,
                "speed_ramp_slow_factor": 0.65,
                "neon_divider_enabled": True,
            },
            "remotion": {
                "enabled": True,
                "project_dir": "./remotion",
                "composition_id": "EsportsGlitchOverlay",
                "fps": 60,
                "codec": "prores",
                "timeout_seconds": 180,
                "fallback_to_ffmpeg": True,
            },
        },
        "telegram": {
            "enabled": True,
            "bot_token": "fake_bot_token",
            "chat_id": "99999",
            "max_upload_mb": 48.0,
        },
        "cleanup": {"enabled": False},
        "ingestion": {"extensions": [".mkv", ".mp4"], "lookback_hours": 18},
        "audio": {"mic_track": 2, "game_track": 3},
        "whisper": {"model_size": "large-v3"},
    }


def _create_sample_package(tmp_dir: Path, cfg: dict, mic_wav_path: Path | None = None) -> dict:
    raw_vid = cfg["resolved_paths"]["raw_videos_dir"] / "stream.mkv"
    raw_vid.write_bytes(b"FAKEVIDEO")
    run_dir = cfg["resolved_paths"]["workspace_dir"] / "20261226_120000"
    run_dir.mkdir(parents=True, exist_ok=True)

    step1_data = {
        "run_id": "20261226_120000",
        "mic_wav_path": str(mic_wav_path) if mic_wav_path else "",
        "media_info": {
            "video_path": str(raw_vid),
            "filename": raw_vid.name,
            "duration": 60.0,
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
                "end": 13.0,
                "text": "ต้นฉบับเอเอสอาร์",
                "words": [{"start": 10.0, "end": 13.0, "word": "ต้นฉบับเอเอสอาร์"}],
            },
            {
                "start": 20.0,
                "end": 23.0,
                "text": "อีกประโยค",
                "words": [{"start": 20.0, "end": 23.0, "word": "อีกประโยค"}],
            },
        ],
    }
    step2_data = {
        "selected_clips": [
            {
                "clip_id": "clip_01",
                "viral_score": 9.1,
                "category": "intense_clutch",
                "scene_type": "clutch_or_kill",
                "start_time": 10.0,
                "end_time": 23.0,
                "hook_options": ["1v4 โคตรตึง!"],
                "caption_and_hashtags": "ช็อตเดือด #Valorant",
                "edit_markers": [],
                "corrected_segments": [
                    {"start": 10.0, "end": 13.0, "text": "ต้นฉบับเอเอสอาร์"},
                    {"start": 20.0, "end": 23.0, "text": "อีกประโยค"},
                ],
            }
        ]
    }
    step3_out = step3_resolve_exporter.run_step3(
        config=cfg,
        step1_data=step1_data,
        step2_data=step2_data,
        run_dir=run_dir,
        date_prefix="2026-12-26",
    )
    return step3_out["packages"][0]


class TestConfigContract(unittest.TestCase):
    def test_config_yaml_contains_exact_hitl_vfx_and_remotion_keys(self) -> None:
        raw = (PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8")

        # Always verify required keys directly in YAML text (works even without PyYAML installed)
        required_snippets = [
            "subtitles:",
            'mode: "human_in_loop"',
            "skip_precision_asr_in_draft: true",
            "skip_pass3_in_draft: true",
            'aligner_backend: "auto"',
            "reply_prefix_optional: true",
            "vfx:",
            'profile: "prx_glitch"',
            "rgb_glitch_enabled: true",
            "rgb_glitch_shift_px: 10",
            "impact_shake_enabled: true",
            "impact_shake_px: 14",
            "flash_cut_enabled: true",
            "flash_strength: 0.14",
            "speed_ramp_enabled: true",
            "speed_ramp_slow_factor: 0.65",
            "neon_divider_enabled: true",
            "remotion:",
            'project_dir: "./remotion"',
            'composition_id: "EsportsGlitchOverlay"',
            "fps: 60",
            'codec: "prores"',
            "timeout_seconds: 180",
            "fallback_to_ffmpeg: true",
        ]
        for snippet in required_snippets:
            self.assertIn(snippet, raw, f"Missing required config.yaml entry: {snippet}")

        # Full structural parse when PyYAML is available
        try:
            import yaml  # type: ignore
        except ImportError:
            return
        parsed = yaml.safe_load(raw)
        self.assertEqual(parsed["subtitles"]["mode"], "human_in_loop")
        self.assertTrue(parsed["subtitles"]["skip_precision_asr_in_draft"])
        self.assertTrue(parsed["subtitles"]["skip_pass3_in_draft"])
        self.assertEqual(parsed["subtitles"]["aligner_backend"], "auto")
        self.assertTrue(parsed["subtitles"]["reply_prefix_optional"])
        self.assertEqual(parsed["render"]["vfx"]["profile"], "prx_glitch")
        self.assertEqual(parsed["render"]["vfx"]["rgb_glitch_shift_px"], 10)
        self.assertEqual(parsed["render"]["vfx"]["impact_shake_px"], 14)
        self.assertAlmostEqual(parsed["render"]["vfx"]["flash_strength"], 0.14)
        self.assertAlmostEqual(parsed["render"]["vfx"]["speed_ramp_slow_factor"], 0.65)
        self.assertEqual(parsed["render"]["remotion"]["composition_id"], "EsportsGlitchOverlay")
        self.assertEqual(parsed["render"]["remotion"]["codec"], "prores")
        # Existing keys preserved
        self.assertEqual(parsed["ollama"]["model"], "gemma4:12b")
        self.assertEqual(parsed["resolve_export"]["fps"], 60)


class TestSubtitleAligner(unittest.TestCase):
    def test_vad_proportional_aligns_onto_speech_islands_verbatim(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "clip_mic.wav"
            # Two clear speech bursts at [1.0..2.4s] and [4.5..6.2s] separated by silence
            _write_test_wav(wav_path, duration_s=7.0, speech_bursts=[(1.0, 2.4), (4.5, 6.2)])

            human_script = "เฮ้ย โลว์แล้ว Vandal!\nแตกหนึ่ง clutch โคตรตึง 🔥"
            aligned = subtitle_aligner.align_human_script(
                script_text=human_script,
                audio_path=wav_path,
                total_duration=7.0,
                backend="vad_proportional",
            )

            self.assertEqual(len(aligned), 2)
            # 100% verbatim text fidelity
            self.assertEqual(aligned[0]["text"], "เฮ้ย โลว์แล้ว Vandal!")
            self.assertEqual(aligned[1]["text"], "แตกหนึ่ง clutch โคตรตึง 🔥")

            # Segment 1 lands on first island [~1.0..2.4], Segment 2 lands on second island [~4.5..6.2]
            self.assertGreaterEqual(aligned[0]["start"], 0.85)
            self.assertLessEqual(aligned[0]["end"], 2.7)
            self.assertGreaterEqual(aligned[1]["start"], 4.2)
            self.assertLessEqual(aligned[1]["end"], 6.5)

            for seg in aligned:
                self.assertGreater(seg["end"], seg["start"])
                self.assertTrue(seg["words"])
                for w in seg["words"]:
                    self.assertEqual(w["probability"], 1.0)
                    self.assertGreater(w["end"], w["start"])

    def test_full_stream_wav_sliced_via_timeline_segments(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            full_wav = Path(td) / "full_stream_mic.wav"
            # Full 30s stream with speech at 10.5..12.0 and 20.5..22.0
            _write_test_wav(full_wav, duration_s=30.0, speech_bursts=[(10.5, 12.0), (20.5, 22.0)])
            timeline_segments = [
                {"source_start": 10.0, "source_end": 12.5, "timeline_start": 0.0, "timeline_end": 2.5},
                {"source_start": 20.0, "source_end": 22.5, "timeline_start": 2.5, "timeline_end": 5.0},
            ]

            aligned = subtitle_aligner.align_human_script(
                script_text="ช็อตแรกสวยจัด\nปิดจ๊อบเลยเพื่อน",
                audio_path=full_wav,
                total_duration=5.0,
                timeline_segments=timeline_segments,
                backend="vad_proportional",
            )
            self.assertEqual(len(aligned), 2)
            self.assertEqual(aligned[0]["text"], "ช็อตแรกสวยจัด")
            self.assertEqual(aligned[1]["text"], "ปิดจ๊อบเลยเพื่อน")
            # Mapped into timeline [0..5s], not source [10..22s]
            self.assertGreaterEqual(aligned[0]["start"], 0.35)
            self.assertLessEqual(aligned[0]["end"], 2.3)
            self.assertGreaterEqual(aligned[1]["start"], 2.8)
            self.assertLessEqual(aligned[1]["end"], 4.8)

            # Explicit extract_clip_timeline_wav produces ~5.0s WAV
            sliced_wav = subtitle_aligner.extract_clip_timeline_wav(
                full_wav, timeline_segments, Path(td) / "clip_mic.wav", total_duration=5.0
            )
            self.assertIsNotNone(sliced_wav)
            dur = subtitle_aligner.get_wav_duration(sliced_wav)
            self.assertAlmostEqual(dur, 5.0, places=1)

    def test_timestamp_anchors_and_proportional_no_wav_fallback(self) -> None:
        script = "[00:01.5] เปิดSteamแล้วโบร\n[00:04.0-00:06.0] ยิงหัวคมจัด!\nสุดท้ายได้ ace เฉย"
        aligned = subtitle_aligner.align_human_script(
            script_text=script,
            audio_path=None,
            total_duration=9.0,
            backend="auto",
        )
        self.assertEqual(len(aligned), 3)
        self.assertEqual(aligned[0]["text"], "เปิดSteamแล้วโบร")
        self.assertAlmostEqual(aligned[0]["start"], 1.5, places=1)
        self.assertEqual(aligned[1]["text"], "ยิงหัวคมจัด!")
        self.assertAlmostEqual(aligned[1]["start"], 4.0, places=1)
        self.assertAlmostEqual(aligned[1]["end"], 6.0, places=1)
        self.assertEqual(aligned[2]["text"], "สุดท้ายได้ ace เฉย")
        self.assertGreaterEqual(aligned[2]["start"], 6.0)
        self.assertLessEqual(aligned[2]["end"], 9.0)

        # Verify verbatim token reconstruction preserves glued Thai+English without inserting spaces
        reconstructed = "".join(
            (w.get("join_before", " ") if i > 0 else "") + w["word"]
            for i, w in enumerate(aligned[0]["words"])
        )
        self.assertEqual(reconstructed, "เปิดSteamแล้วโบร")

    def test_stable_ts_backend_mock_and_verbatim_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_path = _write_test_wav(Path(td) / "clip_mic.wav", duration_s=4.0, speech_bursts=[(0.5, 3.5)])

            # Even if stable_whisper returns slightly altered text tokens, human spelling MUST win 100%
            fake_words = [
                types.SimpleNamespace(word="wrong1", start=0.5, end=1.2),
                types.SimpleNamespace(word="wrong2", start=1.3, end=2.2),
                types.SimpleNamespace(word="wrong3", start=2.3, end=3.4),
            ]
            fake_result = types.SimpleNamespace(segments=[types.SimpleNamespace(words=fake_words)])
            fake_model = mock.Mock()
            fake_model.align.return_value = fake_result
            fake_stable_mod = types.SimpleNamespace(load_model=mock.Mock(return_value=fake_model))

            with mock.patch.object(subtitle_aligner, "_get_optional_thai_tokenizer", return_value=None):
                with mock.patch.dict(sys.modules, {"stable_whisper": fake_stable_mod}):
                    aligned = subtitle_aligner.align_human_script(
                        script_text="เฮ้ย โลว์แล้ว Vandal!",
                        audio_path=wav_path,
                        total_duration=4.0,
                        backend="stable_ts",
                    )

            fake_model.align.assert_called_once()
            self.assertEqual(fake_model.align.call_args.kwargs.get("language"), "th")
            self.assertEqual(len(aligned), 1)
            self.assertEqual(aligned[0]["text"], "เฮ้ย โลว์แล้ว Vandal!")
            self.assertEqual([w["word"] for w in aligned[0]["words"]], ["เฮ้ย", "โลว์แล้ว", "Vandal!"])
            self.assertAlmostEqual(aligned[0]["words"][0]["start"], 0.5, places=2)
            self.assertAlmostEqual(aligned[0]["words"][-1]["end"], 3.4, places=2)

    def test_whisper_backend_with_reference_words(self) -> None:
        ref_words = [
            {"word": "asr1", "start": 1.2, "end": 1.8},
            {"word": "asr2", "start": 1.85, "end": 2.4},
            {"word": "asr3", "start": 4.0, "end": 5.2},
        ]
        aligned = subtitle_aligner.align_human_script(
            script_text="คำจริงบรรทัดหนึ่ง\nคำจริงบรรทัดสอง",
            audio_path=None,
            total_duration=6.0,
            backend="whisper",
            reference_words=ref_words,
        )
        self.assertEqual([s["text"] for s in aligned], ["คำจริงบรรทัดหนึ่ง", "คำจริงบรรทัดสอง"])
        self.assertGreaterEqual(aligned[0]["start"], 1.1)
        self.assertLessEqual(aligned[1]["end"], 5.3)


class TestStep3RebuildSubtitles(unittest.TestCase):
    def test_rebuild_subtitles_from_human_script_and_remotion_schema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_hitl_config(tmp)
            mic_wav = _write_test_wav(tmp / "stream_mic.wav", duration_s=30.0, speech_bursts=[(10.5, 12.5), (20.5, 22.5)])
            pkg = _create_sample_package(tmp, cfg, mic_wav_path=mic_wav)
            pkg_dir = Path(pkg["package_dir"])

            # Verify run_step3 persisted mic_wav_path & clean_mp4_path metadata
            saved_pkg = json.loads((pkg_dir / "clip_package.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_pkg["mic_wav_path"], str(mic_wav.resolve()))
            self.assertIn("clean_mp4_path", saved_pkg)

            aligned = [
                {
                    "start": 0.5,
                    "end": 2.2,
                    "text": "เฮ้ย ตายแล้ว low มาก!",
                    "words": [
                        {"word": "เฮ้ย", "start": 0.5, "end": 0.9, "probability": 1.0},
                        {"word": "ตายแล้ว", "start": 0.9, "end": 1.5, "probability": 1.0, "join_before": " "},
                        {"word": "low", "start": 1.5, "end": 1.8, "probability": 1.0, "join_before": " "},
                        {"word": "มาก!", "start": 1.8, "end": 2.2, "probability": 1.0, "join_before": " "},
                    ],
                },
                {
                    "start": 3.0,
                    "end": 4.8,
                    "text": "Vandal clutch สวยจัด",
                    "words": [
                        {"word": "Vandal", "start": 3.0, "end": 3.5, "probability": 1.0},
                        {"word": "clutch", "start": 3.5, "end": 4.1, "probability": 1.0, "join_before": " "},
                        {"word": "สวยจัด", "start": 4.1, "end": 4.8, "probability": 1.0, "join_before": " "},
                    ],
                },
            ]

            rebuilt = step3_resolve_exporter.rebuild_subtitles_from_human_script(
                package_dir=pkg_dir,
                aligned_segments=aligned,
                config=cfg,
                hook_text="1v4 Vandal เดือดจัด!",
            )
            self.assertEqual(
                set(rebuilt.keys()),
                {"srt_path", "ass_path", "burn_ass_path", "remotion_caption_json"},
            )
            for p in rebuilt.values():
                self.assertTrue(p.is_file(), f"Expected rebuilt file to exist: {p}")

            srt_text = rebuilt["srt_path"].read_text(encoding="utf-8")
            self.assertIn("ตายแล้ว", srt_text)
            self.assertIn("Vandal", srt_text)
            self.assertIn("clutch", srt_text)
            self.assertNotIn("ต้นฉบับเอเอสอาร์", srt_text)

            ass_text = rebuilt["ass_path"].read_text(encoding="utf-8")
            self.assertIn("PlayResX: 1080", ass_text)
            self.assertNotIn("HookBanner", ass_text.split("[Events]")[1])

            burn_text = rebuilt["burn_ass_path"].read_text(encoding="utf-8")
            self.assertIn("1v4 Vandal เดือดจัด!", burn_text)
            self.assertIn("HookBanner", burn_text.split("[Events]")[1])

            # Validate exact Remotion props JSON schema
            rem = json.loads(rebuilt["remotion_caption_json"].read_text(encoding="utf-8"))
            self.assertEqual(rem["width"], 1080)
            self.assertEqual(rem["height"], 1920)
            self.assertEqual(rem["fps"], 60)
            self.assertGreater(rem["durationInFrames"], 0)
            self.assertEqual(rem["hookTitle"], "1v4 Vandal เดือดจัด!")
            self.assertEqual(rem["category"], "intense_clutch")
            self.assertEqual(rem["theme"], "prx")
            self.assertEqual(rem["splitTopHeight"], 1260)
            self.assertFalse(rem["showNeonDivider"])
            self.assertTrue(rem["renderCaptions"])
            self.assertEqual(rem["markers"], [])
            self.assertGreaterEqual(len(rem["captions"]), 2)

            all_rem_words = [w for c in rem["captions"] for w in c["words"]]
            hype_by_word = {w["word"]: w["hype"] for w in all_rem_words}
            self.assertEqual(hype_by_word["ตายแล้ว"], "danger")
            self.assertEqual(hype_by_word["Vandal"], "play")
            self.assertEqual(hype_by_word["clutch"], "play")
            self.assertEqual(hype_by_word["เฮ้ย"], "normal")


class TestFeedbackMemoryHitlReplies(unittest.TestCase):
    def test_clean_draft_markup_and_unified_telegram_polling(self) -> None:
        # 1. Clean draft inline keyboard button & 64-byte Telegram callback limit
        draft_markup = json.loads(
            feedback_memory.build_clip_feedback_markup("20261226_123456_longrun", "clip_01_very_long_id", is_clean_draft=True)
        )
        all_buttons = [btn for row in draft_markup["inline_keyboard"] for btn in row]
        self.assertTrue(any(b["callback_data"].startswith("sub:req:") for b in all_buttons))
        self.assertTrue(any("เลือกใส่ซับ" in b["text"] for b in all_buttons))
        for b in all_buttons:
            self.assertLessEqual(len(b["callback_data"].encode("utf-8")), 64)

        # Legacy non-draft markup has no sub:req button
        normal_markup = json.loads(feedback_memory.build_clip_feedback_markup("20261226_123456", "clip_01"))
        self.assertFalse(
            any(
                b["callback_data"].startswith("sub:req:")
                for row in normal_markup["inline_keyboard"]
                for b in row
            )
        )

        # 2. Unified getUpdates polling: fb button + sub:req tap + glossary + clean-draft reply + /sub command
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            delivered = root / "delivered_clips.jsonl"
            feedback_memory.record_delivered_clip(
                delivered_path=delivered,
                run_id="20261226_120000",
                clip={"clip_id": "clip_01", "category": "intense_clutch", "viral_score": 9.0, "duration": 20.0},
                telegram_message_id=1001,
                package_dir=root / "pkg1",
                clean_mp4_path=root / "clip_01_clean.mp4",
                mic_wav_path=root / "mic.wav",
                is_clean_draft=True,
            )
            feedback_memory.record_delivered_clip(
                delivered_path=delivered,
                run_id="20261226_120000",
                clip={"clip_id": "clip_02", "category": "funny_fail", "viral_score": 8.0, "duration": 18.0},
                telegram_message_id=1002,
                package_dir=root / "pkg2",
                clean_mp4_path=root / "clip_02_clean.mp4",
                mic_wav_path=root / "mic.wav",
                is_clean_draft=True,
            )

            updates_batch = {
                "ok": True,
                "result": [
                    {
                        "update_id": 201,
                        "callback_query": {
                            "id": "cb_like",
                            "message": {"message_id": 1001, "chat": {"id": "99999"}},
                            "data": "fb:like:20261226_120000:clip_01",
                        },
                    },
                    {
                        "update_id": 202,
                        "callback_query": {
                            "id": "cb_subreq",
                            "message": {"message_id": 1001, "chat": {"id": "99999"}},
                            "data": "sub:req:20261226_120000:clip_01",
                        },
                    },
                    {
                        "update_id": 203,
                        "message": {
                            "message_id": 1050,
                            "chat": {"id": "99999"},
                            "reply_to_message": {"message_id": 1001},
                            "text": "แก้คำ: ฟลอว์เลส, แคมป์มิด",
                        },
                    },
                    {
                        "update_id": 204,
                        "message": {
                            "message_id": 1051,
                            "chat": {"id": "99999"},
                            "reply_to_message": {"message_id": 1001},
                            "text": "เฮ้ย โลว์แล้วเพื่อน\nแตกหนึ่ง clutch สวยจัด!",
                        },
                    },
                    {
                        "update_id": 205,
                        "message": {
                            "message_id": 1052,
                            "chat": {"id": "99999"},
                            "text": "/sub clip_02\nวืดหมดแม็กเลยโบร 😂",
                        },
                    },
                ],
            }
            empty_updates = {"ok": True, "result": []}

            fake_req = types.SimpleNamespace(
                get=mock.Mock(
                    side_effect=[
                        mock.Mock(raise_for_status=mock.Mock(), json=lambda: updates_batch),
                        mock.Mock(raise_for_status=mock.Mock(), json=lambda: empty_updates),
                    ]
                ),
                post=mock.Mock(return_value=mock.Mock(raise_for_status=mock.Mock())),
            )

            tg_cfg = {"enabled": True, "bot_token": "tok", "chat_id": "99999"}
            with mock.patch.dict(sys.modules, {"requests": fake_req}):
                # First call via sync_telegram_feedback (e.g. during nightly run) MUST NOT lose subtitle replies!
                stats = feedback_memory.sync_telegram_feedback(tg_cfg, data_root=root)
                self.assertEqual(stats["synced"], 2)  # fb:like + glossary reply
                self.assertEqual(stats["glossary_added"], 2)
                self.assertEqual(stats["subtitle_requests"], 2)

                # Subsequent call via collect_subtitle_requests_from_telegram advances offset & returns both pending jobs
                jobs = feedback_memory.collect_subtitle_requests_from_telegram(tg_cfg, data_root=root)

            self.assertEqual(len(jobs), 2)
            self.assertEqual(jobs[0]["clip_id"], "clip_01")
            self.assertEqual(jobs[0]["script_text"], "เฮ้ย โลว์แล้วเพื่อน\nแตกหนึ่ง clutch สวยจัด!")
            self.assertEqual(jobs[0]["reply_message_id"], 1051)
            self.assertEqual(jobs[0]["status"], "pending")
            self.assertEqual(jobs[1]["clip_id"], "clip_02")
            self.assertEqual(jobs[1]["script_text"], "วืดหมดแม็กเลยโบร 😂")
            self.assertEqual(jobs[1]["reply_message_id"], 1052)

            # Verify Telegram acknowledgements were sent for both subtitle requests
            sent_messages = [
                call.kwargs.get("json", {})
                for call in fake_req.post.call_args_list
                if str(call.args[0]).endswith("/sendMessage")
            ]
            self.assertTrue(any("รับบทพูดของ clip_01 แล้ว" in m.get("text", "") for m in sent_messages))
            self.assertTrue(any("รับบทพูดของ clip_02 แล้ว" in m.get("text", "") for m in sent_messages))

            # Verify single shared offset was updated to 205
            state = json.loads((root / "feedback_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["last_update_id"], 205)
            # Second getUpdates call used offset 206
            self.assertEqual(fake_req.get.call_args_list[1].kwargs["params"]["offset"], 206)

            # Mark clip_01 done -> only clip_02 remains pending
            feedback_memory.update_subtitle_job_status(root, reply_message_id=1051, status="done", output_mp4="out.mp4")
            remaining = feedback_memory.load_pending_subtitle_jobs(root)
            self.assertEqual(len(remaining), 1)
            self.assertEqual(remaining[0]["clip_id"], "clip_02")

    def test_reply_prefix_required_when_reply_prefix_optional_is_false(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            feedback_memory.record_delivered_clip(
                delivered_path=root / "delivered_clips.jsonl",
                run_id="20261226_120000",
                clip={"clip_id": "clip_01", "category": "intense_clutch", "viral_score": 9.0, "duration": 20.0},
                telegram_message_id=2001,
                package_dir=root / "pkg1",
                clean_mp4_path=root / "clip_01_clean.mp4",
                mic_wav_path=root / "mic.wav",
                is_clean_draft=True,
            )

            updates = {
                "ok": True,
                "result": [
                    {
                        "update_id": 301,
                        "message": {
                            "message_id": 2050,
                            "chat": {"id": "99999"},
                            "reply_to_message": {"message_id": 2001},
                            "text": "เด็ดมากช็อตนี้",
                        },
                    },
                    {
                        "update_id": 302,
                        "message": {
                            "message_id": 2051,
                            "chat": {"id": "99999"},
                            "reply_to_message": {"message_id": 2001},
                            "text": "ซับ: เฮ้ย โลว์แล้วเพื่อน!",
                        },
                    },
                    {
                        "update_id": 303,
                        "message": {
                            "message_id": 2052,
                            "chat": {"id": "99999"},
                            "reply_to_message": {"message_id": 2001},
                            "text": "/sub\nบรรทัดหนึ่ง\nบรรทัดสอง",
                        },
                    },
                ],
            }
            fake_req = types.SimpleNamespace(
                get=mock.Mock(return_value=mock.Mock(raise_for_status=mock.Mock(), json=lambda: updates)),
                post=mock.Mock(return_value=mock.Mock(raise_for_status=mock.Mock())),
            )
            tg_cfg = {"enabled": True, "bot_token": "tok", "chat_id": "99999"}
            with mock.patch.dict(sys.modules, {"requests": fake_req}):
                jobs = feedback_memory.collect_subtitle_requests_from_telegram(
                    tg_cfg,
                    data_root=root,
                    reply_prefix_optional=False,
                )

            # Plain reply went to normal feedback memory; only prefixed replies became subtitle jobs
            self.assertEqual(len(jobs), 2)
            self.assertEqual(jobs[0]["reply_message_id"], 2051)
            self.assertEqual(jobs[0]["script_text"], "เฮ้ย โลว์แล้วเพื่อน!")
            self.assertEqual(jobs[1]["reply_message_id"], 2052)
            self.assertEqual(jobs[1]["script_text"], "บรรทัดหนึ่ง\nบรรทัดสอง")

            fb_rows = feedback_memory._read_jsonl(root / "feedback_memory.jsonl")
            self.assertEqual(len(fb_rows), 1)
            self.assertEqual(fb_rows[0]["verdict"], "like")
            self.assertEqual(fb_rows[0]["note"], "เด็ดมากช็อตนี้")


class TestMainPipelineHitlPhases(unittest.TestCase):
    @staticmethod
    def _close_pipeline_log_handlers() -> None:
        mp_logger = logging.getLogger("main_pipeline")
        for handler in list(mp_logger.handlers):
            handler.close()
            mp_logger.removeHandler(handler)

    def tearDown(self) -> None:
        self._close_pipeline_log_handlers()

    def test_phase1_human_in_loop_draft_mode_skips_pass2b_and_pass3(self) -> None:
        td_obj = tempfile.TemporaryDirectory()
        try:
            td = td_obj.name
            tmp = Path(td)
            cfg = _make_hitl_config(tmp, mode="human_in_loop")
            cfg_path = tmp / "config.json"
            json_cfg = {k: v for k, v in cfg.items() if k != "resolved_paths"}
            cfg_path.write_text(json.dumps(json_cfg), encoding="utf-8")

            raw_vid = cfg["resolved_paths"]["raw_videos_dir"] / "stream.mkv"
            raw_vid.write_bytes(b"RAWVIDEO")
            mic_wav = _write_test_wav(tmp / "mic_clean.wav", duration_s=30.0, speech_bursts=[(10.5, 12.5)])

            fake_step1 = {
                "run_id": "20261226_120000",
                "mic_wav_path": str(mic_wav),
                "media_info": {
                    "video_path": str(raw_vid),
                    "filename": raw_vid.name,
                    "duration": 60.0,
                    "width": 1920,
                    "height": 1080,
                    "fps": 60.0,
                    "audio_streams": [{"audio_order": 0, "channels": 2, "sample_rate": 48000}],
                    "is_multitrack": False,
                    "mic_audio_order": 0,
                    "game_audio_order": None,
                },
                "transcript_segments": [
                    {"start": 10.0, "end": 13.0, "text": "ต้นฉบับ", "words": [{"start": 10.0, "end": 13.0, "word": "ต้นฉบับ"}]}
                ],
                "spikes": [],
                "candidates": [],
            }
            fake_step2 = {
                "run_id": "20261226_120000",
                "media_info": fake_step1["media_info"],
                "selected_clips": [
                    {
                        "clip_id": "clip_01",
                        "viral_score": 9.2,
                        "category": "intense_clutch",
                        "scene_type": "clutch_or_kill",
                        "start_time": 10.0,
                        "end_time": 15.0,
                        "hook_options": ["ช็อตเดือดจัด!"],
                        "caption_and_hashtags": "#Valorant",
                        "edit_markers": [],
                        "corrected_segments": [{"start": 10.0, "end": 13.0, "text": "ต้นฉบับ"}],
                    }
                ],
            }

            step4_calls: list[dict] = []

            def fake_run_step4(config, step3_data, run_dir, logger=None, burn_subtitles=True, output_suffix=""):
                step4_calls.append({"burn_subtitles": burn_subtitles, "output_suffix": output_suffix})
                pkg = step3_data["packages"][0]
                out_mp4 = config["resolved_paths"]["output_shorts_dir"] / f"{pkg['package_name']}{output_suffix}.mp4"
                out_mp4.write_bytes(b"CLEAN_MP4_DATA")
                return {
                    "run_id": step3_data["run_id"],
                    "rendered_clips": [
                        {
                            "package_name": pkg["package_name"],
                            "clip_id": pkg["clip"]["clip_id"],
                            "viral_score": pkg["clip"]["viral_score"],
                            "category": pkg["clip"]["category"],
                            "hook_options": pkg["clip"]["hook_options"],
                            "caption_and_hashtags": pkg["clip"]["caption_and_hashtags"],
                            "fcpxml_path": pkg["fcpxml_path"],
                            "mp4_path": str(out_mp4.resolve()),
                            "clean_mp4_path": str(out_mp4.resolve()),
                            "subtitles_burned": burn_subtitles,
                            "duration": pkg["timeline_plan"]["total_duration"],
                        }
                    ],
                }

            fake_requests = types.SimpleNamespace(
                get=mock.Mock(return_value=mock.Mock(raise_for_status=mock.Mock(), json=lambda: {"ok": True, "result": []})),
                post=mock.Mock(
                    return_value=mock.Mock(
                        raise_for_status=mock.Mock(),
                        json=lambda: {"ok": True, "result": {"message_id": 4321}},
                    )
                ),
            )

            with mock.patch("main_pipeline.run_step1", return_value=fake_step1):
                with mock.patch("main_pipeline.step2_llm_curator.mine_quote_candidates", side_effect=lambda **kw: kw["step1_data"]):
                    with mock.patch("main_pipeline.run_step2", return_value=fake_step2):
                        with mock.patch("main_pipeline.retranscribe_clip_windows") as precision_mock:
                            with mock.patch("main_pipeline.verify_and_proofread_subtitles") as pass3_mock:
                                with mock.patch("main_pipeline.run_step4", side_effect=fake_run_step4):
                                    with mock.patch.dict(sys.modules, {"requests": fake_requests}):
                                        rc = main_pipeline.run_pipeline(
                                            config_path=cfg_path,
                                            skip_lock_check=True,
                                        )

            self.assertEqual(rc, 0)
            precision_mock.assert_not_called()
            pass3_mock.assert_not_called()
            self.assertEqual(step4_calls, [{"burn_subtitles": False, "output_suffix": "_clean"}])

            # Check Telegram draft message & video caption + sub:req inline keyboard
            send_video_calls = [
                c for c in fake_requests.post.call_args_list if str(c.args[0]).endswith("/sendVideo")
            ]
            self.assertEqual(len(send_video_calls), 1)
            vid_data = send_video_calls[0].kwargs["data"]
            self.assertIn("[DRAFT - ไม่มีซับ]", vid_data["caption"])
            self.assertIn("Reply ใต้คลิปที่เลือก", vid_data["caption"])
            self.assertIn("sub:req:", vid_data["reply_markup"])

            # Verify delivered_clips.jsonl persisted package_dir, clean_mp4_path, mic_wav_path, is_clean_draft
            delivered_rows = feedback_memory._read_jsonl(tmp / "delivered_clips.jsonl")
            self.assertEqual(len(delivered_rows), 1)
            self.assertTrue(delivered_rows[0]["is_clean_draft"])
            self.assertEqual(delivered_rows[0]["telegram_message_id"], 4321)
            self.assertTrue(delivered_rows[0]["clean_mp4_path"].endswith("_clean.mp4"))
            self.assertTrue(Path(delivered_rows[0]["package_dir"]).is_dir())

            # Verify clip_package.json also persisted clean_mp4_path
            saved_pkg = json.loads((Path(delivered_rows[0]["package_dir"]) / "clip_package.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_pkg["clean_mp4_path"], delivered_rows[0]["clean_mp4_path"])
        finally:
            self._close_pipeline_log_handlers()
            td_obj.cleanup()

    def test_phase2_process_subtitle_replies_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_hitl_config(tmp, mode="human_in_loop")
            mic_wav = _write_test_wav(tmp / "stream_mic.wav", duration_s=30.0, speech_bursts=[(10.5, 12.5), (20.5, 22.5)])
            pkg = _create_sample_package(tmp, cfg, mic_wav_path=mic_wav)
            pkg_dir = Path(pkg["package_dir"])

            clean_mp4 = cfg["resolved_paths"]["output_shorts_dir"] / f"{pkg['package_name']}_clean.mp4"
            clean_mp4.write_bytes(b"CLEAN_MASTER_MP4")
            step3_resolve_exporter.update_clip_package_metadata(pkg_dir, {"clean_mp4_path": str(clean_mp4.resolve())})

            feedback_memory.record_delivered_clip(
                delivered_path=tmp / "delivered_clips.jsonl",
                run_id="20261226_120000",
                clip=pkg["clip"],
                telegram_message_id=7001,
                package_dir=pkg_dir,
                clean_mp4_path=clean_mp4,
                mic_wav_path=mic_wav,
                is_clean_draft=True,
            )

            updates = {
                "ok": True,
                "result": [
                    {
                        "update_id": 901,
                        "message": {
                            "message_id": 7050,
                            "chat": {"id": "99999"},
                            "reply_to_message": {"message_id": 7001},
                            "text": "เฮ้ย โลว์แล้วเพื่อน!\nVandal clutch ปิดเกมสวยจัด",
                        },
                    }
                ],
            }

            burn_calls: list[dict] = []

            def fake_burn(clean_mp4, ass_path, output_mp4, config, fonts_dir=None, remotion_caption_json=None, logger=None):
                burn_calls.append(
                    {
                        "clean_mp4": Path(clean_mp4),
                        "ass_path": Path(ass_path),
                        "output_mp4": Path(output_mp4),
                        "remotion_caption_json": Path(remotion_caption_json) if remotion_caption_json else None,
                    }
                )
                Path(output_mp4).write_bytes(b"FINAL_SUBTITLED_MP4")
                return Path(output_mp4)

            fake_req = types.SimpleNamespace(
                get=mock.Mock(return_value=mock.Mock(raise_for_status=mock.Mock(), json=lambda: updates)),
                post=mock.Mock(return_value=mock.Mock(raise_for_status=mock.Mock())),
            )

            with mock.patch.object(subtitle_aligner, "_align_with_stable_ts", return_value=None):
                with mock.patch.object(step4_preview_render, "burn_subtitles_on_clean_master", side_effect=fake_burn, create=True):
                    with mock.patch.dict(sys.modules, {"requests": fake_req}):
                        results = main_pipeline.process_pending_subtitle_replies(config=cfg)

            self.assertEqual(len(results), 1)
            self.assertEqual(len(burn_calls), 1)
            self.assertEqual(burn_calls[0]["clean_mp4"], clean_mp4.resolve())
            self.assertTrue(burn_calls[0]["ass_path"].name == "preview_burn.ass")
            self.assertTrue(burn_calls[0]["remotion_caption_json"].name == "remotion_captions.json")
            self.assertTrue(burn_calls[0]["output_mp4"].is_file())
            self.assertFalse(burn_calls[0]["output_mp4"].stem.endswith("_clean"))
            self.assertTrue((pkg_dir / "clip_mic.wav").is_file())

            # Final subtitled MP4 sent as a reply to user's message 7050
            vid_calls = [c for c in fake_req.post.call_args_list if str(c.args[0]).endswith("/sendVideo")]
            self.assertEqual(len(vid_calls), 1)
            self.assertEqual(vid_calls[0].kwargs["data"]["reply_to_message_id"], 7050)

            # Pending queue is now empty (job marked done)
            self.assertEqual(feedback_memory.load_pending_subtitle_jobs(tmp), [])

    def test_phase2_manual_cli_apply_subtitles_and_watch_loop(self) -> None:
        td_obj = tempfile.TemporaryDirectory()
        try:
            td = td_obj.name
            tmp = Path(td)
            cfg = _make_hitl_config(tmp, mode="human_in_loop")
            cfg_path = tmp / "config.json"
            cfg_path.write_text(json.dumps({k: v for k, v in cfg.items() if k != "resolved_paths"}), encoding="utf-8")

            pkg = _create_sample_package(tmp, cfg)
            pkg_dir = Path(pkg["package_dir"])
            clean_mp4 = cfg["resolved_paths"]["output_shorts_dir"] / f"{pkg['package_name']}_clean.mp4"
            clean_mp4.write_bytes(b"CLEAN_MP4")
            step3_resolve_exporter.update_clip_package_metadata(pkg_dir, {"clean_mp4_path": str(clean_mp4.resolve())})

            script_file = tmp / "human_script.txt"
            script_file.write_text("บรรทัดที่หนึ่งเป๊ะๆ\nบรรทัดที่สอง Vandal!", encoding="utf-8")
            custom_out = tmp / "custom_final.mp4"

            def fake_burn(clean_mp4, ass_path, output_mp4, config, fonts_dir=None, remotion_caption_json=None, logger=None):
                self.assertTrue(Path(output_mp4).is_absolute())
                Path(output_mp4).write_bytes(b"MANUAL_FINAL_MP4")
                return Path(output_mp4)

            with mock.patch.object(subtitle_aligner, "_align_with_stable_ts", return_value=None):
                with mock.patch.object(step4_preview_render, "burn_subtitles_on_clean_master", side_effect=fake_burn, create=True):
                    rc = main_pipeline.main(
                        [
                            "--config",
                            str(cfg_path),
                            "--apply-subtitles",
                            "--package-dir",
                            str(pkg_dir),
                            "--script-file",
                            str(script_file),
                            "--output-mp4",
                            str(custom_out),
                        ]
                    )
            self.assertEqual(rc, 0)
            self.assertTrue(custom_out.is_file())
            srt_text = (pkg_dir / "subtitles.srt").read_text(encoding="utf-8")
            self.assertIn("บรรทัดที่หนึ่งเป๊ะๆ", srt_text)
            self.assertIn("Vandal!", srt_text)

            # Verify watch_subtitle_replies loops cleanly for max_iterations=2
            with mock.patch("main_pipeline.process_pending_subtitle_replies", return_value=[]) as poll_mock:
                with mock.patch("time.sleep") as sleep_mock:
                    w_rc = main_pipeline.watch_subtitle_replies(
                        config_path=cfg_path,
                        poll_interval=15.0,
                        dry_run=True,
                        max_iterations=2,
                    )
            self.assertEqual(w_rc, 0)
            self.assertEqual(poll_mock.call_count, 2)
            sleep_mock.assert_called_once_with(15.0)
        finally:
            self._close_pipeline_log_handlers()
            td_obj.cleanup()

    def test_subtitle_mode_auto_override_preserves_legacy_behavior(self) -> None:
        td_obj = tempfile.TemporaryDirectory()
        try:
            td = td_obj.name
            tmp = Path(td)
            cfg = _make_hitl_config(tmp, mode="human_in_loop")
            cfg_path = tmp / "config.json"
            cfg_path.write_text(json.dumps({k: v for k, v in cfg.items() if k != "resolved_paths"}), encoding="utf-8")

            raw_vid = cfg["resolved_paths"]["raw_videos_dir"] / "stream.mkv"
            raw_vid.write_bytes(b"RAWVIDEO")
            fake_step1 = {
                "run_id": "20261226_120001",
                "media_info": {
                    "video_path": str(raw_vid),
                    "filename": raw_vid.name,
                    "duration": 60.0,
                    "width": 1920,
                    "height": 1080,
                    "fps": 60.0,
                    "audio_streams": [{"audio_order": 0, "channels": 2, "sample_rate": 48000}],
                    "is_multitrack": False,
                    "mic_audio_order": 0,
                    "game_audio_order": None,
                },
                "transcript_segments": [
                    {"start": 10.0, "end": 13.0, "text": "อัตโนมัติ", "words": [{"start": 10.0, "end": 13.0, "word": "อัตโนมัติ"}]}
                ],
                "spikes": [],
                "candidates": [],
            }
            fake_step2 = {
                "run_id": "20261226_120001",
                "media_info": fake_step1["media_info"],
                "selected_clips": [
                    {
                        "clip_id": "clip_01",
                        "viral_score": 8.5,
                        "category": "intense_clutch",
                        "start_time": 10.0,
                        "end_time": 14.0,
                        "hook_options": ["ออโต้ซับ"],
                        "caption_and_hashtags": "#Shorts",
                        "edit_markers": [],
                        "corrected_segments": [{"start": 10.0, "end": 13.0, "text": "อัตโนมัติ"}],
                    }
                ],
            }

            with mock.patch("main_pipeline.run_step1", return_value=fake_step1):
                with mock.patch("main_pipeline.step2_llm_curator.mine_quote_candidates", side_effect=lambda **kw: kw["step1_data"]):
                    with mock.patch("main_pipeline.run_step2", return_value=fake_step2):
                        with mock.patch("main_pipeline.verify_and_proofread_subtitles", side_effect=lambda **kw: kw["clips"]) as p3_mock:
                            with mock.patch("main_pipeline.run_step4", return_value={"rendered_clips": []}) as s4_mock:
                                rc = main_pipeline.run_pipeline(
                                    config_path=cfg_path,
                                    skip_lock_check=True,
                                    skip_telegram=True,
                                    subtitle_mode="auto",
                                )
            self.assertEqual(rc, 0)
            p3_mock.assert_called_once()
            s4_mock.assert_called_once()
            # In auto mode, burn_subtitles=False and output_suffix="_clean" must NOT be passed
            self.assertNotIn("burn_subtitles", s4_mock.call_args.kwargs)
            self.assertNotIn("output_suffix", s4_mock.call_args.kwargs)
        finally:
            self._close_pipeline_log_handlers()
            td_obj.cleanup()


if __name__ == "__main__":
    unittest.main()
